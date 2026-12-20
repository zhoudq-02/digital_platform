"""Simulator-only controller session shared by the platform and editor."""
import asyncio
from contextlib import contextmanager, nullcontext
import json
import logging
import os
from pathlib import Path
import runpy
import subprocess
import time

from pad_control import DPAD, Driver, SPEEDS, preferences
from pad_input import Sample
import pad_view
from rover_scan import BASE, GuardedDrive

HERE = Path(__file__).resolve().parent
CONTROL_KEYS = DPAD | {"b", "y", "lt", "rt"}
IDLE = "综合 P · Y 切换底盘"


@contextmanager
def reader():
    # Use the host SDL2 and Python standard library independently of Kit's native libraries.
    env = {k: v for k, v in os.environ.items() if k not in ("LD_PRELOAD", "LD_LIBRARY_PATH")}
    with subprocess.Popen(["/usr/bin/python3", "-I", "-B", str(HERE / "pad_input.py")],
                          stdout=subprocess.PIPE, env=env) as process:
        try:
            os.set_blocking(process.stdout.fileno(), False)
            yield Feed(process)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=.25)
                except subprocess.TimeoutExpired:
                    process.kill()


class Feed:
    TIMEOUT = .15

    def __init__(self, process):
        self.process = process
        self.buffer = b""
        self.latest = self.feedback = None
        self.lit_until = {}
        self.name = ""
        self.started = time.monotonic()

    def read(self):
        # Keep quick button presses between frames, but never replay old motion.
        pressed = {}
        while True:
            chunk = self.process.stdout.read(65536)
            if not chunk:
                break
            *lines, self.buffer = (self.buffer + chunk).split(b"\n")
            for line in lines:
                packet = json.loads(line)
                if isinstance(packet, dict):
                    raise RuntimeError(packet['error'])
                if isinstance(packet, str):
                    self.name = packet
                else:
                    # A batch may span many frames. Check the actual sample
                    # intervals, including a dropout followed by a fresh packet.
                    if self.latest is not None and not 0 <= packet[0] - self.latest[0] <= self.TIMEOUT:
                        raise RuntimeError("手柄输入超时，已停止")
                    # Let a brief tap be visible for at least 90 ms. Only the
                    # illustration gets this hold, never the driver.
                    last_keys = self.latest[2] if self.latest else ()
                    for key in packet[2]:
                        if key not in last_keys:
                            self.lit_until[key] = packet[0] + .09
                    self.latest = packet
                    for key in packet[2]:
                        pressed[key] = packet[0]
        if self.process.poll() is not None:
            raise RuntimeError("手柄读取已中断")
        now = time.monotonic()
        if not self.latest:
            if now-self.started > 3:
                raise RuntimeError("手柄连接超时")
            return None
        timestamp, axes, buttons, *extra = self.latest
        if not 0 <= now - timestamp <= self.TIMEOUT:
            raise RuntimeError("手柄输入超时，已停止")
        # Keep stop and mode changes across stalls, but discard expired actions.
        taps = {key for key, when in pressed.items() if key in ("b", "y") or now - when <= self.TIMEOUT}
        keys = frozenset(buttons) | taps
        visible = keys | {key for key, until in self.lit_until.items() if until > now}
        self.feedback = Sample(tuple(axes), visible, tuple(extra[0]) if extra else (0., 0.))
        # Display-only buttons must never block centering, retrigger a grip
        # or change a simulated motion. Both consumers share the same poll.
        return axes, keys & CONTROL_KEYS


class GamepadPanel:
    def __init__(self, panel):
        import omni.ui as ui

        self.panel = panel
        self.active = self.exit_requested = False
        self.preview_task = None
        self.reset_handle = None
        self.displayed = None
        self.provider = ui.ByteImageProvider()
        percent, frame = preferences()
        with ui.CollapsableFrame("手柄控制", collapsed=False), ui.VStack(spacing=4, height=0):
            with ui.HStack(height=28, spacing=4):
                self.button = ui.Button("开启手柄", clicked_fn=self.toggle)
                self.preview_button = ui.Button("仅预览", clicked_fn=self.toggle_preview)
                self.status = ui.Label(IDLE, width=156, name="accent")
            ui.ImageWithProvider(self.provider, height=278,
                                 fill_policy=ui.IwpFillPolicy.IWP_PRESERVE_ASPECT_FIT)
            self.key_label = ui.Label("", height=34, word_wrap=True, name="accent")
            self.show_input(None)
            with ui.HStack(height=26, spacing=3):
                ui.Label("机械臂", width=56)
                self.frame = ui.ComboBox(int(frame == "base"), "工具坐标", "基座坐标")
                self.speed = ui.ComboBox(SPEEDS.index(percent), *(f"{s}%" for s in SPEEDS))
            with ui.HStack(height=26, spacing=3):
                ui.Label("底盘右摇杆", width=95)
                self.strafe = ui.ComboBox(0, "前后和转向", "前后和横移")
            self.motion_hint = ui.Label("", height=22)
            self.button_hint = ui.Label("", height=22)
            self.update_hints(False)

    def update_hints(self, base):
        if base:
            self.motion_hint.text = ("右杆前后和横移" if self.strafe.model.get_item_value_model().as_int
                                     else "右杆前后和转向")
            self.button_hint.text = "Y 切换机械臂 · B 停止并退出"
        else:
            self.motion_hint.text = "左杆 XY · 右杆 Z 和 Rz · 十字键 Rx 和 Ry"
            self.button_hint.text = "LT 开爪 · RT 合爪 · Y 切换底盘 · B 退出"

    def show_input(self, sample):
        if self.reset_handle:
            self.reset_handle.cancel()
            self.reset_handle = None
        # Quantize only the readout to suppress stick noise and avoid uploading
        # a new texture when the visible values have not changed.
        state = (None, frozenset(), (0., 0.))
        if sample is not None:
            state = (tuple(round(v, 2) for v in sample.axes), sample.buttons,
                     tuple(round(v, 2) for v in sample.trigger_values))
        if state == self.displayed:
            if sample is None:
                self.key_label.text = "手柄未连接"
            return
        axes, keys, triggers = state
        rgba = pad_view.render(axes, keys, triggers)
        self.provider.set_data_array(rgba.ravel(), [rgba.shape[1], rgba.shape[0]])
        self.key_label.text = ("手柄未连接" if sample is None else
                               pad_view.key_names(keys) or "无按键按下")
        self.displayed = state

    def refresh(self):
        p = self.panel
        self.button.enabled = self.active or (
            p.worker is None and p.state in ("ready", "parked", "finished") and not p.service.extended)
        self.preview_button.enabled = not self.active
        self.preview_button.text = "结束预览" if self.preview_task else "仅预览"
        self.button.text = "关闭手柄" if self.active else "开启手柄"
        self.speed.enabled = self.frame.enabled = self.strafe.enabled = not self.active

    def end_preview(self):
        if self.preview_task:
            self.preview_task.cancel()
            self.preview_task = None
            self.show_input(None)
            self.status.text = IDLE
            self.refresh()

    def toggle_preview(self):
        if self.active:
            return
        if self.preview_task:
            self.end_preview()
            return
        self.show_input(None)
        self.status.text = "正在连接手柄"
        self.preview_task = asyncio.ensure_future(self.preview())
        self.refresh()

    async def preview(self):
        # Read-only. No timeline, driver, control worker or motion commands.
        p = self.panel
        scene = p.context.get_stage_id()
        message = ""
        try:
            with reader() as pad:
                while p.window.visible and p.context.get_stage_id() == scene:
                    if pad.read() is not None:
                        self.show_input(pad.feedback)
                        self.status.text = "仅预览 · 不控制"
                    await p.app.next_update_async()
        except (RuntimeError, ValueError, OSError) as exc:
            message = str(exc)
        finally:
            if self.preview_task is asyncio.current_task():
                self.preview_task = None
                self.status.text = IDLE
                self.show_input(None)
                if message:
                    self.key_label.text = message
                self.refresh()

    def toggle(self):
        if self.active:
            self.exit_requested = True
            return
        p = self.panel
        if p.worker or not self.button.enabled or not p.is_hall() or p.service.extended:
            return
        self.end_preview()
        self.show_input(None)
        self.active, self.exit_requested = True, False
        self.status.text = "正在连接手柄"
        previous = p.state
        p.set_state("working", "正在连接手柄")
        p.worker = asyncio.ensure_future(self.run(p.scene_id, previous))
        p.worker.add_done_callback(p.clear_worker)

    async def run(self, stage_id, previous):
        p = self.panel
        driver = None
        stop_feedback = None
        message = "手柄已关闭"
        try:
            with reader() as pad:
                while pad.read() is None:
                    if self.exit_requested:
                        return
                    await p.app.next_update_async()
                if self.exit_requested or p.context.get_stage_id() != stage_id or p.state != "working":
                    return
                self.show_input(pad.feedback)
                import omni.appwindow
                import omni.physics.tensors as tensors
                from arm_motion import ArmMotion
                from motion_speeds import speed

                window = omni.appwindow.get_default_app_window()
                starting = not p.timeline.is_playing()
                if starting:
                    p.timeline.play()
                for _ in range(16 if starting else 2):
                    await p.app.next_update_async()
                    p.require_running(stage_id)
                    if self.exit_requested:
                        return
                stage = p.context.get_stage()
                physics = tensors.create_simulation_view("numpy", stage_id=stage_id)
                arm = ArmMotion(stage, physics)
                swerve = runpy.run_path(str(HERE.parent / "mobile_manipulator/swerve.py"))["Swerve"]
                wheels = GuardedDrive(swerve(arm.robot, stage.GetPrimAtPath(BASE)), stage)
                driver = Driver(stage, arm, wheels, speed, SPEEDS[self.speed.model.get_item_value_model().as_int],
                                ("tool", "base")[self.frame.model.get_item_value_model().as_int],
                                bool(self.strafe.model.get_item_value_model().as_int))
                driver.stop()
                guard = nullcontext()
                if stage.GetPrimAtPath("/World/CleaningTargets"):
                    from restroom_collision import CollisionGuard
                    from restroom_tools import ToolRack
                    guard = CollisionGuard(arm, ToolRack(stage, stage.GetSessionLayer(), arm))
                p.status.text = pad.name + " · Y 切换模式 · B 停止"
                with guard:
                    last = p.timeline.get_current_time()
                    while not self.exit_requested:
                        await p.app.next_update_async()
                        p.require_running(stage_id)
                        if not p.timeline.is_playing() or not window.is_focused():
                            raise InterruptedError("窗口失焦或仿真暂停，手柄已关闭")
                        if arm.motion_safety_check:
                            arm.motion_safety_check()
                        now = p.timeline.get_current_time()
                        command = pad.read()
                        if "b" in command[1]:
                            stop_feedback = pad.feedback
                        was_base = driver.gate.base
                        driver.step(command, time.monotonic(), now-last)
                        if driver.gate.base != was_base:
                            self.update_hints(driver.gate.base)
                        self.show_input(pad.feedback)
                        last = now
                        gate = driver.gate
                        mode = "底盘" if gate.base else "综合 P"
                        state = "请松键回中" if not gate.ready else "遇障停车" if gate.base and wheels.scan.factor == 0. else "已就绪"
                        self.status.text = mode + " · " + state
        except (InterruptedError, RuntimeError, ValueError) as exc:
            message = str(exc) or "手柄已停止"
        except Exception:
            logging.exception("Simulator gamepad failed")
            message = "手柄异常，已停止"
        finally:
            self.active = False
            self.status.text = IDLE
            if p.context.get_stage_id() == stage_id and p.state == "working":
                if driver and not p.timeline.is_stopped():
                    driver.stop()
                if driver and driver.moved:
                    p.manual_pose, p.point_ready, p.parked_at = True, False, None
                    previous = "ready"
                    message += "。自动任务前请复位"
                p.set_state(previous, message)
            self.update_hints(False)
            if stop_feedback:
                # A B press exits this loop immediately. Show it only after
                # stopping, then clear the picture without delaying shutdown.
                self.show_input(stop_feedback)
                self.reset_handle = asyncio.get_running_loop().call_later(.18, self.show_input, None)
            else:
                self.show_input(None)
