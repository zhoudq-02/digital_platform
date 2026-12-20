"""Manual motion and scene-local waypoints for the simulated RANGER AIR / NOVA5."""
import asyncio
import json
import logging
import math
import os
from pathlib import Path
import runpy
from tempfile import NamedTemporaryFile

import numpy as np


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def rotation(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def base_pose(arm):
    robot = arm.robot
    x, y, _, a, b, c, d = map(float, robot.get_root_transforms()[0])
    yaw = math.atan2(2*(d*c + a*b), 1 - 2*(b*b + c*c))
    return [x, y, yaw]


def measure(arm):
    # Gravity deflects the loaded arm. Replay the original drive setpoints,
    # then compare the resulting joint feedback against the taught feedback.
    q = arm.robot.get_dof_positions()[0, arm.arm].astype(float)
    target = arm.targets[0, arm.arm].astype(float)
    return dict(base_m_rad=base_pose(arm), joints_deg=np.degrees(q).tolist(),
                targets_deg=np.degrees(target).tolist())


def check_reached(goal, actual):
    offset, angle = base_error(actual["base_m_rad"], goal["base_m_rad"])
    error = np.max(np.abs(np.subtract(actual["joints_deg"], goal["joints_deg"])))
    if np.linalg.norm(offset) > .008 or abs(angle) > math.radians(.7) or error > 1.:
        raise RuntimeError(f"点位未到达，底盘偏差 {1000*np.linalg.norm(offset):.1f} mm，"
                           f"朝向 {math.degrees(angle):.1f}°，关节 {error:.1f}°")


def jog_base(pose, dx, dy, angle):
    x, y, yaw = pose
    return [*([x, y] + rotation(yaw) @ [dx, dy]), wrap(yaw + angle)]


def load_points(path):
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(data, dict) or data.get("scene") != path.stem
            or not isinstance(data.get("points"), list)):
        raise ValueError("点位文件与场景不匹配")
    for item in data["points"]:
        for key, count in (("base_m_rad", 3), ("joints_deg", 6), ("targets_deg", 6)):
            vals = item.get(key) if isinstance(item, dict) else None
            if (not isinstance(vals, list) or len(vals) != count or
                    any(type(v) not in (int, float) or not math.isfinite(v) for v in vals)):
                raise ValueError("点位数据无效")
    return data["points"]


def save_points(path, points):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(dict(scene=path.stem, points=points), indent=2, allow_nan=False)
    f = NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False)
    temp = Path(f.name)
    try:
        with f:
            f.write(data + "\n")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def base_error(current, goal):
    error = rotation(current[2]).T @ np.subtract(goal[:2], current[:2])
    return error, wrap(goal[2] - current[2])


async def drive(arm, wheels, goal, speed):
    """Close the loop on the measured chassis pose. PhysX drives all four wheels."""
    initial = base_pose(arm)
    offset, angle = base_error(initial, goal)
    limit = min(.30, speed("forward"), speed("reverse"))
    turn = min(.55, speed("turn"), speed("align"))
    timeout = 10. + 2 * (np.linalg.norm(offset)/limit + abs(angle)/turn)
    settled = stalled = 0.
    best = math.inf
    previous = initial
    try:
        async for elapsed, dt in arm.steps(timeout):
            current = base_pose(arm)
            delta, heading = base_error(current, goal)
            distance = np.linalg.norm(delta)
            metric = distance + .25 * abs(heading)
            if metric < best - .001:
                best, stalled = metric, 0.
            else:
                stalled += dt
                if stalled > 4.:
                    raise RuntimeError("底盘受阻或未能对正，请检查路线")
            if distance <= .002 and abs(heading) <= math.radians(.25):
                wheels.command(0., 0.)
                drift, spin = base_error(previous, current)
                stable = np.linalg.norm(drift) < .012 * dt and abs(spin) < .04 * dt
                settled = settled + dt if stable else 0.
                if settled >= .18:
                    return
            else:
                settled = 0.
                # Translate in the body frame, then turn on the spot.
                if distance > .002:
                    vx, vy = delta * min(max(2., .012 / distance), limit / distance, .65 * elapsed / distance)
                    wheels.command(vx, 0., vy)
                else:
                    wheels.command(0., math.copysign(min(turn, max(.04, 2.*abs(heading))), heading))
            previous = current
        raise RuntimeError("底盘到位超时")
    finally:
        if arm.context.get_stage_id() == arm.stage_id and not arm.timeline.is_stopped():
            wheels.command(0., 0.)


async def move_arm(arm, degrees):
    limits = arm.robot.get_dof_limits()[0, arm.arm]
    goal = np.radians(degrees)
    if (not np.isfinite(goal).all() or np.any(goal < limits[:, 0]) or np.any(goal > limits[:, 1])):
        raise ValueError("目标超出关节范围，请缩小步长")
    if np.max(np.abs(goal - arm.targets[0, arm.arm])) > math.radians(.01):
        await arm.move_joints(degrees, float(arm.targets[0, arm.jaw]), 1.)


class Teaching:
    def __init__(self, panel):
        import omni.ui as ui

        self.panel = panel
        self.active = False
        self.path = None
        self.points = []
        self.index = 0
        self.buttons = []
        self.load_error = ""

        def button(text, fn):
            b = ui.Button(text, clicked_fn=fn)
            self.buttons.append(b)
            return b

        def step(values, default=1):
            with ui.HStack(height=27, spacing=5):
                ui.Label("步长", width=48)
                return ui.ComboBox(default, *values).model.get_item_value_model()

        with ui.CollapsableFrame("手动控制与示教", collapsed=True), ui.VStack(height=0, spacing=5):
            ui.Label("底盘 · 每次点击移动一步", height=22)
            self.base_step = step(("20 mm / 2°", "100 mm / 5°", "300 mm / 15°"))
            for row in ((("左转", 2, 1), ("前进", 0, 1), ("右转", 2, -1)),
                        (("左移", 1, 1), ("后退", 0, -1), ("右移", 1, -1))):
                with ui.HStack(height=29, spacing=5):
                    for name, axis, sign in row:
                        button(name, lambda a=axis, s=sign: self.base(a, s))
            ui.Label("机械臂 · 关节角度", height=22)
            self.joint_step = step(("1°", "5°", "15°"))
            for first in (0, 3):
                with ui.HStack(height=29, spacing=4):
                    for axis in range(first, first+3):
                        for sign, symbol in ((-1, "-"), (1, "+")):
                            button(f"J{axis+1}{symbol}", lambda a=axis, s=sign: self.joint(a, s))
            self.actual = ui.Label("点击读取当前姿态", height=48, word_wrap=True)
            with ui.HStack(height=30, spacing=5):
                button("读取姿态", lambda: self.start("read"))
                button("记录当前点", lambda: self.start("record"))
            with ui.HStack(height=28, spacing=5):
                self.prev = button("上一点", lambda: self.select(-1))
                self.counter = ui.Label("", alignment=ui.Alignment.CENTER)
                self.next = button("下一点", lambda: self.select(1))
            self.preview = ui.Label("", height=48, word_wrap=True)
            with ui.HStack(height=30, spacing=5):
                self.go = button("到选中点", lambda: self.start("go"))
                self.play = button("顺序回放", lambda: self.start("play"))
                self.remove = button("删除选中点", self.delete)
            self.stop = ui.Button("停止示教运动", height=32, clicked_fn=self.cancel)
            self.note = ui.Label("先停稳底盘，再移动机械臂。底盘直达，请绕开障碍物。",
                                 height=44, word_wrap=True, name="accent")

    def bind(self, scene):
        root = Path(os.getenv("XDG_CONFIG_HOME") or Path.home()/".config")
        self.path = root / "digital_platform" / "teaching" / (scene + ".json")
        self.load_error = ""
        try:
            self.points = load_points(self.path)
        except (OSError, ValueError, OverflowError) as exc:
            self.load_error = f"无法加载示教点，已保留原文件。{exc}"
            self.points = []
        self.index = 0
        self.actual.text = "点击读取当前姿态"
        self.note.text = self.load_error or "底盘直达，请绕开障碍物。记录后按场景自动保存。"
        self.display()

    @staticmethod
    def describe(name, point):
        x, y, yaw = point["base_m_rad"]
        joints = "  ".join(f"{v:.1f}" for v in point["joints_deg"])
        return f"{name}  X {1000*x:.0f}  Y {1000*y:.0f} mm  朝向 {math.degrees(yaw):.1f}°\nJ1–6  {joints} °"

    def display(self):
        n = len(self.points)
        self.counter.text = f"{self.index+1 if n else 0} / {n}"
        self.preview.text = (self.describe(f"P{self.index+1}", self.points[self.index]) if n
                             else "尚未记录点位。调整姿态后点击记录当前点。")

    def refresh(self, enabled):
        self.enabled = enabled and self.path is not None and not self.load_error
        for b in self.buttons:
            b.enabled = self.enabled
        self.prev.enabled = self.enabled and self.index > 0
        self.next.enabled = self.enabled and self.index+1 < len(self.points)
        self.go.enabled = self.play.enabled = self.remove.enabled = self.enabled and bool(self.points)
        self.stop.enabled = self.active and self.panel.state == "working"

    def select(self, delta):
        if self.enabled and 0 <= self.index + delta < len(self.points):
            self.index += delta
            self.display()
            self.panel.refresh_controls()

    def commit(self, points, index):
        if load_points(self.path) != self.points:
            raise ValueError("另一个窗口修改了示教点，请重新打开场景")
        save_points(self.path, points)
        self.points, self.index = points, index
        self.display()

    def delete(self):
        if self.remove.enabled:
            i = self.index
            try:
                self.commit(self.points[:i] + self.points[i+1:], max(0, min(i, len(self.points)-2)))
                self.note.text = f"已删除 P{i+1}，其余点按顺序重新编号"
                self.panel.refresh_controls()
            except (ValueError, OSError) as exc:
                self.note.text = str(exc)

    def base(self, axis, sign):
        mm, deg = ((20, 2), (100, 5), (300, 15))[self.base_step.as_int]
        delta = np.zeros(3)
        delta[axis] = sign * (mm/1000. if axis < 2 else math.radians(deg))
        self.start("base", delta)

    def joint(self, axis, sign):
        self.start("joint", (axis, sign * (1, 5, 15)[self.joint_step.as_int]))

    def start(self, action, arg=None):
        p = self.panel
        if not self.enabled or p.worker or not p.is_hall() or p.service.extended:
            return
        if action in ("go", "play") and not self.points:
            return
        previous = p.state
        self.active = True
        self.running = False
        self.stop_requested = False
        self.note.text = "正在读取仿真状态"
        p.set_state("working", "手动控制与示教")
        p.worker = asyncio.ensure_future(self.run(p.scene_id, previous, action, arg))
        p.worker.add_done_callback(p.clear_worker)

    def cancel(self):
        if self.active and self.panel.worker:
            self.stop_requested = True
            if self.running:
                self.panel.worker.cancel()

    async def run(self, stage_id, previous, action, arg):
        import omni.physics.tensors as tensors

        p = self.panel
        arm = None
        moved = action not in ("read", "record")
        try:
            self.running = True
            if self.stop_requested:
                raise asyncio.CancelledError
            starting = not p.timeline.is_playing()
            if starting:
                p.timeline.play()
            for _ in range(16 if starting else 4):
                await p.app.next_update_async()
                p.require_running(stage_id)
            stage = p.context.get_stage()
            view = tensors.create_simulation_view("numpy", stage_id=stage_id)
            hall = Path(__file__).resolve().parent
            motion = runpy.run_path(str(hall / "arm_motion.py"))
            arm = motion["ArmMotion"](stage, view)
            if arm.moveit is None:
                raise RuntimeError("手动示教需要 MoveIt 仿真模式")
            point = measure(arm)
            if not moved:
                if action == "record":
                    if np.max(np.abs(np.subtract(point["joints_deg"], point["targets_deg"]))) > 1.:
                        raise ValueError("机械臂未停稳到位，未记录")
                    self.commit(self.points + [point], len(self.points))
                    self.note.text = f"已保存 P{self.index+1}"
                else:
                    self.note.text = "已读取底盘和六轴"
            else:
                p.manual_pose = True
                p.point_ready = False
                p.parked_at = None
                previous = "ready"
                if action == "joint":
                    axis, change = arg
                    q = point["targets_deg"]
                    q[axis] += change
                    self.note.text = f"MoveIt 正在移动 J{axis+1}"
                    await move_arm(arm, q)
                else:
                    swerve = runpy.run_path(str(hall.parent / "mobile_manipulator/swerve.py"))
                    from rover_scan import GuardedDrive
                    wheels = swerve["Swerve"](arm.robot, stage.GetPrimAtPath("/World/Robot/Base/chassis"))
                    wheels = GuardedDrive(wheels, stage)
                    if action == "base":
                        self.note.text = "正在移动底盘"
                        await drive(arm, wheels, jog_base(point["base_m_rad"], *arg), motion["speed"])
                    else:
                        indices = range(len(self.points)) if action == "play" else [self.index]
                        for i in indices:
                            self.index = i
                            self.display()
                            goal = self.points[i]
                            self.note.text = f"P{i+1} · 底盘正在到位"
                            await drive(arm, wheels, goal["base_m_rad"], motion["speed"])
                            self.note.text = f"P{i+1} · 正在规划机械臂"
                            await move_arm(arm, goal["targets_deg"])
                            actual = measure(arm)
                            check_reached(goal, actual)
                            self.actual.text = self.describe("当前", actual)
                self.note.text = "已到位。自动任务前请复位到等候区。"
            self.actual.text = self.describe("当前", measure(arm))
            p.set_state(previous, self.note.text)
        except (Exception, asyncio.CancelledError) as exc:
            if p.context.get_stage_id() != stage_id or p.state != "working":
                return
            if p.timeline.is_stopped() and not self.stop_requested:
                p.reset()
                return
            if arm is not None and moved:
                if arm.command_issued:
                    arm.command(arm.robot.get_dof_positions()[0, arm.arm], arm.targets[0, arm.jaw])
                self.actual.text = self.describe("当前", measure(arm))
            if isinstance(exc, asyncio.CancelledError):
                self.note.text = "已停止示教运动"
            else:
                logging.exception("Manual teaching interrupted")
                self.note.text = str(exc) or "示教中断"
            p.set_state(previous, self.note.text)
        finally:
            self.running = self.active = False
