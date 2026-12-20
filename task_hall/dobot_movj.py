"""Capture an isolated local NOVA5 virtual controller's joint commands for Isaac Sim."""
import asyncio
from contextlib import AsyncExitStack
from pathlib import Path
import re
import runpy

import numpy as np


# Unmodified Dobot-Arm/TCP-IP-Python-V4, revision 805247ae5688caeedacd9eb7846c94c76322513e.
_sdk = runpy.run_path(str(Path(__file__).parent / "vendor" / "dobot_v4" / "dobot_api.py"))
_PACKET = _sdk["MyType"]
_NOVA5 = 103  # RobotType in the Dobot V4 feedback table. This identifies the model only.
_IDLE, _RUNNING = 5, 7
_MAX_GAP_MS = 40


async def _timed(operation, seconds):
    # Isaac Sim 6.2 ships Python 3.12. Read buffered packets in the current
    # task so a single Kit update can drain several controller samples.
    if hasattr(asyncio, "timeout"):
        async with asyncio.timeout(seconds):
            return await operation
    # Ubuntu's Python 3.10 wait_for can lose a concurrent task cancellation.
    task = asyncio.create_task(operation)
    try:
        done, _ = await asyncio.wait([task], timeout=seconds)
        if not done:
            raise asyncio.TimeoutError
        return task.result()
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


class _Dashboard(_sdk["DobotApiDashboard"]):
    """Use the vendor MovJ implementation with cancellable I/O, without SDK reconnect/retry."""

    def __init__(self, reader, writer):
        self.socket_dobot = 0  # The SDK destructor must not manage the asyncio transport.
        self.reader, self.writer = reader, writer

    async def sendRecvMsg(self, string):
        self.writer.write(string.encode("ascii"))
        await self.writer.drain()
        reply = (await self.reader.readuntil(b";")).decode("ascii", errors="replace").strip()
        match = re.fullmatch(r"0,\{(\d+)\}," + re.escape(string) + ";", reply.replace(" ", ""))
        if not match:
            raise RuntimeError(f"越疆虚拟控制器未确认 MovJ，响应 {reply[:150]}")
        return int(match[1])


async def _packet(stream):
    raw = await _timed(stream.readexactly(_PACKET.itemsize), 1.)
    frame = np.frombuffer(raw, _PACKET)[0]
    if frame["len"] != 1440 or frame["TestValue"] != 0x0123456789ABCDEF:
        raise RuntimeError("越疆虚拟控制器的反馈格式不匹配")
    if frame["CRRobotType"] != _NOVA5:
        raise RuntimeError("越疆虚拟控制器的机型与 NOVA5 不符")
    if (frame["RobotMode"] not in (_IDLE, _RUNNING) or not frame["EnableStatus"]
            or frame["ErrorStatus"] or frame["CollisionState"] or frame["PauseCmdFlag"]):
        raise RuntimeError(f'越疆虚拟控制器未就绪或已停止，状态 {frame["RobotMode"]}')
    if not np.isfinite([frame["QTarget"], frame["QActual"]]).all():
        raise RuntimeError("越疆虚拟控制器反馈含无效关节角")
    return frame


def _at(frame, q):
    return (frame["RobotMode"] == _IDLE
            and not frame["RunningStatus"] and not frame["RunQueuedCmd"]
            and np.max(np.abs(frame["QTarget"] - q)) < .001
            and np.max(np.abs(frame["QActual"] - q)) < .1)


async def _capture(dashboard, stream, first, goal, velocity, acceleration):
    """A queued command is complete only when its own feedback settles at the requested point."""
    previous = int(first["CurrentCommandId"])
    command = await _timed(
        dashboard.MovJ(*goal, coordinateMode=1, v=velocity, a=acceleration, cp=0), 2.)
    if command == previous:
        raise RuntimeError("越疆 MovJ 队列编号未更新")
    times = [int(first["TimeStamp"])]
    joints = [first["QTarget"]]
    while True:
        frame = await _packet(stream)
        tick = int(frame["TimeStamp"])
        if not 0 < tick - times[-1] <= _MAX_GAP_MS:
            raise RuntimeError("越疆 MovJ 反馈时间不连续")
        current = int(frame["CurrentCommandId"])
        if current == previous and len(times) == 1 and _at(frame, joints[0]):
            times[0] = tick
            continue
        if current != command:
            raise RuntimeError("越疆 MovJ 队列与轨迹不匹配")
        # Reject feedback containing a final endpoint in place of servo targets.
        step = np.max(np.abs(frame["QTarget"] - joints[-1]))
        if step > .02 + .11 * (tick - times[-1]):  # 100 deg/s model, plus sample-time tolerance
            raise RuntimeError("越疆 MovJ 关节目标跳变，无法还原连续轨迹")
        times.append(tick)
        joints.append(frame["QTarget"])
        if _at(frame, goal):
            break
    q = np.asarray(joints)
    if np.max(np.abs(goal - q[0])) > .001 and not np.any(
            (np.max(np.abs(q - q[0]), axis=1) > 1e-6)
            & (np.max(np.abs(q - goal), axis=1) > 1e-6)):
        raise RuntimeError("越疆 MovJ 缺少中间关节目标，无法按厂家轨迹运动")
    return frame, (np.array(times, dtype=np.int64) - times[0]) / 1000., q


async def _connect(stack, port):
    # No address from the workbench, scene, DNS or user configuration.
    reader, writer = await _timed(asyncio.open_connection("127.0.0.1", port), 1.)
    stack.callback(writer.close)
    return reader, writer


async def _plan(start, goal, velocity, acceleration):
    async with AsyncExitStack() as stack:
        feedback, _ = await _connect(stack, 30004)
        dashboard = _Dashboard(*await _connect(stack, 29999))
        frame = await _packet(feedback)
        if not _at(frame, frame["QTarget"]):
            raise RuntimeError("越疆虚拟控制器尚未停稳，无法开始 MovJ")
        # Cartesian segments and resets can move Isaac Sim independently. Reposition
        # only the dedicated virtual controller, discarding this setup segment.
        if not _at(frame, start):
            print("Dobot MovJ · 正在将专用虚拟控制器同步到本段起点", flush=True)
            frame, _, _ = await _capture(dashboard, feedback, frame, start, 50, 50)
        print(f"Dobot MovJ · 正在采集虚拟控制器轨迹，速度 {velocity}%，加速度 {acceleration}%", flush=True)
        _, times, q = await _capture(dashboard, feedback, frame, goal, velocity, acceleration)
        print(f"Dobot MovJ · 采集完成，{len(q)} 帧，时长 {times[-1]:.3f} 秒，开始仿真", flush=True)
        return times, q


async def _record(start, goal, velocity, acceleration):
    try:
        return await _timed(_plan(start, goal, velocity, acceleration), 60.)
    except asyncio.TimeoutError as exc:
        raise RuntimeError("越疆虚拟控制器响应或轨迹采集超时，未回放本段 MovJ") from exc
    except (OSError, asyncio.IncompleteReadError, asyncio.LimitOverrunError) as exc:
        raise RuntimeError("本机越疆 NOVA5 虚拟控制器不可用或反馈中断，请检查 29999 和 30004 端口") from exc


async def plan(arm, start, goal, velocity, acceleration):
    """Keep Kit responsive and monitor contacts, stage changes and Stop during acquisition."""
    recording = asyncio.create_task(_record(start, goal, velocity, acceleration))
    try:
        async for _, _dt in arm.steps(float("inf")):
            if recording.done():
                return recording.result()
    finally:
        if not recording.done():
            recording.cancel()
        await asyncio.gather(recording, return_exceptions=True)
