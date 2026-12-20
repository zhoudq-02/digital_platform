"""Shared fingertip kinematics and timed motion for the NOVA5 in the task hall."""
import math
import os
from pathlib import Path
import runpy

import numpy as np
import omni.kit.app
import omni.timeline
import omni.usd
from pxr import UsdGeom
from scipy.spatial.transform import Rotation


ARM = "/World/Robot/Arm"
HOME = [0, 50, -125, -19, 85, 0]
OUTSIDE_RISE = [4.99, 34.98, -83.69, -42.62, 75.06, 5.17]
OUTSIDE_VERTICAL = [-22.28, 25.04, -80.03, -36.04, 91.34, -118.11]
# Collision-checked pregrasp joint seeds for the two defined areas of the table.
PICK_SITES = {
    "LeftApproach": [30.08, 1.34, -64.54, -26.36, 91.64, -65.73],
    "RightApproach": [4.33, 0.65, -63.56, -27.41, 91.66, -91.49],
}
OPEN = math.radians(-16.05)  # 72 mm nominal opening on the AG-105-145.
CLOSED = math.radians(-5.0)  # Contact preload on the 44 mm workpiece.
HOME_JAW = 0.0  # Fully closed when the gripper is empty.
speed = runpy.run_path(str(Path(__file__).with_name("motion_speeds.py")))["speed"]


class ArmMotion:
    def __init__(self, stage, physics, vertical=None):
        self.physics = physics
        self.robot = physics.create_articulation_view("/World/Robot/Base/chassis")
        if self.robot.count != 1:
            raise RuntimeError("未找到移动机械臂")
        dofs = list(self.robot.shared_metatype.dof_names)
        links = list(self.robot.shared_metatype.link_names)
        self.arm = [dofs.index("joint" + str(i)) for i in range(1, 7)]
        self.steer = [i for i, name in enumerate(dofs) if name.startswith("steer_")]
        self.jaw = dofs.index("gripper_finger1_joint")
        speed_limits = self.robot.get_dof_max_velocities()[0]
        self.joint_speed_limits = speed_limits[self.arm]
        self.jaw_speed_limit = float(speed_limits[self.jaw])
        self.tcp_speed_limit = stage.GetPrimAtPath(ARM).GetAttribute("robot:maxTcpSpeed").Get()
        self.joint_links = [links.index("Link" + str(i)) for i in range(1, 7)]
        self.hand = links.index("gripper_base_link")
        self.pads = []
        self.offsets = []
        for side in (1, 2):
            name = f"gripper_finger{side}_finger_tip_link"
            self.pads.append(links.index(name))
            marker = stage.GetPrimAtPath(ARM + "/" + name + "/PadCenter")
            self.offsets.append(np.asarray(UsdGeom.Xformable(marker).GetLocalTransformation().ExtractTranslation()))
        self.index = np.array([0], dtype=np.uint32)
        self.targets = self.robot.get_dof_position_targets().copy()
        self.vertical = vertical if vertical is not None else Rotation.from_matrix(np.diag([1., -1., -1.]))
        self.app = omni.kit.app.get_app()
        self.context = omni.usd.get_context()
        self.timeline = omni.timeline.get_timeline_interface()
        self.stage_id = self.context.get_stage_id()
        self.command_issued = False
        self.motion_safety_check = None
        mode = os.environ.get("DIGITAL_MOVJ", "moveit")
        self.moveit = None
        self.moveit_attached = None
        self.dobot_movj = None
        if mode == "moveit":
            self.moveit = runpy.run_path(str(Path(__file__).parent / "moveit_nova5/bridge.py"))["plan"]
        elif mode == "dobot-virtual":
            self.dobot_movj = runpy.run_path(str(Path(__file__).with_name("dobot_movj.py")))["plan"]
        elif mode != "local":
            raise RuntimeError("DIGITAL_MOVJ 仅支持 moveit、local 或 dobot-virtual")
        # Shorten open travel in the restroom while retaining the joint and TCP limits below.
        self.transfer_rate = 1.3 if stage.GetPrimAtPath("/World/CleaningTargets") else 1.

    def geometry(self):
        # Joint1..6 have their Z axes and pivots in their respective child link frames.
        poses = self.robot.get_link_transforms()[0]
        orientations = Rotation.from_quat(poses[:, 3:].copy())
        tips = orientations[self.pads].apply(self.offsets) + poses[self.pads, :3]
        tcp = np.mean(tips, axis=0)
        return tcp, orientations[self.hand], self.jacobian(poses, orientations, tcp)

    def jacobian(self, poses, orientations, point):
        axes = orientations[self.joint_links].as_matrix()[:, :, 2]
        origins = poses[self.joint_links, :3]
        return np.vstack((np.cross(axes, point - origins).T, axes.T))

    def point_geometry(self, offset):
        poses = self.robot.get_link_transforms()[0]
        orientations = Rotation.from_quat(poses[:, 3:].copy())
        hand = orientations[self.hand]
        point = poses[self.hand, :3] + hand.apply(offset)
        return point, hand, self.jacobian(poses, orientations, point)

    def command(self, q, jaw):
        self.command_issued = True
        self.targets[0, self.arm] = q
        self.targets[0, self.jaw] = jaw
        self.apply_targets()

    def apply_targets(self):
        # Navigation may have steered the wheels since the arm controller was created.
        self.targets[0, self.steer] = self.robot.get_dof_position_targets()[0, self.steer]
        self.robot.set_dof_position_targets(self.targets, self.index)

    def correct(self, target, jaw, dt):
        # Damped least squares closes the loop on both fingertip pads as the base and arm settle.
        tcp, hand, jacobian = self.geometry()
        self.correct_pose(target, self.vertical, jaw, dt, tcp, hand, jacobian)

    def correct_point(self, target, orientation, offset, jaw, dt):
        point, hand, jacobian = self.point_geometry(offset)
        self.correct_pose(target, orientation, jaw, dt, point, hand, jacobian)

    def correct_pose(self, target, orientation, jaw, dt, point, hand, jacobian):
        position_error = target - point
        angular_error = (orientation * hand.inv()).as_rotvec()
        both = np.r_[position_error, 0.2 * angular_error]
        jacobian[3:] *= 0.2
        delta = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 0.0001 * np.eye(6), both)
        increment = np.clip(4 * dt * delta, -0.65 * dt, 0.65 * dt)
        tcp_step = np.linalg.norm(jacobian[:3] @ increment)
        increment /= max(1., tcp_step / (self.tcp_speed_limit * dt))
        self.command(self.targets[0, self.arm] + increment, jaw)

    async def steps(self, duration):
        """Yield positive simulated time increments, with pause/Stop/stage-switch support."""
        start = self.timeline.get_current_time()
        last = start
        elapsed = 0.0
        while elapsed < duration:
            await self.app.next_update_async()
            if self.context.get_stage_id() != self.stage_id or self.timeline.is_stopped():
                raise InterruptedError("仿真已停止")
            now = self.timeline.get_current_time()
            dt = min(max(now - last, 0.0), 0.06)
            last = now
            if self.timeline.is_playing() and dt > 0:
                if self.motion_safety_check is not None:
                    self.motion_safety_check()
                elapsed += dt
                yield elapsed, dt

    async def motion_frames(self, seconds, phase, jaw_start, jaw, hold=0., min_arm_time=0., joint_delta=None):
        # Integrate progress so a slider change cannot jump or rewind the target.
        jaw_key = "open" if jaw < jaw_start else "close"
        jaw_distance = abs(jaw - jaw_start)
        jaw_moves = jaw_distance > 1e-6
        jaw_time = 0. if jaw_moves else seconds
        jaw_rate_limit = seconds * self.jaw_speed_limit / jaw_distance if jaw_moves else math.inf
        arm_time = 0.
        settled = 0.
        async for _, dt in self.steps(math.inf):
            required_time = min_arm_time
            if joint_delta is not None:
                # Effective TCP lever arms change as a coordinated joint move unfolds.
                tcp_distance = np.linalg.norm(self.geometry()[2][:3] @ joint_delta)
                required_time = max(required_time, 1.5 * tcp_distance / self.tcp_speed_limit)
            arm_rate = speed(phase) * (self.transfer_rate if phase == "transfer" else 1.)
            if required_time:
                arm_rate = min(arm_rate, seconds / required_time)
            jaw_rate = min(speed(jaw_key), jaw_rate_limit)
            remaining = max((seconds - arm_time) / arm_rate, (seconds - jaw_time) / jaw_rate)
            arm_time = min(seconds, arm_time + dt * arm_rate)
            jaw_time = min(seconds, jaw_time + dt * jaw_rate)
            settled += max(0., dt - remaining)
            a, j = arm_time / seconds, jaw_time / seconds
            # Use constant angular travel for the jaw to match the nominal stroke
            # time at its cap. PhysX retains the drive damping and contact forces.
            yield a*a*(3-2*a), j, dt
            if arm_time >= seconds and jaw_time >= seconds and settled >= hold:
                return

    async def move_joints(self, q_degrees, jaw, seconds, *, phase="transfer"):
        start = self.targets[0, self.arm].copy()
        jaw_start = float(self.targets[0, self.jaw])
        end = np.radians(q_degrees)
        if self.moveit is not None:
            await self._moveit_transfer(jaw, seconds, phase, goal=end)
            return
        if self.dobot_movj is not None:
            await self._move_dobot(start.astype(float), end, jaw_start, jaw, seconds, phase)
            return
        # Maximum slope of the smoothstep interpolation is 1.5.
        delta = end - start
        min_time = 1.5 * np.max(np.abs(delta) / self.joint_speed_limits)
        async for a, j, _ in self.motion_frames(seconds, phase, jaw_start, jaw,
                                                min_arm_time=min_time, joint_delta=delta):
            self.command(start + delta*a, jaw_start + (jaw-jaw_start)*j)

    async def _move_dobot(self, start, end, jaw_start, jaw, seconds, phase):
        """Request a complete PTP segment first. Resample the controller clock in simulation time."""
        lower, upper = self.robot.get_dof_limits()[0, self.arm].T
        if (end.shape != (6,) or not np.isfinite([start, end]).all() or not 0 < seconds < math.inf
                or np.any(np.minimum(start, end) < lower) or np.any(np.maximum(start, end) > upper)):
            raise RuntimeError("MovJ 起点、终点或时间无效")
        if self.motion_safety_check is not None:
            self.motion_safety_check()
        if np.max(np.abs(end - start)) <= math.radians(.001):
            # Jaw-only commands need no trajectory or controller connection.
            async for _, j, _ in self.motion_frames(seconds, phase, jaw_start, jaw):
                self.command(start, jaw_start + (jaw-jaw_start)*j)
            return

        rate = speed(phase) * (self.transfer_rate if phase == "transfer" else 1.)
        nominal = np.max(np.abs(end - start) / self.joint_speed_limits)
        velocity = int(np.clip(np.ceil(100 * nominal * rate / seconds), 1, 100))
        times, q_deg = await self.dobot_movj(self, np.degrees(start), np.degrees(end), velocity, 50)
        samples = np.radians(q_deg)
        if (times.ndim != 1 or len(times) < 2 or samples.shape != (len(times), 6)
                or not np.isfinite(times).all() or not np.isfinite(samples).all()
                or times[0] != 0. or np.any(np.diff(times) <= 0.)
                or np.any(samples < lower - 1e-6) or np.any(samples > upper + 1e-6)
                or np.max(np.abs(samples[0] - start)) > math.radians(.001)
                or np.max(np.abs(samples[-1] - end)) > math.radians(.001)):
            raise RuntimeError("越疆 MovJ 轨迹超出仿真关节范围或与点位不符")

        await self._play_path(times, samples, jaw_start, jaw, seconds, "越疆 MovJ")

    async def _moveit_transfer(self, jaw, seconds, phase, *, goal=None, target=None, orientation=None):
        if not 0 < seconds < math.inf or not math.isfinite(jaw):
            raise ValueError("MoveIt 运动参数无效")
        jaw_start = float(self.targets[0, self.jaw])
        # Capture both limits once for this segment. The model and PhysX can
        # impose lower per-axis limits than the panel settings.
        velocity, acceleration = speed("moveit_v"), speed("moveit_a")
        if not (0 < velocity <= 100 and 0 < acceleration <= 270):
            raise ValueError("MoveIt 关节速度或加速度设置无效")
        times, samples = await self.moveit(
            self, goal=goal, target=target, orientation=orientation,
            vmax=np.minimum(self.joint_speed_limits, math.radians(velocity)),
            amax=np.full(6, math.radians(acceleration)))
        lower, upper = self.robot.get_dof_limits()[0, self.arm].T
        if np.any(samples < lower - 1e-6) or np.any(samples > upper + 1e-6):
            raise RuntimeError("MoveIt 轨迹超出仿真关节范围")
        # Free joint transfers use the planner clock directly. The task's
        # nominal duration still controls separate phases and jaw timing.
        if phase != "transfer":
            times *= max(1., seconds / (speed(phase) * times[-1]))
        jaw_seconds = min(seconds, times[-1])
        await self._play_path(times, samples, jaw_start, jaw, jaw_seconds, "MoveIt")

    async def _play_path(self, times, samples, jaw_start, jaw, seconds, label):
        end = samples[-1]
        # Keep PhysX in charge of contact and the measured joint state. Limit
        # playback by slowing its clock, never by clipping individual axes.
        jaw_key = "open" if jaw < jaw_start else "close"
        jaw_delta = jaw - jaw_start
        jaw_rate_limit = self.jaw_speed_limit / abs(jaw_delta) if jaw_delta else math.inf
        j = 0. if jaw_delta else 1.
        # A single Kit update may span several feedback intervals. Consume them
        # in order and retain the fraction of the last interval for the next tick.
        deltas = np.diff(samples, axis=0)
        periods = np.maximum(np.diff(times), np.max(np.abs(deltas) / self.joint_speed_limits, axis=1))
        i, fraction = 0, 0.
        async for _, dt in self.steps(math.inf):
            budget = dt
            jacobian = self.geometry()[2][:3]
            while i < len(periods) and budget > 0.:
                period = max(periods[i], np.linalg.norm(jacobian @ deltas[i]) / self.tcp_speed_limit)
                remaining = (1. - fraction) * period
                if remaining > budget:
                    fraction += budget / period
                    break
                budget -= remaining
                i, fraction = i + 1, 0.
            arrived = i == len(periods)
            target = samples[-1] if arrived else samples[i] + fraction * deltas[i]
            j = min(1., j + dt * min(speed(jaw_key) / seconds, jaw_rate_limit))
            self.command(target, jaw_start + jaw_delta * j)
            if arrived and j >= 1.:
                break
        # The loaded PhysX drive sags under gravity (about 0.53 deg at HOME).
        settled = 0.
        last = self.robot.get_dof_positions()[0, self.arm].copy()
        async for _, dt in self.steps(1.5):
            measured = self.robot.get_dof_positions()[0, self.arm]
            velocity = self.robot.get_dof_velocities()[0, self.arm]
            error = np.max(np.abs(measured - end))
            # PhysX may report residual solver velocities at a stationary loaded pose.
            # Require measured joint displacements to stay small throughout the window.
            if label == "MoveIt":
                velocity = (measured - last) / dt
                last = measured.copy()
            slow = np.max(np.abs(velocity)) < math.radians(2.)
            settled = settled + dt if slow and error < math.radians(1.) else 0.
            if settled >= .05:
                return
        raise RuntimeError(f"{label} 轨迹已结束，仿真关节未停稳到位，最大偏差 {math.degrees(error):.2f}°")

    async def move_to(self, target_world, orientation=None, *, jaw=None, seconds=2., hold=.55):
        """Move the pad midpoint in world metres. Optional scipy Rotation is the world hand attitude."""
        if self.moveit is None:
            raise RuntimeError("指定目标位姿需要 MoveIt 模式")
        point = np.asarray(target_world, dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError("目标应为世界坐标 XYZ（米）")
        hand = self.vertical if orientation is None else orientation
        jaw = float(self.targets[0, self.jaw]) if jaw is None else jaw
        await self._moveit_transfer(jaw, seconds, "transfer", target=point, orientation=hand)
        # Compensate gravity sag at the endpoint using the existing bounded TCP servo.
        async for _, dt in self.steps(hold):
            tcp, actual, jac = self.geometry()
            if np.linalg.norm(tcp - point) > .025:
                raise RuntimeError("MoveIt 末端偏离规划点位")
            self.correct_pose(point, hand, jaw, dt, tcp, actual, jac)
        tcp, actual, _ = self.geometry()
        error = np.linalg.norm(tcp - point)
        angle = (hand * actual.inv()).magnitude()
        if error > .007 or angle > math.radians(2.):
            raise RuntimeError(f"MoveIt 末端到位偏差 {error*1000:.1f} 毫米，{math.degrees(angle):.2f}°")

    async def move_tcp(self, target_world, jaw, seconds, hold=0.55, *, phase="transfer"):
        if self.moveit is not None and phase == "transfer":
            await self.move_to(target_world, jaw=jaw, seconds=seconds, hold=hold)
            return
        target = np.asarray(target_world, dtype=float)
        start = self.geometry()[0]
        jaw_start = float(self.targets[0, self.jaw])
        min_time = 1.5 * np.linalg.norm(target - start) / self.tcp_speed_limit
        async for a, j, dt in self.motion_frames(seconds, phase, jaw_start, jaw, hold, min_time):
            self.correct(start + (target-start)*a, jaw_start + (jaw-jaw_start)*j, dt)

    async def unfold(self, side="red", locked_jaw=None):
        seed = PICK_SITES[{"red": "LeftApproach", "blue": "RightApproach"}[side]]
        await self.move_joints(OUTSIDE_RISE, HOME_JAW if locked_jaw is None else locked_jaw, 1.8)
        await self.move_joints(OUTSIDE_VERTICAL, OPEN if locked_jaw is None else locked_jaw, 2.8)
        await self.move_joints(seed, OPEN if locked_jaw is None else locked_jaw, 2.4)

    async def retract(self, locked_jaw=None, *, home=HOME):
        await self.move_joints(OUTSIDE_VERTICAL, OPEN if locked_jaw is None else locked_jaw, 2.8)
        await self.move_joints(OUTSIDE_RISE, HOME_JAW if locked_jaw is None else locked_jaw, 2.8)
        await self.move_joints(home, HOME_JAW if locked_jaw is None else locked_jaw, 1.8)
