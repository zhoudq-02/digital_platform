"""Cartesian tool tracking for the public restroom's interchangeable heads."""
import numpy as np
from scipy.spatial.transform import Rotation


class ToolMotion:
    def __init__(self, arm, speed):
        self.arm = arm
        self.speed = speed
        lower, upper = arm.robot.get_dof_limits()[0, arm.arm].T
        self.lower = lower + .015
        self.upper = upper - .015

    @staticmethod
    def outer_wall(kind, normal):
        # Side and front rasters carry a horizontal approach direction.
        return kind in ("Toilet", "Urinal") and abs(normal[2]) < .001

    @staticmethod
    def vacuum_gap(kind, normal):
        if ToolMotion.outer_wall(kind, normal):
            return .018 if kind == "Urinal" else .012
        return {"Vanity": .007, "Squat": .027, "Urinal": .024, "Toilet": .011}[kind]

    @staticmethod
    def orientation(normal, forward, tool, kind, relative):
        """Keep the drive body above the opening and bias the wrist on deep reaches."""
        normal = np.array(normal, dtype=float)
        normal /= np.linalg.norm(normal)
        up = np.array([0., 0., 1.])
        if tool == "vacuum" and ToolMotion.outer_wall(kind, normal):
            # Carry the neck outside the bowl, pointed down and inwards.
            z = -.42*normal - .91*up
            if kind == "Urinal":
                z = (.16*forward - up if normal @ forward < -.99
                     else .65*forward + .19*normal - .76*up)
            z /= np.linalg.norm(z)
            x = np.cross(normal, -z)
            x /= np.linalg.norm(x)
            return Rotation.from_matrix(np.column_stack((x, np.cross(z, x), z)))
        if tool == "vacuum" and kind == "Toilet":
            # Turn the offset nozzle at mid-seat to keep the wrist clear of the cistern.
            lateral = np.cross(up, forward)
            travel = np.clip((relative @ forward - .51) / .12, 0., 1.)
            roll = np.copysign(np.pi * travel**2 * (3. - 2. * travel), -(relative @ lateral))
            roll_reference = -np.cos(roll) * lateral + np.sin(roll) * forward
        else:
            roll_reference = forward
        if kind == "Vanity" and tool == "spray":
            # Angle the stream across the basin so the wrist stays in front
            # of the mixer while targeting the far wall under its spout.
            tilt = np.clip(.24 + 3.2 * (relative @ forward), 0., .80)
            tool_z = np.sin(tilt) * forward - np.cos(tilt) * up
            roll_reference = np.cross(up, forward)
        elif kind == "Vanity":
            reach = relative - .10*forward
            reach[2] = 0.
            horizontal = np.linalg.norm(reach)
            tilt = np.clip((horizontal - .51) * 2.2, 0., .60)
            if tool == "vacuum":
                tilt = min(tilt, .35)
            tool_z = np.sin(tilt) * reach / max(.001, horizontal) - np.cos(tilt) * up
            if tool == "vacuum":
                roll_reference = np.cross(up, forward)
                # Avoid the inner wrist singularity when crossing in front
                # of the basin. Pitch about the wide edge, keeping it level.
                across = abs(relative @ roll_reference)
                depth = relative @ forward
                if across < .260 and depth < .45:
                    ramp = np.clip((.45-depth)/.070, 0., 1.)
                    bias = .20 * ramp**2 * (3.-2.*ramp) * np.cos(np.pi*.5*across/.260)**2
                    tool_z = -np.sin(bias)*forward - np.cos(bias)*up
        elif kind == "Urinal":
            # Angle the tool inward, so the barrel and gripper clear the front lip.
            tilt = 0.68 if tool == "brush" else .58
            sideways = normal - np.dot(normal, forward)*forward
            sideways[2] = 0.
            tool_z = np.sin(tilt) * forward - np.cos(tilt) * np.array([0., 0., 1.]) - .17 * sideways
            if tool == "vacuum":
                roll_reference = np.cross(forward, up)
        elif kind == "Squat":
            distance = np.dot(relative, forward)
            tilt = np.clip((distance - .63) * 1.85, 0., .42)
            if tool == "vacuum":
                tilt = min(.94, tilt + max(0., distance - .76) * 2.7)
                roll_reference = np.cross(forward, up)
            elif tool == "brush":
                tilt = min(.64, tilt + max(0., distance - .76) * 1.35)
                tilt -= np.clip((.575 - distance)*1.5, 0., .20)
            elif tool == "spray":
                roll_reference = np.cross(forward, up)
            tool_z = np.sin(tilt) * forward - np.cos(tilt) * np.array([0., 0., 1.])
        elif kind == "Toilet" and tool == "spray":
            # Keep the nozzle over the seat opening and aim out at the inner wall.
            tool_z = -.45 * normal - .85 * up
            roll_reference = np.cross(up, forward)
        elif tool == "brush":
            tool_z = -.28 * normal - np.array([0., 0., .82]) + 0.29 * forward
        else:
            tool_z = -.24 * normal - np.array([0., 0., .85])
        tool_z /= np.linalg.norm(tool_z)
        tool_x = roll_reference - np.dot(roll_reference, tool_z) * tool_z
        tool_x /= np.linalg.norm(tool_x)
        frame = Rotation.from_matrix(np.column_stack((tool_x, np.cross(tool_z, tool_x), tool_z)))
        if kind == "Squat" and tool == "brush":
            # The round head can roll on its axis. Bring the offset wrist back
            # toward the vehicle on the deep strokes rather than straightening the elbow.
            frame *= Rotation.from_euler("z", -55., degrees=True)
        elif kind == "Urinal" and tool == "brush":
            # Roll the round head to keep the fingers off the front bowl lip.
            frame *= Rotation.from_euler("z", 18., degrees=True)
        return frame

    def solve(self, point, rotation, offset, seeds):
        """Solve for a nearby configuration using the six measured joint frames."""
        arm = self.arm
        poses = arm.robot.get_link_transforms()[0]
        q0 = arm.robot.get_dof_positions()[0, arm.arm].astype(float)
        frames = Rotation.from_quat(poses[:, 3:])
        reference_axes = frames[arm.joint_links].as_matrix()[:, :, 2]
        reference_origins = poses[arm.joint_links, :3].astype(float)
        hand = frames[arm.hand]
        reference_point = poses[arm.hand, :3] + hand.apply(offset)
        for seed in seeds:
            q = np.clip(seed, self.lower, self.upper)
            for _ in range(55):
                prefix = np.eye(3)
                shift = np.zeros(3)
                axes = []
                origins = []
                for axis, origin, delta in zip(reference_axes, reference_origins, q - q0):
                    axes.append(prefix @ axis)
                    origins.append(prefix @ origin + shift)
                    turn = Rotation.from_rotvec(axis * delta).as_matrix()
                    shift += prefix @ (origin - turn @ origin)
                    prefix = prefix @ turn
                current = prefix @ reference_point + shift
                residual = point - current
                angular_error = (rotation * (Rotation.from_matrix(prefix) * hand).inv()).as_rotvec()
                if np.linalg.norm(residual) < .003 and np.linalg.norm(angular_error) < .03:
                    return q
                axes = np.asarray(axes)
                jac = np.vstack((np.cross(axes, current - origins).T, .23 * axes.T))
                error = np.r_[residual, .23 * angular_error]
                delta = jac.T @ np.linalg.solve(jac @ jac.T + .0002 * np.eye(6), error)
                q = np.clip(q + np.clip(delta, -.22, .22), self.lower, self.upper)
        return None

    async def move(self, target, orientation, offset, jaw, seconds, *, phase="transfer"):
        """Move the active tool from its measured pose while interpolating wrist orientation."""
        arm = self.arm
        start, hand, _ = arm.point_geometry(offset)
        angular = (orientation * hand.inv()).as_rotvec()
        target = np.asarray(target)
        time_limit = 1.5 * np.linalg.norm(target - start) / arm.tcp_speed_limit
        async for progress, _, dt in arm.motion_frames(seconds, phase, jaw, jaw, .65, time_limit):
            aim = Rotation.from_rotvec(angular * progress) * hand
            arm.correct_point(start + progress*(target - start), aim, offset, jaw, dt)

    async def transfer(self, target, orientation, offset, jaw, *, phase="transfer"):
        """Hold the clearance corridor while the measured tool follows it."""
        arm = self.arm
        start, hand, _ = arm.point_geometry(offset)
        target = np.asarray(target)
        offset_world = target - start
        angle = (orientation * hand.inv()).as_rotvec()
        linear_rate, angular_rate = (.135, .75) if phase == "transfer" else (.095, .55)
        distance = np.linalg.norm(offset_world)
        duration = max(.4, distance / linear_rate, np.linalg.norm(angle) / angular_rate)
        min_time = distance / arm.tcp_speed_limit
        progress = 0.
        stalled = 0.
        async for _, dt in arm.steps(duration * 8. + 5.):
            point, measured, _ = arm.point_geometry(offset)
            aim = start + progress * offset_world
            facing = Rotation.from_rotvec(progress * angle) * hand
            if np.linalg.norm(point - aim) < .014 and (facing * measured.inv()).magnitude() < .20:
                if progress >= 1.:
                    return
                travel_time = max(duration / self.speed(phase), min_time)
                progress = min(1., progress + dt / travel_time)
                stalled = 0.
            else:
                stalled += dt
                if stalled > 3.:
                    break
            aim = start + progress * offset_world
            facing = Rotation.from_rotvec(progress * angle) * hand
            arm.correct_point(aim, facing, offset, jaw, dt)
        raise RuntimeError("机械臂无法沿安全通道移动，清洁已停止。")

    async def settle(self, target, orientation, offset, jaw, *, limit=2.5):
        arm = self.arm
        async for _, dt in arm.steps(limit):
            arm.correct_point(target, orientation, offset, jaw, dt)
            point, hand, _ = arm.point_geometry(offset)
            if (np.linalg.norm(point - target) < .012
                    and (orientation * hand.inv()).magnitude() < .13):
                return
        point, _, _ = arm.point_geometry(offset)
        raise RuntimeError(f"清洁工具未到达目标，偏差 {np.linalg.norm(point-target)*100:.1f} 厘米")
