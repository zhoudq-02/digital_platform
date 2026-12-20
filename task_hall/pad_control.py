"""SDL2 input and the NOVA5 workbench's combined P mapping, in SI units.

Only the workbench's JSON preferences are read. No robot controller, SDK,
network connection or physical gripper I/O is used.
"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

SPEEDS = (5, 10, 20, 50, 80, 100)
CONFIG = Path(__file__).resolve().parents[2] / "robotic_arm/datas/config/gamepad.json"
DPAD = {"up", "down", "left", "right"}


def preferences(path=CONFIG):
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
        speed, frame = config["default_speed"], config["p_frame"]
        if speed in SPEEDS and frame in ("base", "tool"):
            return speed, frame
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return 100, "tool"


def sticks(axes):
    """Radial 20% dead zone, separately on each physical stick."""
    values = np.asarray(axes, dtype=float)
    if values.shape != (4,) or not np.isfinite(values).all() or np.any(abs(values) > 1.001):
        raise ValueError("摇杆输入无效")
    pairs = values.reshape(2, 2)
    magnitude = np.linalg.norm(pairs, axis=1, keepdims=True)
    return (pairs * (np.clip(magnitude, .2, 1.) - .2) / (.8 * np.maximum(magnitude, .2))).ravel()


def combined(values, buttons):
    lx, ly, rx, ry = values
    linear = np.array([lx, ly, ry])
    angular = np.array([int("up" in buttons) - int("down" in buttons),
                        int("right" in buttons) - int("left" in buttons), rx])
    return linear / max(1., np.linalg.norm(linear)), angular / max(1., np.linalg.norm(angular))


class Gate:
    """Always start in arm mode. Never carry a gesture across a mode change."""
    def __init__(self):
        self.base = False
        self.ready = False
        self.centered = None
        self.previous = None

    def update(self, sample, now):
        axes, buttons = sample
        values = sticks(axes)
        if "b" in buttons:
            raise InterruptedError("B 键停止，手柄已关闭")
        edges = buttons - self.previous if self.previous is not None else set()
        self.previous = buttons
        # Feed checks SDL sample times. A slow display frame isn't a lost input.
        if "y" in edges:
            self.base = not self.base
        if "y" in buttons:
            self.ready, self.centered = False, None
        if not self.ready:
            if values.any() or buttons:
                self.centered = None
            elif self.centered is None:
                self.centered = now
            elif now - self.centered >= .3:
                self.ready = True
            return None
        grip = 0
        if not self.base and not values.any() and not DPAD.intersection(buttons):
            if buttons == {"lt"} and "lt" in edges:
                grip = -1
            elif buttons == {"rt"} and "rt" in edges:
                grip = 1
        return values, buttons, grip


def ramp_pose(velocity, spin, linear, angular, basis, percent, radius, dt):
    """Match gamepad_pose.advance_pose, replacing its fixed period with simulation dt."""
    limit = .100 * percent / 100.
    target = basis.apply(linear) * limit
    turn = basis.apply(angular) * math.radians(20) * percent / 100.
    budget = np.linalg.norm(target) + radius * np.linalg.norm(turn)
    scale = min(1., limit / max(budget, 1e-12))
    dv, dw = scale * target - velocity, scale * turn - spin
    gain = min(1., .20 * dt / max(np.linalg.norm(dv), 1e-12),
               math.radians(40) * dt / max(np.linalg.norm(dw), 1e-12))
    return velocity + gain * dv, spin + gain * dw


class Pivot:
    """Velocity feed-forward and pose feedback at the calibrated P on Link6."""
    def __init__(self, arm, tcp):
        self.arm = arm
        self.offset = tcp[:3, 3]
        self.radius = np.linalg.norm(self.offset)
        self.axes = Rotation.from_matrix(tcp[:3, :3])
        self.stiffness = arm.robot.get_dof_stiffnesses()[0, arm.arm].copy()
        self.lower, self.upper = arm.robot.get_dof_limits()[0, arm.arm].T.copy()
        self.moving = False

    def pose(self):
        links = self.arm.robot.get_link_transforms()[0]
        orientations = Rotation.from_quat(links[:, 3:].copy())
        index = self.arm.joint_links[-1]
        flange = orientations[index]
        point = links[index, :3] + flange.apply(self.offset)
        return point, flange * self.axes, self.arm.jacobian(links, orientations, point)

    def stop(self):
        if self.moving:
            arm = self.arm
            # Cancel the moving target while retaining the torque needed to
            # hold this pose. Floating-base forces precede the joint entries.
            gravity = arm.robot.get_gravity_compensation_forces()[0, -arm.targets.shape[1]:]
            q = arm.robot.get_dof_positions()[0, arm.arm] + gravity[arm.arm] / self.stiffness
            arm.command(np.clip(q, self.lower, self.upper), arm.targets[0, arm.jaw])
            self.moving = False

    def step(self, linear, angular, frame, percent, dt):
        if not linear.any() and not angular.any():
            self.stop()
            return
        arm = self.arm
        point, attitude, jac = self.pose()
        if not self.moving:
            self.goal, self.direction = point, attitude
            self.v, self.w = np.zeros(3), np.zeros(3)
            self.moving = True
        error = self.goal - point
        twist = (self.direction * attitude.inv()).as_rotvec()
        if np.linalg.norm(error) > .012 or np.linalg.norm(twist) > math.radians(3):
            raise RuntimeError("综合 P 跟随误差过大，已停止")
        basis = self.direction if frame == "tool" else Rotation.from_quat(arm.robot.get_root_transforms()[0, 3:])
        v, w = ramp_pose(self.v, self.w, linear, angular, basis, percent, self.radius, dt)
        dp = (self.v + v) * (.5 * dt)
        da = (self.w + w) * (.5 * dt)
        self.v, self.w = v, w
        self.goal = self.goal + dp
        self.direction = Rotation.from_rotvec(da) * self.direction
        # Damped inverse at P includes the linear compensation for rotating an offset tool.
        jac[3:] *= .2
        correction = np.r_[dp + 8*dt*error, .2*(da + 8*dt*twist)]
        dq = jac.T @ np.linalg.solve(jac @ jac.T + .0001*np.eye(6), correction)
        dq /= max(1., np.max(abs(dq) / (arm.joint_speed_limits * dt)))
        q = arm.targets[0, arm.arm] + dq
        if not np.isfinite(q).all() or np.any(q < self.lower) or np.any(q > self.upper):
            raise RuntimeError("综合 P 到达关节限位，已停止")
        arm.command(q, arm.targets[0, arm.jaw])


class Driver:
    """Own the articulation while the controller is enabled."""
    def __init__(self, stage, arm, wheels, speed, percent, frame, strafe):
        from pxr import UsdGeom

        tcp = stage.GetPrimAtPath("/World/Robot/Arm/Link6/TCP")
        if not tcp:
            raise RuntimeError("场景缺少 Link6/TCP 夹持中心")
        self.pivot = Pivot(arm, np.asarray(UsdGeom.Xformable(tcp).GetLocalTransformation()).T)
        self.wheels, self.arm, self.speed = wheels, arm, speed
        self.percent, self.frame, self.strafe = percent, frame, strafe
        self.gate = Gate()
        self.drive = np.zeros(3)
        self.moved = False
        self.gripping = False
        self.jaw_min, self.jaw_max = arm.robot.get_dof_limits()[0, arm.jaw].copy()

    def stop(self):
        self.drive.fill(0)
        self.wheels.command(0., 0.)
        self.pivot.stop()
        if self.gripping:
            q = self.arm.robot.get_dof_positions()[0, self.arm.jaw]
            self.arm.command(self.arm.targets[0, self.arm.arm], q)
            self.gripping = False

    def step(self, sample, now, dt):
        request = self.gate.update(sample, now)
        if request is None or dt < 0 or dt > .15:
            self.stop()
            return
        values, buttons, grip = request
        dt = min(dt, .06)
        if self.gate.base:
            rx, ry = values[2:]
            if not (rx or ry):
                self.stop()
                return
            self.moved = True
            forward = self.speed("forward")
            travel = forward if ry < 0 else self.speed("reverse")
            turn = 0. if self.strafe else -rx * self.speed("turn")
            side = -rx * forward if self.strafe else 0.
            desired = np.array([-ry * travel, turn, side])
            change = np.array([.60, 1.8, .60]) * dt
            # Ramp up, but don't coast on the previous axis or a higher slider setting.
            self.drive = np.clip(desired, np.minimum(self.drive, 0.) - change,
                                 np.maximum(self.drive, 0.) + change)
            self.wheels.command(*self.drive)
            if self.wheels.blocked:
                self.drive.fill(0)
            return
        linear, angular = combined(values, buttons)
        if grip:
            self.moved = self.gripping = True
            self.arm.command(self.arm.targets[0, self.arm.arm], self.jaw_min if grip < 0 else self.jaw_max)
        if linear.any() or angular.any():
            if dt == 0:
                return
            self.moved = True
        self.pivot.step(linear, angular, self.frame, self.percent, dt)
