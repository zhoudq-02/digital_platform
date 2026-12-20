"""Four independently steered driving modules. Commands are in the body frame."""

import numpy as np


def wheel_commands(xy, radius, limit, angles, vx, vy, yaw):
    # Contact velocities of a rigid planar body. Reverse rolling direction
    # instead of steering a module through 180 degrees when backing out.
    u = vx - yaw * xy[:, 1]
    v = vy + yaw * xy[:, 0]
    speed = np.hypot(u, v)
    heading = np.arctan2(v, u)
    reverse = np.abs(heading) > np.pi / 2
    heading = np.where(reverse, heading - np.copysign(np.pi, heading), heading)
    speed = np.where(reverse, -speed, speed)
    # Hysteresis near lateral travel prevents chatter at the +-90° crossover.
    alt = heading - np.copysign(np.pi, heading)
    flip = (np.abs(alt) < np.deg2rad(98)) & (np.abs(alt - angles) < np.abs(heading - angles))
    heading = np.where(flip, alt, heading)
    speed = np.where(flip, -speed, speed)
    heading = np.where(np.abs(speed) < 1e-6, angles, heading)
    # Pause traction while aligning to a new direction, particularly before
    # spinning in place and after a spin. Preserve curvature at saturation.
    err = np.max(np.abs(heading - angles))
    gain = np.clip(1.0 - (err - 0.05) / 0.25, 0.0, 1.0)
    return heading, speed * gain / (radius * max(1.0, np.max(np.abs(speed)) / limit))


class Swerve:
    def __init__(self, robot, chassis):
        self.robot = robot
        names = list(robot.shared_metatype.dof_names)
        modules = ("front_left", "front_right", "rear_left", "rear_right")
        self.drive = [names.index("drive_" + key + "_joint") for key in modules]
        self.steer = [names.index("steer_" + key + "_joint") for key in modules]
        self.index = np.array([0], dtype=np.uint32)

        def spec(key):
            return chassis.GetAttribute("mobile:" + key).Get()

        half_x, half_y = spec("wheelbase") / 2, spec("wheelSeparation") / 2
        self.xy = np.array([(x, y) for x in (half_x, -half_x) for y in (half_y, -half_y)])
        self.radius = spec("wheelRadius")
        self.limit = spec("maxDriveSpeed")

    def command(self, vx, yaw, vy=0.0):
        robot = self.robot
        angles = robot.get_dof_positions()[0, self.steer]
        heading, rolling = wheel_commands(self.xy, self.radius, self.limit, angles, vx, vy, yaw)
        pos = robot.get_dof_position_targets().copy()
        vel = robot.get_dof_velocity_targets().copy()
        pos[0, self.steer] = heading
        vel[0, self.drive] = rolling
        robot.set_dof_position_targets(pos, self.index)
        robot.set_dof_velocity_targets(vel, self.index)
