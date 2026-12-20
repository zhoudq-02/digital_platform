"""Move the restroom's vertical carriage through its PhysX articulation drive."""
import math


LIFT = "/World/Robot/RestroomRiserJoint"


class RestroomLift:
    def __init__(self, arm):
        self.arm = arm
        names = list(arm.robot.shared_metatype.dof_names)
        joint = arm.context.get_stage().GetPrimAtPath(LIFT)
        if not joint or joint.GetName() not in names:
            raise RuntimeError("卫生间机器人缺少可控制的升降柱")
        self.dof = names.index(joint.GetName())
        self.minimum = float(joint.GetAttribute("physics:lowerLimit").Get())
        self.maximum = float(joint.GetAttribute("physics:upperLimit").Get())
        self.home = float(joint.GetAttribute("lift:exchangeHeight").Get())
        transit_height = joint.GetAttribute("lift:transitHeight").Get()
        self.transit = self.home if transit_height is None else float(transit_height)
        fixture_height = joint.GetAttribute("lift:fixtureHeight").Get()
        self.fixture_height = self.home if fixture_height is None else float(fixture_height)
        self.speed = float(arm.robot.get_dof_max_velocities()[0, self.dof])

    def extension_for(self, fixture):
        extension = fixture.GetAttribute("lift:fixtureHeight").Get()
        return self.fixture_height if extension is None else float(extension)

    @property
    def height(self):
        """Measured extension relative to the retracted carriage, in metres."""
        return float(self.arm.robot.get_dof_positions()[0, self.dof])

    async def wait_for_arm(self):
        # The arm's joint command can finish before the wrist reaches the carry pose.
        arm = self.arm
        settled = 0.
        async for _, dt in arm.steps(4.):
            actual = arm.robot.get_dof_positions()[0, arm.arm]
            velocity = arm.robot.get_dof_velocities()[0, arm.arm]
            error = max(abs(arm.targets[0, arm.arm] - actual))
            settled = settled + dt if error < .025 and max(abs(velocity)) < .065 else 0.
            if settled >= .15:
                return
        raise RuntimeError("机械臂尚未在避让姿态停稳，动作已停止")

    async def move(self, extension):
        extension = float(extension)
        if not math.isfinite(extension) or not self.minimum - 1e-6 <= extension <= self.maximum + 1e-6:
            raise ValueError("升降高度超出模型行程")
        extension = min(max(extension, self.minimum), self.maximum)
        start = self.height
        if (abs(start - extension) < .0025
                and abs(self.arm.targets[0, self.dof] - extension) < 1e-5):
            return
        await self.wait_for_arm()
        start = self.height
        # Reserve room for the drive to track the trajectory below the solver's speed cap.
        travel_time = abs(extension - start) / self.speed
        duration = max(.40, 1.5 * travel_time / .82)
        timeout = duration + travel_time + .85
        settled = 0.
        async for elapsed, dt in self.arm.steps(timeout):
            progress = min(elapsed / duration, 1.)
            blend = progress**2 * (3. - 2. * progress)
            self.arm.targets[0, self.dof] = start + blend * (extension - start)
            self.arm.apply_targets()
            settled = settled + dt if progress >= 1. and abs(self.height - extension) <= .0025 else 0.
            if settled >= .15:
                return
        self.arm.targets[0, self.dof] = self.height
        self.arm.apply_targets()
        raise RuntimeError(f"升降柱未到达 {extension * 1000:.0f} 毫米位置")
