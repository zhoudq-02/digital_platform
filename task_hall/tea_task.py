"""Prepare a preloaded tea cup with an automatic hot-water dispenser and serve it."""
import runpy
from pathlib import Path

import numpy as np
import omni.physics.tensors as tensors
import omni.timeline
import omni.usd
from pxr import Gf, Usd, UsdGeom
from scipy.spatial.transform import Rotation

_motion = runpy.run_path(str(Path(__file__).with_name("arm_motion.py")))
ArmMotion = _motion["ArmMotion"]
OPEN, CLOSED = _motion["OPEN"], _motion["CLOSED"]
STATION = "/World/Stations/Tea"
STOWED_SPOUT = 0.166


def reset_visuals(stage):
    """Return the dispenser and cup appearance to the authored dry, empty state."""
    if not stage:
        return
    layer = stage.GetSessionLayer()
    for prim_name, names in (
            ("Flow", ("visibility",)),
            ("Dispenser/Spout", ("xformOp:translate",)),
            ("Cup/Liquid", ("visibility", "xformOp:translate", "primvars:displayColor")),
            ("Looks/Tea/Surface", ("inputs:diffuseColor",))):
        prim_path = f"{STATION}/{prim_name}"
        spec = layer.GetPrimAtPath(prim_path)
        if spec:
            for name in names:
                attr = layer.GetPropertyAtPath(f"{prim_path}.{name}")
                if attr:
                    spec.RemoveProperty(attr)


def world(stage, name):
    prim = stage.GetPrimAtPath(f"{STATION}/{name}")
    return np.array(UsdGeom.XformCache().GetLocalToWorldTransform(prim).ExtractTranslation())


class TeaService:
    def __init__(self, stage, physics):
        self.stage = stage
        self.arm = ArmMotion(stage, physics)
        self.cup = physics.create_rigid_body_view(STATION + "/Cup")
        if self.cup.count != 1:
            raise RuntimeError("茶杯的物理状态不可用")
        self.start, self.brew, self.serve = (world(stage, "Targets/" + name)
                                              for name in ("CupStart", "Brew", "Serve"))
        station = stage.GetPrimAtPath(STATION)
        matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(station)).T
        self.arm.vertical = Rotation.from_matrix(matrix[:3, :3] @ np.diag([1., -1., -1.]))
        self.away = matrix[:3, :3] @ [-0.15, -0.04, 0.10]

    def pose(self):
        return self.cup.get_transforms()[0].copy()

    def resting(self, mark):
        pose = self.pose()
        vel = self.cup.get_velocities()[0]
        upright = Rotation.from_quat(pose[3:]).as_matrix()[2, 2]
        return (np.linalg.norm(pose[:2] - mark[:2]) < .012
                and abs(pose[2] - mark[2]) < .0035 and upright > .985
                and np.linalg.norm(vel[:3]) < .018 and np.linalg.norm(vel[3:]) < .13)

    async def transfer(self, dest, on_phase, pick_label, move_label):
        start = self.pose()[:3]
        grip = start + [0, 0, .002]
        raised = start + [0, 0, .102]
        high_dest = dest + [0, 0, .102]
        on_phase(pick_label)
        await self.arm.move_tcp(raised, OPEN, 1.15)
        await self.arm.move_tcp(grip, OPEN, 1.55, phase="lower")
        if np.linalg.norm(self.arm.geometry()[0] - grip) > .007:
            raise RuntimeError("夹爪未到达茶杯")
        await self.arm.move_tcp(grip, CLOSED, .65, .5, phase="close")
        on_phase(move_label)
        await self.arm.move_tcp(raised, CLOSED, 1.55, phase="lift")
        lift = float(self.pose()[2] - start[2])
        if lift < .075 or np.linalg.norm(self.pose()[:3] - raised) > .013:
            raise RuntimeError("茶杯未随夹爪抬起")
        self.arm.moveit_attached = STATION + "/Cup"
        await self.arm.move_tcp(high_dest, CLOSED, 1.9)
        if np.linalg.norm(self.pose()[:3] - high_dest) > .018:
            raise RuntimeError("茶杯在移动途中偏离夹爪")
        # The last millimetre is allowed to settle through physical tabletop contact.
        await self.arm.move_tcp(dest + [0, 0, .0035], CLOSED, 1.55, .30, phase="lower")
        on_phase("松爪放杯")
        await self.arm.move_tcp(dest + [0, 0, .0035], OPEN, .65, .45, phase="open")
        self.arm.moveit_attached = None
        await self.arm.move_tcp(high_dest, OPEN, 1.20, .40, phase="lift")
        if not self.resting(dest):
            raise RuntimeError("茶杯未在目标杯位立稳")
        return {"lift_m": lift, "center_m": self.pose()[:3].tolist()}

    def attr(self, prim, key, value):
        self.stage.GetPrimAtPath(f"{STATION}/{prim}").GetAttribute(key).Set(value)

    async def spout(self, extend):
        async for elapsed, _ in self.arm.steps(.8):
            t = min(elapsed / .8, 1.)
            d = STOWED_SPOUT * (1. - t if extend else t)
            with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
                self.attr("Dispenser/Spout", "xformOp:translate", Gf.Vec3d(d, 0, 0))

    async def fill(self, on_phase):
        await self.arm.move_tcp(self.brew + self.away, OPEN, 1.4)
        on_phase("出水口就位")
        await self.spout(True)
        if not self.resting(self.brew):
            raise RuntimeError("注水前茶杯未就位")
        # The stream, liquid surface and diffusion colour are display approximations.
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            self.attr("Flow", "visibility", "inherited")
            self.attr("Cup/Liquid", "visibility", "inherited")
            self.attr("Looks/Tea/Surface", "inputs:diffuseColor", Gf.Vec3f(.67, .46, .20))
        on_phase("注水泡茶")
        async for elapsed, _ in self.arm.steps(3.0):
            if not self.resting(self.brew):
                raise RuntimeError("注水期间茶杯移位")
            t = min(elapsed/3.0, 1.)
            with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
                self.attr("Cup/Liquid", "xformOp:translate", Gf.Vec3d(0, 0, -.013 + .029*t))
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            self.attr("Flow", "visibility", "invisible")
        on_phase("茶叶浸泡中")
        await self.spout(False)
        async for elapsed, _ in self.arm.steps(2.4):
            if not self.resting(self.brew):
                raise RuntimeError("浸泡期间茶杯移位")
            t = min(elapsed/2.4, 1.)
            color = Gf.Vec3f(.67-.32*t, .46-.35*t, .20-.175*t)
            with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
                self.attr("Looks/Tea/Surface", "inputs:diffuseColor", color)
                self.attr("Cup/Liquid", "primvars:displayColor", [color])

    async def run(self, on_phase, on_item_done):
        if np.linalg.norm(self.arm.robot.get_root_transforms()[0, :2] - world(self.stage, "Dock")[:2]) > .045:
            raise RuntimeError("小车未停稳在茶台")
        if not self.resting(self.start):
            raise RuntimeError("请复位并检查茶杯起始位置")
        on_phase("靠近备茶位")
        await self.arm.unfold("red")
        prep = await self.transfer(self.brew, on_phase, "夹取待泡茶杯", "将茶杯移至注水位")
        on_item_done("cup", prep)
        await self.fill(on_phase)
        on_item_done("brew", {"simulated_fill": 1.0})
        served = await self.transfer(self.serve, on_phase, "夹取已泡好的茶杯", "将茶杯送至出杯位")
        on_phase("出杯后收回机械臂")
        await self.arm.move_tcp(self.start + [0, 0, .10], OPEN, 1.5)
        await self.arm.retract()
        if not self.resting(self.serve):
            raise RuntimeError("出杯后茶杯未立稳")
        on_item_done("serve", served)
        return {"cup": prep, "brew": True, "serve": served}


async def run_tea(drive_to, on_phase, on_item_done):
    await drive_to("Tea")
    context = omni.usd.get_context()
    stage = context.get_stage()
    if not stage or not omni.timeline.get_timeline_interface().is_playing():
        raise InterruptedError("沏茶仿真已停止")
    physics = tensors.create_simulation_view("numpy", stage_id=context.get_stage_id())
    service = TeaService(stage, physics)
    try:
        return await service.run(on_phase, on_item_done)
    finally:
        if context.get_stage() == stage:
            # A canceled task or a displaced cup must stop the water immediately.
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                service.attr("Flow", "visibility", "invisible")
