"""Vertical tool exchange between the wrist quick coupler and chassis rack."""
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import runpy

import numpy as np
from omni.physx import get_physx_simulation_interface
from omni.physx.bindings._physx import ContactEventType
from pxr import Gf, PhysicsSchemaTools, Sdf, Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation


_HAND = "/World/Robot/Arm/gripper_base_link"
_COUPLER = _HAND + "/ToolCoupler"
_RACK = "/World/Robot/Base/chassis/CleaningToolRack"
_BODIES = "/World/Robot/DetachableTools"
_JOINTS = "/World/Robot/ToolLatches"
_CAM_JAWS = Sdf.Path("/World/Robot/RackCamJaws")
_CAM_PIVOT = np.array([.034, 0., 0.])
_CARRY = (0, 48, -94, -28, 90, 0)
_BRUSH_CARRY = (0, 49, -94, -19, 90, 0)
_TILT = Rotation.from_euler("y", -19., degrees=True)
# Raise the longest tool above the cabinet rim before travelling sideways.
_RACK_CLEARANCE = .205
_JAW = 0.
_BRUSH_CAPACITY = 24
_VACUUM_REACH = .115
_HOSE = runpy.run_path(str(Path(__file__).with_name("restroom_hose.py")))
_SPRAY = runpy.run_path(str(Path(__file__).with_name("restroom_spray.py")))


@dataclass(frozen=True)
class Tool:
    node: str
    label: str
    tip: tuple
    footprint: tuple
    prepose: tuple


def tip_at(z):
    return (0., 0., z)


TOOLS = {
    "vacuum": Tool("Vacuum", "吸尘吸头", (0., .086, .113), (.200, .023),
                   (252.903, 47.307, -147.187, 14.181, 70.941, 156.626)),
    "spray": Tool("ToiletCloth", "喷水喷头", tip_at(.097583), (.090, .070),
                  (180.460, 31.305, -149.942, 48.093, 88.185, 84.623)),
    "brush": Tool("Brush", "一次性马桶刷", tip_at(.177), (.048, .048),
                  (147.445, 7.311, -136.634, 56.759, 98.915, 53.278)),
}


def cleaning_footprint(tool, compact):
    if tool == "spray" and compact:
        return (2 * _SPRAY["BASIN_HALF_WIDTH"], TOOLS["spray"].footprint[1])
    return TOOLS[tool].footprint


class ToolRack:
    """Lift and lower each tool upright through its horizontal holder."""

    def __init__(self, stage, layer, arm, *, compact=False):
        self.stage = stage
        self.layer = layer
        self.arm = arm
        self.held = None
        self._compact = compact
        self._at_rack_clearance = False
        self._loaded_clearance = None
        self._rear_angle = -180 if compact else 180
        self.surfaces = set()
        self.touching = set()
        self.contact_reports = 0
        self.subscription = None
        self._assets = stage.GetPrimAtPath(_RACK)
        coupler = stage.GetPrimAtPath(_COUPLER)
        if not self._assets or not coupler:
            raise RuntimeError("卫生间场景缺少车载工具架或腕部快换座")
        self.mount = np.asarray(coupler.GetAttribute("xformOp:translate").Get())
        self._lamp = coupler.GetChild("StatusLamp").GetAttribute("primvars:displayColor")
        self._pins = []
        self._pin_collision = []
        for name in ("LeftLockPin", "RightLockPin"):
            pin = coupler.GetChild(name)
            if not pin or not all(pin.GetAttribute(attr) for attr in (
                    "xformOp:translate", "latch:retractedPosition", "latch:engagedPosition")):
                raise RuntimeError("腕部快换座缺少内扣锁销")
            side = name.removesuffix("LockPin")
            self._pin_collision.append(tuple(
                coupler.GetChild(f"{side}PinCollision{step}").GetAttribute("physics:collisionEnabled")
                for step in range(5)
            ))
            self._pins.append((pin.GetAttribute("xformOp:translate"),
                               pin.GetAttribute("latch:retractedPosition").Get(),
                               pin.GetAttribute("latch:engagedPosition").Get()))
        self._pin_step = next((i for i, shape in enumerate(self._pin_collision[0]) if shape.Get()), 0)
        self._consumed = self._assets.GetAttribute("tools:usedBrushHeads")
        self._slot_tool = None
        self._cam_pads = {
            key: tuple(_CAM_JAWS.AppendPath(f"{tool.node}/{jaw}/CamPadCollider")
                       for jaw in ("LeftJaw", "RightJaw"))
            for key, tool in TOOLS.items()
        }
        for key, pads in self._cam_pads.items():
            if not all(stage.GetPrimAtPath(path) for path in pads):
                raise RuntimeError(f"车载工具架缺少{TOOLS[key].label}的被动卡扣")
        self.bodies = arm.physics.create_rigid_body_view(_BODIES + "/*")
        self.body_indices = {path.rsplit("/", 1)[-1]: i for i, path in enumerate(self.bodies.prim_paths)}
        if not all(tool.node in self.body_indices for tool in TOOLS.values()):
            raise RuntimeError("场景缺少可扣合的工具刚体")
        self._extension = 0.
        self._retracted = {}
        self._suction_hose = _HOSE["SuctionHose"](stage, layer)
        self._vacuum_nozzle = UsdGeom.Xformable(stage.GetPrimAtPath(_BODIES + "/Vacuum/FloorNozzle"))
        self._outlet = UsdGeom.Xformable(self._vacuum_nozzle.GetPrim().GetChild("HosePort")).GetLocalTransformation()
        self._vacuum_rack_joint = UsdPhysics.Joint.Get(stage, _JOINTS + "/VacuumRack")
        self._vacuum_was_parked = True
        self._sprayer = _SPRAY["SpraySystem"](stage, layer)
        self._spray_rack_joint = UsdPhysics.Joint.Get(stage, _JOINTS + "/" + TOOLS["spray"].node + "Rack")
        self._spray_was_parked = True

    def update_hose(self):
        # Use live rigid-body transforms throughout the vertical transfer.
        spray_parked = self._spray_rack_joint.GetJointEnabledAttr().Get()
        if not spray_parked or not self._spray_was_parked:
            self._sprayer.update(*self._tool_pose("spray"), self.arm.robot.get_root_transforms()[0],
                                 self.arm.timeline.get_current_time())
        self._spray_was_parked = spray_parked

        parked = self._vacuum_rack_joint.GetJointEnabledAttr().Get()
        if parked and self._vacuum_was_parked and self._suction_hose.settled:
            return
        tool_origin, tool_rotation = self._tool_pose("vacuum")
        chassis = self.arm.robot.get_root_transforms()[0]
        to_chassis = Rotation.from_quat(chassis[3:]).inv()
        fitting = self._outlet * self._vacuum_nozzle.GetLocalTransformation()
        to_hose = to_chassis * tool_rotation
        end = to_chassis.apply(tool_origin - chassis[:3]) + to_hose.apply(fitting.ExtractTranslation())
        axis = to_hose.apply(fitting.TransformDir(Gf.Vec3d(0., 1., 0.)))
        self._suction_hose.update(end, axis, chassis[:3], to_chassis.inv(), parked=parked,
                                  time=self.arm.timeline.get_current_time())
        self._vacuum_was_parked = parked

    @property
    def tip(self):
        return self.mount + self.tip_in_tool_frame

    @property
    def tip_in_tool_frame(self):
        return np.asarray(TOOLS[self.held].tip) + [0., 0., self._extension]

    @property
    def footprint(self):
        return cleaning_footprint(self.held, self._compact)

    spray_standoff = _SPRAY["_JET_RANGE"]
    basin_standoff = _SPRAY["BASIN_JET_RANGE"]

    @property
    def face_path(self):
        face = "WorkingFaceExtended" if self._extension else "WorkingFace"
        return Sdf.Path(_BODIES + "/" + TOOLS[self.held].node + "/" + face)

    def _set_body_collisions(self, root, extended=False):
        colliders = root.GetChild("BodyColliders")
        if not colliders:
            return
        for shape in colliders.GetChildren():
            name = shape.GetName()
            if name.endswith("Extended"):
                deployed = extended
            elif colliders.GetChild(name + "Extended"):
                deployed = not extended
            else:
                deployed = True
            shape.GetAttribute("physics:collisionEnabled").Set(deployed)

    def set_extension(self, length):
        """Slide the working end of the mounted vacuum along its tool axis."""
        if length == self._extension:
            return
        if self.held != "vacuum":
            raise RuntimeError("当前安装的工具不支持伸缩")
        tool = TOOLS[self.held]
        if length != 0.:
            if not np.isclose(length, _VACUUM_REACH, rtol=0., atol=1e-6):
                raise ValueError(f"{tool.label}只支持缩回和 {_VACUUM_REACH * 1000:.0f} 毫米伸出位置")
            length = _VACUUM_REACH
        root = self.stage.GetPrimAtPath(_BODIES + "/" + tool.node)
        moving_names = ("Nozzle", "Lip", "Inlet", "FloorNozzle")
        with Usd.EditContext(self.stage, self.layer):
            # Swap between two baked shapes so a live PhysX collider is never moved.
            fixed = root.GetChild("WorkingFace")
            extended = root.GetChild("WorkingFaceExtended")
            if not fixed or not extended:
                raise RuntimeError(f"{tool.label}缺少伸缩位置的碰撞形状")
            with Sdf.ChangeBlock():
                for part, enabled in ((fixed, length == 0.), (extended, length > 0.)):
                    part.GetAttribute("physics:collisionEnabled").Set(enabled)
                self._set_body_collisions(root, extended=length > 0.)
            for name in moving_names:
                part = root.GetChild(name)
                attr = part.GetAttribute("xformOp:translate")
                original = self._retracted.setdefault(part.GetPath(), attr.Get())
                attr.Set(original + Gf.Vec3d(0., 0., length))
            path = root.GetPath().AppendChild("TelescopingShaft")
            shaft = UsdGeom.Cylinder.Get(self.stage, path)
            if not shaft:
                shaft = UsdGeom.Cylinder.Define(self.stage, path)
                shaft.CreateRadiusAttr(.0095)
                shaft.CreateAxisAttr(UsdGeom.Tokens.z)
                shaft.CreateDisplayColorAttr([Gf.Vec3f(.58, .64, .66)])
            xform = UsdGeom.XformCommonAPI(shaft)
            xform.SetTranslate(Gf.Vec3d(0., 0., .079 + length / 2.))
            shaft.CreateHeightAttr().Set(max(.002, length))
            self._visibility(path, length > 0.)
        self._extension = length
        self.update_hose()
        self.touching.clear()

    def _hand(self):
        pose = self.arm.robot.get_link_transforms()[0, self.arm.hand]
        return pose[:3].copy(), Rotation.from_quat(pose[3:])

    def pose(self):
        origin, rotation = self._tool_pose(self.held)
        return origin + rotation.apply(self.tip_in_tool_frame), rotation

    @contextmanager
    def suction(self, *, enabled):
        assembly = self.stage.GetPrimAtPath("/World/Robot/Base/chassis/VacuumAssembly")
        if not enabled or not assembly:
            yield
            return
        running = assembly.GetAttribute("vacuum:running")
        lens = assembly.GetChild("FanMotor").GetChild("StatusLens")
        color = UsdGeom.Gprim(lens).GetDisplayColorAttr()
        off = color.Get()
        with Usd.EditContext(self.stage, self.layer), Sdf.ChangeBlock():
            running.Set(True)
            color.Set([Gf.Vec3f(.10, .82, .45)])
        try:
            yield
        finally:
            with Usd.EditContext(self.stage, self.layer), Sdf.ChangeBlock():
                running.Set(False)
                color.Set(off)

    @contextmanager
    def spray(self, *, enabled):
        if not enabled:
            yield
            return
        if self.held != "spray":
            raise RuntimeError("喷水前请先安装喷头")
        self._sprayer.set_running(True, basin=self._compact)
        try:
            yield
        finally:
            self._sprayer.set_running(False)

    def monitor(self, surfaces):
        self.surfaces = set(surfaces)
        self.touching.clear()
        self.contact_reports = 0
        if self.subscription is None:
            self.subscription = get_physx_simulation_interface().subscribe_contact_report_events(self._contact)

    def stop_monitor(self):
        self.subscription = None
        self.surfaces.clear()
        self.touching.clear()

    def _contact(self, headers, points):
        if self.held != "brush":
            return
        face = self.face_path
        for header in headers:
            a = PhysicsSchemaTools.intToSdfPath(header.collider0)
            b = PhysicsSchemaTools.intToSdfPath(header.collider1)
            if a == face:
                surface = b
            elif b == face:
                surface = a
            else:
                continue
            if surface not in self.surfaces:
                continue
            if header.type == ContactEventType.CONTACT_LOST:
                self.touching.discard(surface)
                continue
            start = header.contact_data_offset
            loaded = any(p.separation < .0015 and np.linalg.norm(p.impulse) > 1e-7
                         for p in points[start:start + header.num_contact_data])
            if loaded:
                self.touching.add(surface)
                self.contact_reports += 1
            else:
                self.touching.discard(surface)

    def _visibility(self, path, visible):
        UsdGeom.Imageable(self.stage.GetPrimAtPath(path)).GetVisibilityAttr().Set(
            UsdGeom.Tokens.inherited if visible else UsdGeom.Tokens.invisible
        )

    def _set_pins(self, engagement):
        # Moving an attached collision shape rebuilds the PhysX articulation.
        # Use fixed shapes at the measured points of travel instead.
        step = round(4 * engagement)
        with Usd.EditContext(self.stage, self.layer), Sdf.ChangeBlock():
            color = Gf.Vec3f(.36, .57, .22) if engagement >= 1. else Gf.Vec3f(.94, .55, .14)
            self._lamp.Set([color])
            for translate, retracted, engaged in self._pins:
                translate.Set(retracted + (engaged - retracted)*engagement)
            if step != self._pin_step:
                for shapes in self._pin_collision:
                    shapes[self._pin_step].Set(False)
                    shapes[step].Set(True)
                self._pin_step = step

    def allows_cam_contact(self, tool_part, cam_pad):
        """Recognize contact at the matched pad during a vertical transfer."""
        key = self._slot_tool
        if key is None or key != self.held or cam_pad not in self._cam_pads[key]:
            return False
        tool = TOOLS[key]
        if not tool_part.HasPrefix(Sdf.Path(_BODIES).AppendChild(tool.node)):
            return False
        origin, aligned = self._dock(tool)
        position, orientation = self._tool_pose(key)
        offset = aligned.inv().apply(position - origin)
        tilt = (aligned * orientation.inv()).magnitude()
        return (-.006 <= -offset[2] <= _RACK_CLEARANCE + .006
                and np.linalg.norm(offset[:2]) <= .012
                and tilt <= np.radians(6.))

    def _tool_pose(self, key):
        pose = self.bodies.get_transforms()[self.body_indices[TOOLS[key].node]]
        return pose[:3].copy(), Rotation.from_quat(pose[3:])

    def _set_lock(self, key, mode):
        node = TOOLS[key].node
        joints = {label: UsdPhysics.Joint.Get(self.stage, _JOINTS + "/" + node + label)
                  for label in ("Rack", "Wrist", "ReleaseHinge")}
        if not all(joints.values()):
            raise RuntimeError("快换卡扣缺少物理关节")
        active = ("Rack", "ReleaseHinge") if mode == "ReleaseHinge" else (mode,)
        with Usd.EditContext(self.stage, self.layer), Sdf.ChangeBlock():
            for label, joint in joints.items():
                joint.GetJointEnabledAttr().Set(label in active)
            root = self.stage.GetPrimAtPath(_BODIES + "/" + node)
            self._set_body_collisions(root)
            root.GetChild("WorkingFace").GetAttribute("physics:collisionEnabled").Set(True)

    def _verify_seated(self, key):
        target, basis = self._dock(TOOLS[key])
        position, orientation = self._tool_pose(key)
        if (np.linalg.norm(position-target) > .0035
                or (basis * orientation.inv()).magnitude() > np.radians(3)):
            raise RuntimeError(f"{TOOLS[key].label}没有进入卡槽，卡扣保持现状")

    def _consume_brush(self):
        with Usd.EditContext(self.stage, self.layer), Sdf.ChangeBlock():
            used = int(self._consumed.Get() or 0) + 1
            self._consumed.Set(used)
            head_path = _RACK + f"/UsedBrushBin/Head{used}"
            self._visibility(head_path, True)
            self.stage.GetPrimAtPath(head_path).GetAttribute("physics:collisionEnabled").Set(True)
            if used % 4 == 0:
                reserve = _RACK + f"/BrushMagazine/StoredHead{7 - used // 4}"
                self._visibility(reserve, False)
                self.stage.GetPrimAtPath(reserve).GetAttribute("physics:collisionEnabled").Set(False)

    def _dock(self, tool):
        # The rack and tool markers move with the simulated chassis. Use the live
        # poses even when Physics > Update to USD is off.
        chassis = self.arm.robot.get_root_transforms()[0]
        basis = Rotation.from_quat(chassis[3:])
        marker = self._assets.GetChild(tool.node)
        local_pose, _ = UsdGeom.XformCache().ComputeRelativeTransform(marker, self._assets.GetParent())
        local_rotation = local_pose.ExtractRotationQuat()
        slot_basis = Rotation.from_quat([*local_rotation.GetImaginary(), local_rotation.GetReal()])
        return chassis[:3] + basis.apply(local_pose.ExtractTranslation()), basis * slot_basis

    def _slot_pose(self, key, height):
        origin, aligned = self._dock(TOOLS[key])
        return origin + aligned.apply([0., 0., -height]), aligned

    def _pose_error(self, target, desired):
        origin, orientation = self._hand()
        return target - (origin + orientation.apply(self.mount)), (desired * orientation.inv()).magnitude()

    async def _approach(self, height, tilted, seated, *, follow_hinge=False):
        desired_turn = _TILT if tilted else Rotation.identity()
        stable = 0.
        async for _, dt in self.arm.steps(8.):
            origin, aligned = self._dock(self._active)
            desired = aligned * desired_turn
            along_arc = desired_turn
            if follow_hinge:
                _, hand = self._hand()
                tilt = (aligned.inv() * hand).as_rotvec()[1]
                # Follow the actual release hinge without pulling on its far lip.
                along_arc = Rotation.from_rotvec([0., np.clip(tilt, -np.radians(21), 0.), 0.])
            local = _CAM_PIVOT - along_arc.apply(_CAM_PIVOT)
            target = origin + aligned.apply(local - [0., 0., height])
            error, angle = self._pose_error(target, desired)
            self.arm.correct_point(target, desired, self.mount, _JAW, dt)
            if np.linalg.norm(error) < (.0018 if seated else .009) and angle < np.radians(1.8 if seated else 2.8):
                stable += dt
                if stable >= .055:
                    return
            else:
                stable = 0.
        raise RuntimeError(f"{self._active.label}对接未完成，卡扣保持现状"
                           f"（偏差 {np.linalg.norm(error)*1000:.1f} 毫米 / {np.degrees(angle):.1f}°）")

    def _hold_current_joints(self):
        # A constrained wrist can accumulate position target error during tilt.
        # Drop that preload before releasing the hinge.
        actual = self.arm.robot.get_dof_positions()[0, self.arm.arm].copy()
        self.arm.command(actual, _JAW)

    async def _withdraw_wrist(self):
        turn = _TILT
        origin, aligned = self._dock(self._active)
        orientation = aligned * turn
        desired = origin + aligned.apply(_CAM_PIVOT - turn.apply(_CAM_PIVOT) - [0., 0., .102])
        start, _, _ = self.arm.point_geometry(self.mount)
        async for elapsed, dt in self.arm.steps(1.25):
            progress = min(elapsed / 1.1, 1.)
            fraction = progress*progress*(3. - 2.*progress)
            self.arm.correct_point(start + fraction*(desired-start), orientation, self.mount, _JAW, dt)
        await self._approach(.102, True, False)

    async def _move_seated_pins(self, key, *, engage):
        # A newly enabled constraint can move the wrist over its first solver frames.
        # Keep the pins at their current position until both bodies are aligned.
        stroke = stable = 0.
        async for _, dt in self.arm.steps(3.):
            position, aligned = self._dock(TOOLS[key])
            error, angle = self._pose_error(position, aligned)
            tool_position, tool_rotation = self._tool_pose(key)
            tool_error = np.linalg.norm(tool_position - position)
            tool_angle = (aligned * tool_rotation.inv()).magnitude()
            self.arm.correct_point(position, aligned, self.mount, _JAW, dt)
            if (np.linalg.norm(error) > .0025 or angle > np.radians(2.3)
                    or tool_error > .0035 or tool_angle > np.radians(3)):
                stable = 0.
                continue
            stable += dt
            if stable < .08:
                continue
            stroke = min(.19, stroke + dt)
            progress = stroke / .19
            self._set_pins(progress if engage else 1. - progress)
            if stroke >= .19:
                return
        raise RuntimeError(
            f"{TOOLS[key].label}对接姿态未稳定，锁销已停止"
            f"（腕部 {np.linalg.norm(error)*1000:.1f} 毫米 / {np.degrees(angle):.1f}°，"
            f"工具 {tool_error*1000:.1f} 毫米 / {np.degrees(tool_angle):.1f}°）。请复位后重试。"
        )

    async def _move_vertical_slot(self, key, *, returning=False):
        if returning:
            await self._approach(_RACK_CLEARANCE, False, True)
        self._slot_tool = key
        try:
            async for elapsed, dt in self.arm.steps(4.4):
                progress = min(elapsed / 3.8, 1.)
                fraction = progress * progress * (3. - 2. * progress)
                if returning:
                    fraction = 1. - fraction
                position, orientation = self._slot_pose(key, _RACK_CLEARANCE * fraction)
                self.arm.correct_point(position, orientation, self.mount, _JAW, dt)
            await self._approach(0. if returning else _RACK_CLEARANCE, False, True)
        finally:
            self._slot_tool = None

    async def _swing_loaded(self, rear_carry, *, returning=False):
        high = (self._rear_angle, *self._loaded_clearance[1:])
        extended = (self._rear_angle, 28., -79., -37., 80., high[5])
        bridge = [(self._rear_angle, 28., -79., *rear_carry[3:]),
                  (self._rear_angle, rear_carry[1], -79., *rear_carry[3:])]
        points = (self._loaded_clearance, high, extended, *bridge, rear_carry)
        traverse = points[-2::-1] if returning else points[1:]
        for point in traverse:
            await self.arm.move_joints(point, _JAW, 1.6)

    async def _swing_empty(self, prepose, rear_carry, *, returning=False):
        rear = self._rear_angle
        extended = (rear, 28., -79., -37., 80., rear_carry[5])
        oriented = (*extended[:5], prepose[5])
        points = (rear_carry, extended, oriented, prepose)
        traverse = points[-2::-1] if returning else points[1:]
        for point in traverse:
            await self.arm.move_joints(point, _JAW, 1.6)

    async def _exchange(self, key, picking, on_phase, *, stay_at_rack=False):
        tool = TOOLS[key]
        self._active = tool
        old_orientation = self.arm.vertical
        carry = _BRUSH_CARRY if key == "brush" else _CARRY
        rear_carry = (self._rear_angle, *carry[1:])
        # Angle the suction port away from Link2 before the loaded base swivel.
        vacuum_swivel = key == "vacuum" and not self._compact
        held_carry = (*carry[:4], 85., -20.) if vacuum_swivel else carry
        held_rear = (self._rear_angle, *held_carry[1:])
        prepose = (tool.prepose[0] + self._rear_angle - 180, *tool.prepose[1:])
        try:
            on_phase(f"正在对准{tool.label}的车载卡槽")
            at_rack = self._at_rack_clearance
            self._at_rack_clearance = False
            if not self._compact and not at_rack:
                await self.arm.move_joints(carry if picking else held_carry, _JAW, 1.3)
                await self.arm.move_joints(rear_carry if picking else held_rear, _JAW, 2.9)
            if picking:
                if self._compact:
                    # One planned move, including when changing tools at the rack.
                    await self.arm.move_joints(prepose, _JAW, 1.2)
                else:
                    await self._swing_empty(prepose, rear_carry)
                self._set_pins(0.)
                if key in ("brush", "vacuum"):
                    # Align above the neighboring rack hardware before descending.
                    await self._approach(.102, True, False)
                await self._approach(.060, True, False)
                # Straighten above the locator rim, then insert along the tool axis.
                await self._approach(.028, False, True)
                await self._approach(0., False, True)
                self._verify_seated(key)
                await self._move_seated_pins(key, engage=True)
                self._hold_current_joints()
                self._set_lock(key, "Wrist")
                self.held = key
                self.arm.moveit_attached = _BODIES + "/" + tool.node
                on_phase(f"正在竖直提起{tool.label}")
                await self._move_vertical_slot(key)
                self._loaded_clearance = np.degrees(self.arm.targets[0, self.arm.arm]).copy()
                if not self._compact:
                    await self._swing_loaded(held_rear)
            else:
                if self._compact:
                    await self.arm.move_joints(self._loaded_clearance, _JAW, 1.6)
                else:
                    await self._swing_loaded(held_rear, returning=True)
                on_phase(f"正在竖直放回{tool.label}")
                await self._move_vertical_slot(key, returning=True)
                self._verify_seated(key)
                self._hold_current_joints()
                # Support the parked tool on the chassis before the wrist unclips.
                self._set_lock(key, "ReleaseHinge")
                await self._move_seated_pins(key, engage=False)
                await self._approach(0., True, True, follow_hinge=True)
                self._verify_seated(key)
                self._hold_current_joints()
                self._set_lock(key, "Rack")
                self.held = None
                self.arm.moveit_attached = None
                self._set_pins(0.)
                if key == "brush":
                    self._consume_brush()
                on_phase("旧刷头已回收，已补入新刷头" if key == "brush" else f"{tool.label}已归位")
                await self._withdraw_wrist()
            if self._compact:
                # Leave the wrist above the slot. The next goal is the working
                # pose, the next tool, or transport, with no intermediate fold.
                return
            if not picking:
                await self.arm.move_joints(prepose, _JAW, 1.2)
                await self._swing_empty(prepose, rear_carry, returning=True)
            if stay_at_rack:
                # Continue from this checked clearance pose for the following slot.
                self._at_rack_clearance = True
            else:
                await self.arm.move_joints(held_carry if picking else carry, _JAW, 2.9)
        finally:
            self.arm.vertical = old_orientation

    async def pick(self, key, on_phase):
        if self.held is not None:
            raise RuntimeError("腕部仍有工具，请先回收当前工具")
        if key == "brush" and (self._consumed.Get() or 0) >= _BRUSH_CAPACITY:
            raise RuntimeError("一次性刷头已用完，请复位并补充耗材")
        await self._exchange(key, True, on_phase)

    async def store(self, on_phase, *, stay_at_rack=False):
        self.stop_monitor()
        if self.held is not None:
            self.set_extension(0.)
            await self._exchange(self.held, False, on_phase, stay_at_rack=stay_at_rack)


@contextmanager
def parking_brake(arm):
    """Hold the wheels at their measured angles. The chassis remains free to tip."""
    robot = arm.robot
    wheels = [i for i, name in enumerate(robot.shared_metatype.dof_names)
              if name.startswith("drive_")]
    if len(wheels) != 4:
        raise RuntimeError("未找到四个行驶轮，无法驻车")
    normal = robot.get_dof_stiffnesses().copy()
    parked = normal.copy()
    parked[0, wheels] = 160.  # N m/rad, limited by each wheel's drive torque
    previous = arm.targets[0, wheels].copy()
    arm.targets[0, wheels] = robot.get_dof_positions()[0, wheels]
    try:
        arm.apply_targets()
        robot.set_dof_stiffnesses(parked, arm.index)
        yield
    finally:
        arm.targets[0, wheels] = previous
        if arm.context.get_stage_id() == arm.stage_id and not arm.timeline.is_stopped():
            robot.set_dof_stiffnesses(normal, arm.index)
            arm.apply_targets()
