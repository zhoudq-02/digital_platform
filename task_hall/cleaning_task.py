"""Dock and wipe marked fixture surfaces with a tracked gripper-mounted pad."""
from pathlib import Path
import runpy

import numpy as np
import omni.physics.tensors as tensors
import omni.timeline
import omni.usd
from omni.physx import get_physx_simulation_interface
from omni.physx.bindings._physx import ContactEventType
from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation


MOTION = runpy.run_path(str(Path(__file__).with_name("arm_motion.py")))
ArmMotion = MOTION["ArmMotion"]
JAW = MOTION["CLOSED"]
ROOT = "/World/Stations/Cleaning"
HAND = "/World/Robot/Arm/gripper_base_link"
LAYER_NAME = "bathroom-wipe-session.usda"
COUNTER_CLEARANCE = [14.67, 19.79, -57.23, -52.58, 91.69, -81.14]
PAD_REACH = 0.060  # distance from the fingertip midpoint to the working face, in metres
PAD_FACE_SIZE = (.079, .058)


def reset_visuals(stage):
    """Restore the original soil and discard transient hall visuals."""
    if not stage:
        return
    session = stage.GetSessionLayer()
    session.subLayerPaths = [path for path in session.subLayerPaths
                             if not (path.startswith("anon:") and path.rsplit(":", 1)[-1] == LAYER_NAME)]


def cleaning_layer(stage):
    for path in stage.GetSessionLayer().subLayerPaths:
        if path.startswith("anon:") and path.rsplit(":", 1)[-1] == LAYER_NAME:
            return Sdf.Layer.Find(path)
    layer = Sdf.Layer.CreateAnonymous(LAYER_NAME)
    stage.GetSessionLayer().subLayerPaths.insert(0, layer.identifier)
    return layer


def world_points(stage, prim, points):
    transform = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim)).T
    return np.asarray(points, dtype=float) @ transform[:3, :3].T + transform[:3, 3]


def wipe_obstacles(stage, path):
    """Read current prop bounds and expand them by the mounted pad's dimensions."""
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    radius = .5 * np.linalg.norm(PAD_FACE_SIZE) + .012
    obstacles = []
    for target in path.GetRelationship("cleaning:avoid").GetTargets():
        prop = stage.GetPrimAtPath(target)
        if not prop:
            continue
        bounds = box.ComputeWorldBound(prop).ComputeAlignedRange()
        if not bounds.IsEmpty():
            obstacles.append((np.asarray(bounds.GetMin()) - [radius, radius, PAD_REACH + .035],
                              np.asarray(bounds.GetMax()) + [radius, radius, .012]))
    return obstacles


def blocked_by_prop(positions, obstacles):
    return any(np.any(np.all((positions >= low) & (positions <= high), axis=-1))
               for low, high in obstacles)


class MountedPad:
    """Read the permanent restroom tool, or mount the original hall display pad."""
    def __init__(self, stage, layer, arm, surfaces=()):
        self.stage = stage
        self.layer = layer
        self.arm = arm
        self.surfaces = set(surfaces)
        self.touching = set()
        self.contact_reports = 0
        self.subscription = None
        if self.surfaces:
            # The collision shape and contact reporting are present before the articulation starts.
            self.face_path = Sdf.Path(HAND + "/RestroomWiper/WipingFace")
            face = stage.GetPrimAtPath(self.face_path)
            hand = stage.GetPrimAtPath(HAND)
            if not face or not face.HasAPI(UsdPhysics.CollisionAPI) or not hand.HasAPI(PhysxSchema.PhysxContactReportAPI):
                raise RuntimeError("卫生间场景缺少固定擦头或接触传感器")
            relative, _ = UsdGeom.XformCache().ComputeRelativeTransform(face, hand)
            half_size = UsdGeom.Cube(face).GetSizeAttr().Get() / 2
            self.face = np.array(relative.Transform(Gf.Vec3d(0., 0., half_size)))
            self.subscription = get_physx_simulation_interface().subscribe_contact_report_events(self._contact)
            return

        tcp, hand_rotation, _ = arm.geometry()
        hand_origin = arm.robot.get_link_transforms()[0, arm.hand, :3]
        mount = hand_rotation.inv().apply(tcp - hand_origin)
        self.face = mount + [0, 0, PAD_REACH]
        with Usd.EditContext(stage, layer):
            root = UsdGeom.Xform.Define(stage, HAND + "/CleaningWiper")
            UsdGeom.XformCommonAPI(root).SetTranslate(Gf.Vec3d(*mount))
            for name, z, size, color in (
                ("Grip", .007, (.037, .041, .065), (.09,.20,.21)),
                ("PadCarrier", .042, (.075, .054, .014), (.13,.30,.33)),
                ("Foam", .0525, (*PAD_FACE_SIZE, .011), (.78,.87,.77)),
                ("WipingFace", .059, (*PAD_FACE_SIZE, .002), (.19,.68,.64)),
            ):
                part = UsdGeom.Cube.Define(stage, root.GetPath().AppendChild(name))
                part.CreateSizeAttr(1.)
                xf = UsdGeom.XformCommonAPI(part)
                xf.SetTranslate((0,0,z))
                xf.SetScale(Gf.Vec3f(*size))
                part.CreateDisplayColorAttr([Gf.Vec3f(*color)])

    def _contact(self, headers, points):
        for header in headers:
            a = PhysicsSchemaTools.intToSdfPath(header.collider0)
            b = PhysicsSchemaTools.intToSdfPath(header.collider1)
            surface = b if a == self.face_path else a if b == self.face_path else None
            if surface not in self.surfaces:
                continue
            if header.type == ContactEventType.CONTACT_LOST:
                self.touching.discard(surface)
                continue
            start = header.contact_data_offset
            # Ignore speculative contacts outside the face and contacts without a normal load.
            loaded = any(p.separation < .0015 and np.linalg.norm(p.impulse) > 1e-7
                         for p in points[start:start + header.num_contact_data])
            if loaded:
                self.touching.add(surface)
                self.contact_reports += 1
            else:
                self.touching.discard(surface)

    def pose(self):
        pose = self.arm.robot.get_link_transforms()[0, self.arm.hand]
        hand = Rotation.from_quat(pose[3:])
        return pose[:3] + hand.apply(self.face), hand

    def detach(self):
        self.subscription = None
        if not self.surfaces:
            with Usd.EditContext(self.stage, self.layer):
                self.stage.RemovePrim(HAND + "/CleaningWiper")


async def wipe_fixture(stage, layer, key, title, arm, pad, on_phase, obstacles=()):
    selected = key.startswith("/")
    fixture = stage.GetPrimAtPath(key if selected else ROOT + "/" + key)
    path_prim = fixture.GetChild("WipePath")
    waypoints = world_points(stage, path_prim, path_prim.GetAttribute("cleaning:waypoints").Get())
    soil = list(fixture.GetChild("Soil").GetChildren())
    marks = np.array([world_points(stage, patch, [(0,0,0)])[0] for patch in soil])
    dock = world_points(stage, fixture.GetChild("Dock"), [(0,0,0)])[0]
    if np.linalg.norm(arm.robot.get_root_transforms()[0, :2] - dock[:2]) > 0.065:
        raise RuntimeError(f"底盘没有停靠在{title}前")
    normal = np.array([0., 0., 1.])
    label = title if selected else ("马桶坐圈" if key == "Toilet" else "洗手台面")
    if selected:
        dock_frame = UsdGeom.XformCache().GetLocalToWorldTransform(fixture.GetChild("Dock"))
        forward = dock_frame.TransformDir((1,0,0))
        dock_yaw = np.arctan2(forward[1], forward[0])
        arm.vertical = Rotation.from_euler("z", dock_yaw) * Rotation.from_matrix(np.diag([1., -1., -1.]))
    preload = .002 if selected else 0.
    if obstacles:
        # Validate the swept segments in addition to their endpoints. The 5 mm
        # sample pitch stays inside the extra clearance allowed for pad tracking.
        for start, end in zip(waypoints[:-1], waypoints[1:]):
            steps = int(np.ceil(np.linalg.norm(end - start) / .005))
            if blocked_by_prop(np.linspace(start, end, steps + 1), obstacles):
                raise RuntimeError(f"{label}擦拭路径被台面物品遮挡，请移开物品或调整路径")
    parked_pose = arm.robot.get_root_transforms()[0].copy()
    parked_yaw = Rotation.from_quat(parked_pose[3:]).as_euler("xyz")[2]
    max_slip = 0.
    max_turn = 0.

    on_phase(f"正在定位{label}")
    high_counter = selected and waypoints[0, 2] > .73
    if high_counter:
        # Raise the pad on the aisle side of the vessel before reaching across the counter edge.
        await arm.move_joints(MOTION["OUTSIDE_RISE"], JAW, 1.8)
        await arm.move_joints(MOTION["OUTSIDE_VERTICAL"], JAW, 2.8)
        await arm.move_joints(COUNTER_CLEARANCE, JAW, 1.5)
    else:
        await arm.unfold("blue", locked_jaw=JAW)
    hover = waypoints[0] + normal*(PAD_REACH + .095)
    await arm.move_tcp(hover, JAW, 2.3 if selected else 1.5, 1.0 if selected else .55)
    if np.linalg.norm(arm.geometry()[0] - hover) > .012:
        raise RuntimeError(f"擦头未到达{label}上方，还差 {np.linalg.norm(arm.geometry()[0] - hover)*100:.1f} 厘米，请复位")
    remaining = set(range(len(soil)))
    travel = 0.
    previous = None
    report_quarter = -1

    def check_hold():
        nonlocal max_slip, max_turn
        pose = arm.robot.get_root_transforms()[0]
        max_slip = max(max_slip, float(np.linalg.norm(pose[:2] - parked_pose[:2])))
        yaw = Rotation.from_quat(pose[3:]).as_euler("xyz")[2]
        max_turn = max(max_turn, abs(float(np.arctan2(np.sin(yaw-parked_yaw), np.cos(yaw-parked_yaw)))))
        if max_slip > .04 or max_turn > np.radians(4):
            raise RuntimeError(f"{label}擦拭时底盘偏移，请复位")

    def observe(target):
        nonlocal travel, previous, report_quarter
        check_hold()
        tip, hand = pad.pose()
        z_error = abs(tip[2] - target[2])
        # Mark only when the working face is aligned with the surface and within 8 mm vertically.
        if z_error > .008 or hand.apply([0,0,1])[2] > -.96 or (selected and not pad.touching):
            previous = None
            return
        if previous is not None:
            travel += float(np.linalg.norm(tip[:2] - previous[:2]))
        previous = tip.copy()
        if not remaining:
            return
        indices = list(remaining)
        local = hand.inv().apply(marks[indices] - tip)
        half_width, half_depth = .5 * np.asarray(PAD_FACE_SIZE)
        touched = [i for i,p in zip(indices,local)
                   if abs(p[0]) <= half_width and abs(p[1]) <= half_depth and abs(p[2]) <= .009]
        if touched:
            with Usd.EditContext(stage, layer):
                for i in touched:
                    UsdGeom.Imageable(soil[i]).MakeInvisible()
                    remaining.remove(i)
        quarter = (len(soil)-len(remaining))*4//len(soil)
        if quarter != report_quarter:
            report_quarter = quarter
            on_phase(f"正在擦拭{label}（{len(soil)-len(remaining)}/{len(soil)}）")

    await arm.move_tcp(waypoints[0] + normal*(PAD_REACH - preload), JAW, 1., .65, phase="lower")
    lengths = np.linalg.norm(np.diff(waypoints, axis=0),axis=1)
    cumulative = np.r_[0., np.cumsum(lengths)]
    distance = 0.
    end_hold = 0.
    target = waypoints[0]
    recovery_time = 0.
    compression = preload
    async for _, dt in arm.steps(float("inf")):
        speed = MOTION["speed"]("wipe")
        advance = dt
        if selected:
            face, orientation = pad.pose()
            tracking = np.linalg.norm(face[:2] - target[:2]) < .015
            aligned = abs(face[2] - target[2]) < .008 and orientation.apply([0, 0, 1])[2] < -.96
            if tracking and aligned and pad.touching:
                recovery_time = 0.
                compression = max(preload, compression - .0004 * dt)
            else:
                # Hold the current path position until tracking and measured contact recover.
                advance = 0.
                recovery_time += dt
                if tracking and not pad.touching:
                    compression = min(.004, compression + .001 * dt)
                if recovery_time > 3.:
                    raise RuntimeError(f"{label}未能保持擦头接触，请复位")
        remaining_time = (cumulative[-1] - distance) / speed
        end_hold += max(0., advance - remaining_time)
        distance = min(distance + advance*speed, cumulative[-1])
        i = min(int(np.searchsorted(cumulative,distance,side="right") - 1),len(lengths)-1)
        t = (distance-cumulative[i])/lengths[i]
        target = (1-t)*waypoints[i] + t*waypoints[i+1]
        arm.correct(target + normal*(PAD_REACH - compression), JAW, dt)
        observe(target)
        if end_hold >= .90:
            break
    if remaining or travel < .80*cumulative[-1]:
        raise RuntimeError(f"{label}覆盖不足，已擦拭 {len(soil)-len(remaining)}/{len(soil)} 处，"
                           f"接触行程 {travel:.2f} 米（路径 {cumulative[-1]:.2f} 米）")
    on_phase(f"{label}已擦净，正在收回机械臂")
    await arm.move_tcp(waypoints[-1] + normal*(PAD_REACH + .10), JAW, 1., .40, phase="lift")
    if high_counter:
        await arm.move_joints(COUNTER_CLEARANCE, JAW, 1.8)
    await arm.retract(locked_jaw=JAW)
    check_hold()
    result = {"cleaned": len(soil), "surface_travel_m": round(travel, 3), "dock_xy_m": dock[:2].tolist(),
              "max_base_drift_m": round(max_slip, 4), "max_base_turn_deg": round(float(np.degrees(max_turn)), 2)}
    if selected:
        result["contact_reports"] = pad.contact_reports
    return result


def selected_target(stage, path):
    entry = stage.GetPrimAtPath(path)
    if not entry or not entry.GetPath().HasPrefix(Sdf.Path("/World/CleaningTargets")):
        raise ValueError(f"未找到清洁目标 {path}")
    targets = entry.GetRelationship("cleaning:target").GetTargets()
    if len(targets) != 1:
        raise RuntimeError(f"清洁目标缺少工位 {path}")
    target = stage.GetPrimAtPath(targets[0])
    surfaces = target.GetRelationship("cleaning:surface").GetTargets() if target else []
    if not surfaces or not all(stage.GetPrimAtPath(s).HasAPI(UsdPhysics.CollisionAPI) for s in surfaces):
        raise RuntimeError(f"清洁目标缺少碰撞表面 {path}")
    return target, surfaces


async def run_cleaning(drive_to, on_phase, on_item_done, target_path=None, point_controls=None):
    """Execute a selected restroom target or the original two-fixture hall task."""
    stage = omni.usd.get_context().get_stage()
    if not stage or not omni.timeline.get_timeline_interface().is_playing():
        raise RuntimeError("请先运行清洁场景")
    layer = cleaning_layer(stage)
    physics = tensors.create_simulation_view("numpy", stage_id=omni.usd.get_context().get_stage_id())
    arm = ArmMotion(stage, physics)
    if target_path is not None:
        entry = stage.GetPrimAtPath(target_path)
        targets = entry.GetRelationship("cleaning:target").GetTargets() if entry else []
        if len(targets) != 1:
            raise ValueError(f"未找到清洁工位 {target_path}")
        target = stage.GetPrimAtPath(targets[0])
        title = entry.GetDisplayName() or entry.GetName()
        restroom = runpy.run_path(str(Path(__file__).with_name("restroom_cleaning.py")))
        await arm.move_joints(restroom["TRANSPORT"], MOTION["HOME_JAW"], 1.4)
        on_phase(f"正在前往{title}工位")
        await drive_to(target_path)
        result = await restroom["clean"](stage, layer, arm, target, entry, title, on_phase, MOTION, point_controls)
        on_item_done(target_path, result)
        return {target_path: result}
    if stage.GetPrimAtPath("/World/CleaningTargets"):
        raise ValueError("请先选择卫生间的清洁目标")
    reset_visuals(stage)
    layer = cleaning_layer(stage)
    jobs = [("Cleaning/" + key, key, title, key.lower())
            for key, title in (("Toilet", "马桶"), ("Vanity", "洗手台"))]
    on_phase("正在准备清洁擦头")
    await arm.move_joints(MOTION["HOME"], JAW, .7)
    pad = MountedPad(stage, layer, arm)
    results = {}

    def guard_pad():
        if blocked_by_prop(pad.pose()[0], obstacles):
            raise RuntimeError(f"{title}擦头接近台面物品，已停止擦拭")

    try:
        for dock, key, title, item in jobs:
            on_phase(f"正在前往{title}工位")
            await drive_to(dock)
            path = stage.GetPrimAtPath(ROOT + "/" + key + "/WipePath")
            obstacles = wipe_obstacles(stage, path)
            arm.motion_safety_check = guard_pad if obstacles else None
            result = await wipe_fixture(stage, layer, key, title, arm, pad, on_phase, obstacles)
            arm.motion_safety_check = None
            results[item] = result
            on_item_done(item, result)
    finally:
        arm.motion_safety_check = None
        pad.detach()
    await arm.move_joints(MOTION["HOME"], MOTION["HOME_JAW"], .7)
    return results
