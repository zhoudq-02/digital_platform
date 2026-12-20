"""Clean the public restroom with a chassis-mounted rack and interchangeable tools."""
from contextlib import nullcontext
from pathlib import Path
import runpy

import numpy as np
from cleaning_surface import WorkSurface
from cleaning_points import PointRoute, sample
from pxr import Sdf, Usd, UsdGeom
from scipy.spatial.transform import Rotation


def load(module):
    return runpy.run_path(str(Path(__file__).with_name(module + ".py")))


ToolMotion = load("restroom_motion")["ToolMotion"]
CollisionGuard = load("restroom_collision")["CollisionGuard"]
RestroomLift = load("restroom_lift")["RestroomLift"]
TOOL_LABELS = {
    "vacuum": "外壁吸尘",
    "brush": "内壁刷洗",
    "spray": "内壁冲洗",
}
# Match the collision-free joint state authored in ranger_robot.usda.
TRANSPORT = [0, 50, -125, -19, 85, 0]
SQUAT_ENTRY = {
    "vacuum": [67, -36, -155, -77, -91, 151],
    "brush": [38.5, -11.7, -132.2, -125.4, -91.6, 122.7],
}


def frame_of(prim):
    frame = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    return np.asarray(frame).T.copy()


class CleaningPass:
    def __init__(self, stage, layer, target, tool, marks, edited=False):
        self.stage = stage
        self.layer = layer
        self.tool = tool
        self.overlay = None
        self.marks = marks
        self.edited = edited
        self.cleaned = 0
        self.pending = np.ones(len(marks), dtype=bool)
        parent = target.GetChild("SurfaceDirt")
        self.dirt = list(parent.GetChild(tool).GetChildren()) if parent and parent.GetChild(tool) else []
        cache = UsdGeom.XformCache()
        self.centers = np.array([cache.GetLocalToWorldTransform(p).ExtractTranslation() for p in self.dirt])
        self.remaining = np.ones(len(self.dirt), dtype=bool)

    def observe(self, point, orientation, footprint, normal):
        if self.overlay:
            self.overlay.observe(point, orientation, normal)
        if self.remaining.any():
            ids = np.flatnonzero(self.remaining)
            local = orientation.inv().apply(self.centers[ids] - point)
            hit = (np.abs(local) <= [footprint[0]/2+.009, footprint[1]/2+.009,.030]).all(axis=1)
            if hit.any():
                with Usd.EditContext(self.stage, self.layer), Sdf.ChangeBlock():
                    for i in ids[hit]:
                        self.dirt[i].GetAttribute("visibility").Set(UsdGeom.Tokens.invisible)
                        self.remaining[i] = False
        if not self.pending.any():
            return
        live = np.flatnonzero(self.pending)
        local = orientation.inv().apply(self.marks[live, :3] - point)
        # Check the measured workspace footprint in the tool frame at every physics update.
        width, depth = footprint
        found = (np.abs(local[:, 0]) <= width / 2 + .009)
        found &= (np.abs(local[:, 1]) <= depth / 2 + .009)
        found &= np.abs(local[:, 2]) <= .030
        self.pending[live[found]] = False

    def area_fraction(self):
        if self.overlay:
            return self.overlay.area.area_fraction(measured=True)

    def update(self):
        self.cleaned = len(self.marks) - int(np.count_nonzero(self.pending))
        if self.overlay:
            self.overlay.update()


async def trace_stroke(arm, motion, rack, stroke, forward, coverage, speed, jaw, on_phase,
                       check_base, label, initial, kind, base):
    vacuum = rack.held == "vacuum"
    spraying = rack.held == "spray"
    basin = kind == "Vanity" and spraying
    spray_distance = rack.basin_standoff if basin else rack.spray_standoff
    brush = rack.held == "brush"
    # Plan the aisle pose for the extended TCP but keep the tool short until
    # the arm has moved out of its folded carry pose.
    extension = .115 if kind == "Vanity" and vacuum else 0.
    offset = rack.tip + [0., 0., extension]
    face = rack.stage.GetPrimAtPath(rack.face_path)
    brush_radius = UsdGeom.Sphere(face).GetRadiusAttr().Get() if face and face.IsA(UsdGeom.Sphere) else 0.

    if vacuum:
        cap = UsdGeom.Capsule(face)
        capsule_radius = cap.GetRadiusAttr().Get()
        capsule_half_length = .5 * cap.GetHeightAttr().Get()
        capsule_center = UsdGeom.Xformable(face).GetLocalTransformation().ExtractTranslation()
        capsule_to_tip = rack.tip_in_tool_frame - np.asarray(capsule_center)
        boxes = []
        cylinders = []
        colliders = face.GetParent().GetChild("BodyColliders")
        suffix = "Extended" if face.GetName().endswith("Extended") else ""
        for name in ("Nozzle", "Lip", "Inlet", "MountBridge", "Neck"):
            part = colliders.GetChild(name + suffix)
            if not part:
                continue
            transform = np.asarray(UsdGeom.Xformable(part).GetLocalTransformation())
            center_to_tip = rack.tip_in_tool_frame - transform[3, :3]
            box = UsdGeom.Cube(part)
            if box:
                half_axes = transform[:3, :3] * (.5 * box.GetSizeAttr().Get())
                boxes.append((center_to_tip, half_axes))
            else:
                cylinder = UsdGeom.Cylinder(part)
                axis = transform["XYZ".index(cylinder.GetAxisAttr().Get()), :3]
                cylinders.append((center_to_tip, axis, cylinder.GetRadiusAttr().Get(),
                                  .5 * cylinder.GetHeightAttr().Get()))

    def working_offset(normal, orientation):
        if vacuum:
            # Include the extra depth that the tilted suction nozzle needs.
            local = orientation.inv().apply(normal)
            capsule_depth = capsule_radius + capsule_half_length * abs(local[0]) + capsule_to_tip @ local
            box_depth = max(np.abs(half_axes @ local).sum() + center_to_tip @ local
                            for center_to_tip, half_axes in boxes)
            depth = max(0., capsule_depth, box_depth)
            for center_to_tip, axis, cylinder_radius, half_length in cylinders:
                cosine = min(abs(axis @ local), 1.)
                depth = max(depth, center_to_tip @ local + half_length * cosine
                            + cylinder_radius * np.sqrt(1. - cosine**2))
            clearance = normal * depth
            if kind == "Squat":
                # Keep the lip above the foot-platform ribs beside the sampled surface.
                clearance[2] += .027
            return clearance
        if spraying:
            return orientation.apply([0., 0., -spray_distance])

        # The head is spherical: contact is along the surface normal while the tool
        # coordinate frame ends at the sphere's distal pole along its own axis.
        return brush_radius * (normal + orientation.apply([0., 0., 1.]))
    counter = kind == "Vanity" and vacuum
    if len(stroke) > 1:
        stroke = sample(np.asarray(stroke), .012, preserve=coverage.edited or vacuum)
    start, normal = stroke[0, :3], stroke[0, 3:]
    orientation = motion.orientation(normal, forward, rack.held, kind, start - base)
    standoff = motion.vacuum_gap(kind, normal) if vacuum else 0.
    flank = vacuum and motion.outer_wall(kind, normal)
    front = flank and kind == "Urinal" and normal @ forward < -.99
    # Approach from free space above the fixture. For inner-wall loops keep the wrist above
    # the opening during transitions, then advance in small Cartesian steps along the surface.
    clearance = np.array([0., 0., .13 if kind == "Vanity" else .10 if brush else .067])
    if kind == "Urinal":
        clearance = -.085*forward + [0., 0., .115 if brush else .085]
    if flank:
        outward = .056 if front else .040 if kind == "Urinal" else .065
        clearance = outward*normal + [0., 0., .10]
    # Approach the working point from above, with the gun above the rim.
    entry = start + clearance
    if brush and kind == "Toilet":
        # Enter inside the opening before moving out to the under-seat wall.
        entry = start + .065 * forward + [0., 0., .14]
    if basin or (spraying and kind == "Toilet"):
        entry = start + working_offset(normal, orientation) + [0., 0., .045]
    staged = kind == "Urinal" and vacuum and (initial or flank) and not front
    if staged:
        # Enter the gap between the bowl and divider parallel to the wall
        # of the bowl, with the wrist already rolled on the aisle side.
        staging = entry - (.245 if flank else .105) * forward
    else:
        staging = entry
    if initial or kind == "Vanity" or flank:
        current = arm.robot.get_dof_positions()[0, arm.arm].copy()
        seeds = (current, np.radians([10, 5, -75, -23, 90, -92]),
                 np.radians([-10, -20, -60, -30, 90, -90]),
                 np.radians([0, 10, -150, 50, 86, -90]))
        if kind == "Vanity":
            # Pick the elbow branch on the working side of the bowl.
            side = 1 if np.dot(entry - base, np.cross([0., 0., 1.], forward)) > .02 else -1
            seeds = (np.radians([45*side, 5, -90, -5, 90, -135]), *seeds)
        if kind == "Squat":
            seeds = (np.radians(SQUAT_ENTRY["brush" if brush else "vacuum"]), *seeds)
        fitted = motion.solve(staging, orientation, offset, seeds)
        if kind == "Vanity" or flank:
            if fitted is None:
                raise RuntimeError(f"{label}工作位逆解失败")
            # The rack and surface IK seeds can differ by a whole turn.
            near = fitted[5] + 2*np.pi * np.round((current[5] - fitted[5]) / (2*np.pi))
            if motion.lower[5] < near < motion.upper[5]:
                fitted[5] = near
        if kind == "Squat" and fitted is not None:
            gate = entry + [0., 0., .25]
            if vacuum or spraying:
                # Reach beyond the chassis before rolling the tool over the doorway.
                _, facing, _ = arm.point_geometry(offset)
                lead = base + .52 * forward + [0., 0., .78]
                await motion.transfer(lead, facing, offset, jaw)
                await motion.transfer(lead, orientation, offset, jaw)
                await motion.transfer(gate, orientation, offset, jaw)
                await motion.settle(gate, orientation, offset, jaw)
            else:
                # Track the brush along the open aisle. A joint-space swing
                # can carry its extended head sideways outside the doorway.
                await motion.transfer(gate, orientation, offset, jaw)
                await motion.settle(gate, orientation, offset, jaw)
            await motion.move(entry, orientation, offset, jaw, 1.3)
        elif fitted is not None:
            await arm.move_joints(np.degrees(fitted), jaw, 2.5)
        else:
            await motion.move(entry, orientation, offset, jaw, 3.0)
    else:
        await motion.move(entry, orientation, offset, jaw, 1.05)
    if staged:
        await motion.settle(staging, orientation, offset, jaw)
        await motion.transfer(entry, orientation, offset, jaw)
    await motion.settle(entry, orientation, offset, jaw)
    if kind == "Vanity" and vacuum:
        rack.set_extension(extension)
    approach = start + working_offset(normal, orientation)
    if not spraying:
        approach += (standoff if vacuum else .001) * normal
    if brush and kind == "Urinal":
        # Get inside the lip before descending onto the porcelain.
        inside = approach + .043 * normal
        await motion.transfer(inside + [0., 0., .065], orientation, offset, jaw, phase="lower")
        await motion.transfer(inside, orientation, offset, jaw, phase="lower")
    if brush and kind == "Toilet":
        await motion.transfer(approach + .045 * forward, orientation, offset, jaw, phase="lower")
    if kind == "Vanity" or flank or (kind == "Urinal" and brush):
        await motion.transfer(approach, orientation, offset, jaw, phase="lower")
    else:
        await motion.move(approach, orientation, offset, jaw, .95, phase="lower")

    distance = 0.
    recovered = 0.
    compression = 0.
    rolls_on_seat = vacuum and kind == "Toilet"
    vacuum_gap = standoff
    old_target = approach
    length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(stroke[:, :3], axis=0), axis=1))]
    # The usual 23 mm tracking tolerance is a full lip depth. Preserve
    # sharp turns and finish each one before advancing to the next lane.
    turns = []
    if (counter or flank) and len(stroke) > 2:
        steps = np.diff(stroke[:, :3], axis=0)
        lengths = np.diff(length)
        ids = np.flatnonzero(lengths > 1e-7)
        tangents = steps[ids] / lengths[ids, None]
        corners = (tangents[:-1] * tangents[1:]).sum(axis=1) < .8
        turns = list(length[ids[1:][corners]][::-1])
    cap = max(length[-1] / .02 * 2.5, 12.)
    last_update = 0.
    end_hold = 0.
    path_travel = 0.
    previous = None
    spray_run = rack.spray(enabled=True) if spraying else nullcontext()
    aim_cosine = .94 if spraying else .92
    tangent_limit = .012 if flank else .028 if spraying else .023
    stroke_speed = .090 if spraying else .055 if brush or rolls_on_seat else .110
    with spray_run:
        async for elapsed, dt in arm.steps(cap):
            values = np.array([np.interp(distance, length, values) for values in stroke.T])
            target, normal = values[:3], values[3:]
            normal /= np.linalg.norm(normal)
            orientation = motion.orientation(normal, forward, rack.held, kind, target - base)
            point, measured = rack.pose()
            sample_point = point - working_offset(normal, measured)
            delta = sample_point - target
            normal_error = np.dot(delta, normal)
            tangent_error = np.linalg.norm(delta - normal_error*normal)
            aligned = np.dot(measured.apply([0., 0., 1.]), orientation.apply([0., 0., 1.])) > aim_cosine
            if rolls_on_seat:
                aligned = (orientation * measured.inv()).magnitude() < .20
            close = aligned and tangent_error < tangent_limit
            if vacuum:
                working = close and -.014 < normal_error < .034
                if normal_error < -.006:
                    vacuum_gap = min(.027, vacuum_gap + .025*dt)
                else:
                    vacuum_gap = max(standoff, vacuum_gap - .005*dt)
            elif spraying:
                working = close and abs(normal_error) < .030
            else:
                # Allow the brush's rigid contact proxy to straddle a mesh seam.
                working = close and abs(normal_error) < (.022 if rack.touching else .017)
                compression = min(.002, compression + .001 * dt) if not rack.touching else .001
            if working:
                coverage.observe(sample_point, measured, rack.footprint, normal)
                if previous is not None:
                    path_travel += float(np.linalg.norm(previous - point))
                previous = point
            else:
                previous = None
            at_turn = bool(turns) and distance == turns[-1]
            if working and (not at_turn or tangent_error < .003):
                if at_turn:
                    turns.pop()
                recovered = 0.
                progress = min(speed("wipe"), stroke_speed)
                distance = min(turns[-1] if turns else length[-1], distance + dt*progress)
                if distance == length[-1]:
                    end_hold += dt
            else:
                recovered += dt
                if recovered > 4.:
                    raise RuntimeError(f"{label}跟踪中断，工具偏差 {np.linalg.norm(delta)*100:.1f} 厘米"
                                       f"（法向 {normal_error*100:.1f}，切向 {tangent_error*100:.1f}）")
            gap = vacuum_gap if vacuum else -compression
            if brush and kind == "Squat":
                gap += .0018 + .004 * np.clip((.026 - target[2])/.011, 0., 1.)
            aim = target + working_offset(normal, orientation) + gap * normal
            arm.correct_point(aim, orientation, offset, jaw, dt)
            if elapsed - last_update >= .75:
                last_update = elapsed
                check_base()
                coverage.update()
                area = coverage.area_fraction()
                suffix = "" if area is None else f" · 面积 {area:.1%}"
                on_phase(f"{label}  {coverage.cleaned}/{len(coverage.marks)}{suffix}")
            old_target = target
            if end_hold >= .45:
                break
        else:
            raise RuntimeError(f"{label}行程未完成")
    coverage.update()
    retreat = old_target + clearance
    if flank:
        await motion.transfer(retreat, orientation, offset, jaw, phase="lift")
        if staged:
            await motion.transfer(staging, orientation, offset, jaw)
        await RestroomLift(arm).wait_for_arm()
    elif vacuum and kind == "Urinal" and (old_target - base) @ forward < .68:
        await motion.transfer(retreat, orientation, offset, jaw, phase="lift")
        await motion.transfer(retreat - .135*forward, orientation, offset, jaw)
        await RestroomLift(arm).wait_for_arm()
    elif spraying and kind == "Urinal":
        # Pull the nozzle up past the lip, then back beyond the planner's
        # solid bounding box before the joint-space return.
        above = old_target + working_offset(normal, orientation) + [0., 0., .14]
        await motion.transfer(above, orientation, offset, jaw, phase="lift")
        await motion.transfer(above - .18*forward, orientation, offset, jaw, phase="lift")
    elif kind == "Vanity" or (spraying and kind == "Toilet"):
        if spraying:
            retreat = old_target + working_offset(normal, orientation) + [0., 0., .045]
        await motion.transfer(retreat, orientation, offset, jaw, phase="lift")
        if vacuum:
            rack.set_extension(0.)
    else:
        await motion.move(retreat, orientation, offset, jaw, .80, phase="lift")
    return path_travel


def cleaning_passes(stage, entry):
    """Preview and execution share the same collision-trimmed paths."""
    footprint = load("restroom_tools")["TOOLS"]["vacuum"].footprint
    return load("restroom_surfaces")["passes_for"](stage, entry, footprint)


async def clean(stage, layer, arm, target, entry, title, on_phase, motion_config, point_controls=None):
    tools = load("restroom_tools")
    kind = entry.GetName().rstrip("0123456789")
    compact = kind == "Vanity"
    labels = {"vacuum": "台面吸尘", "spray": "水盆冲洗"} if compact else TOOL_LABELS
    rack = tools["ToolRack"](stage, layer, arm, compact=compact)
    lift = RestroomLift(arm)
    working_extension = lift.extension_for(entry)
    passes = cleaning_passes(stage, entry)
    edits = {}
    if point_controls:
        if not point_controls.settings:
            raise RuntimeError("清扫点配置读取失败")
        edits = point_controls.settings.data["routes"]
    paths = {}
    for action in passes:
        record = edits.get(str(entry.GetPath()) + "/" + action.tool)
        try:
            surface = WorkSurface(stage, entry, action) if record else None
            route = PointRoute(action, record, surface)
            paths[action.tool] = (*route.compile(), route.changed)
        except (ValueError, KeyError, TypeError, IndexError) as error:
            raise RuntimeError(f"{title} {labels[action.tool]}清扫点无效，请检查编辑内容。{error}") from error
    if point_controls:
        point_controls.clear_live()
    motion = ToolMotion(arm, motion_config["speed"])
    jaw = motion_config["HOME_JAW"]
    dock = frame_of(target.GetChild("Dock"))
    forward = dock[:3, 0].copy()
    pose = arm.robot.get_root_transforms()[0].copy()
    # Stroke heuristics use a reference 100 mm behind the arm axis.
    stroke_origin = pose[:3] - .05 * forward
    if np.linalg.norm(pose[:2] - dock[:2, 3]) > .065:
        raise RuntimeError(f"底盘没有停靠在{title}前")
    orientation = Rotation.from_quat(pose[3:])

    def check_base():
        actual = arm.robot.get_root_transforms()[0]
        if (np.linalg.norm(actual[:2] - pose[:2]) > .072
                or (orientation.inv() * Rotation.from_quat(actual[3:])).magnitude() > .13):
            raise RuntimeError(f"{title}清洁时底盘偏移，请复位")

    results = {}
    with CollisionGuard(arm, rack), tools["parking_brake"](arm):
        if abs(lift.height - lift.home) > .0025:
            on_phase(f"升降柱调整至 {lift.home * 1000:.0f} 毫米换工具位置")
        await lift.move(lift.home)
        await lift.wait_for_arm()
        check_base()
        try:
            for number, action in enumerate(passes):
                label = f"{title} · {labels[action.tool]}"
                on_phase(f"正在取{labels[action.tool]}工具")
                await rack.pick(action.tool, on_phase)
                if not compact:
                    await arm.move_joints(motion_config["OUTSIDE_RISE"], jaw, 2.)
                if working_extension != lift.home:
                    on_phase(f"升降柱调整至 {working_extension * 1000:.0f} 毫米工作位置")
                    await lift.move(working_extension)
                    check_base()
                # The wide vacuum head follows its own approach from the raised pose.
                if not compact and action.tool != "vacuum":
                    await arm.move_joints(motion_config["OUTSIDE_VERTICAL"], jaw, 2.1)
                origin = stroke_origin
                if compact and action.tool == "spray":
                    # Aim relative to the actual basin, independent of docking error.
                    origin = frame_of(stage.GetPrimAtPath(action.surface))[:3, 3]
                if action.tool == "brush":
                    rack.monitor([Sdf.Path(action.surface)])
                strokes, marks, edited = paths[action.tool]
                tracker = CleaningPass(stage, layer, target, action.tool, marks, edited)
                if point_controls:
                    point_controls.bind_tracker(tracker, entry, action, strokes, forward, origin, rack.footprint)
                travel = 0.
                with rack.suction(enabled=action.tool == "vacuum"):
                    for i, stroke in enumerate(strokes):
                        traveled = await trace_stroke(
                            arm, motion, rack, stroke, forward, tracker, motion_config["speed"], jaw,
                            on_phase, check_base, label, i == 0, kind, origin,
                        )
                        travel += traveled
                tracker.update()
                covered = tracker.cleaned / len(tracker.marks)
                contacts = rack.contact_reports if action.tool == "brush" else 0
                results[action.tool] = {"coverage": round(covered, 3), "traveled_m": round(travel, 3),
                                        "contact_reports": contacts}
                area = tracker.area_fraction()
                if area is not None:
                    results[action.tool]["area_coverage"] = round(area, 4)
                if tracker.pending.any():
                    raise RuntimeError(f"{label}还有 {len(tracker.marks) - tracker.cleaned} 处未覆盖")
                if action.tool == "brush" and not contacts:
                    raise RuntimeError(f"{label}未检测到工具接触洁具")
                rack.stop_monitor()
                if not compact:
                    if kind == "Squat":
                        # Withdraw along the aisle before folding the wrist past the stall door.
                        up = np.array([0., 0., 1.])
                        retreat = dock[:3, 3] + .42*forward + .34*up
                        level = motion.orientation(up, forward, action.tool, kind, .47*forward)
                        await motion.move(retreat, level, rack.tip, jaw, 1.8, phase="lift")
                        await motion.settle(retreat, level, rack.tip, jaw)
                    elif action.tool != "vacuum":
                        if kind == "Urinal" and action.tool == "brush":
                            # Clear the front lip before handing the retracted
                            # brush back to the joint planner.
                            point, facing, _ = arm.point_geometry(rack.tip)
                            above = point.copy()
                            above[2] = max(above[2], .72)
                            await motion.transfer(above, facing, rack.tip, jaw, phase="lift")
                            await motion.transfer(above - .19*forward, facing, rack.tip, jaw)
                        if kind == "Toilet":
                            # Leave the bowl vertically before handing off to the
                            # joint planner, whose bowl box spans the whole opening.
                            point, facing, _ = arm.point_geometry(rack.tip)
                            above = point.copy()
                            above[2] = max(above[2], dock[2, 3] + .54)
                            if above[2] > point[2] + .001:
                                await motion.move(above, facing, rack.tip, jaw, 1.2, phase="lift")
                                await motion.settle(above, facing, rack.tip, jaw)
                        await lift.wait_for_arm()
                        await arm.move_joints(motion_config["OUTSIDE_VERTICAL"], jaw, 2.1)
                    raised = motion_config["OUTSIDE_RISE"]
                    if action.tool == "vacuum":
                        wrist = arm.arm[5]
                        target_roll = np.radians(raised[5])
                        if abs(arm.robot.get_dof_positions()[0, wrist] - target_roll) > np.pi / 2:
                            # Open the wrist before unwinding the wide head past Link2.
                            await arm.move_joints([*raised[:4], 53., raised[5]], jaw, 1.8)
                            async for _, _ in arm.steps(4.):
                                if abs(arm.robot.get_dof_positions()[0, wrist] - target_roll) < np.radians(5.):
                                    break
                            else:
                                raise RuntimeError("吸头腕部未转回收纳角度，动作已停止")
                    await arm.move_joints(raised, jaw, 1.8)
                if working_extension != lift.home:
                    on_phase(f"升降柱返回 {lift.home * 1000:.0f} 毫米换工具位置")
                    await lift.move(lift.home)
                    check_base()
                await rack.store(on_phase, stay_at_rack=number + 1 < len(passes))
                check_base()
        finally:
            rack.stop_monitor()
        await arm.move_joints(TRANSPORT, jaw, 1.6)
        await lift.wait_for_arm()
        if lift.transit != lift.home:
            on_phase(f"升降柱下降至 {lift.transit * 1000:.0f} 毫米行驶位置")
            await lift.move(lift.transit)
        check_base()
    on_phase(f"{title}清洁完成，工具已归位")
    return results
