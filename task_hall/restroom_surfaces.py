"""Derive restroom cleaning paths from the composed USD fixture geometry."""

from dataclasses import dataclass, replace

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics


@dataclass(frozen=True)
class CleaningPass:
    tool: str
    surface: str
    strokes: tuple
    mark_spacing: float = .042
    extra_surface: str = ""

    @property
    def length(self):
        return sum(float(np.linalg.norm(np.diff(stroke[:, :3], axis=0), axis=1).sum())
                   for stroke in self.strokes)


def _combined(points, normals, matrix):
    xyz = np.asarray(matrix, dtype=float)
    world_points = points @ xyz[:3, :3] + xyz[3, :3]
    world_normals = normals @ np.linalg.inv(xyz[:3, :3]).T
    world_normals /= np.linalg.norm(world_normals, axis=-1, keepdims=True)
    return np.concatenate((world_points, world_normals), axis=-1)


def _annulus(mesh, first, last, spacing, cache, sides, rear_start=None):
    """Spiral across the lofted bands of an actual cleanable mesh.

    Fixture meshes use equally sized vertex rings, starting at the rear.
    Every pass enters at the front, and a full final turn sweeps the inner edge.
    """
    vertices = np.asarray(UsdGeom.Mesh(mesh).GetPointsAttr().Get(), dtype=float)
    rings = vertices.reshape(-1, sides, 3)
    if last > len(rings) - 1:
        raise RuntimeError(f"洁具的曲面结构与清洁路径不匹配 {mesh.GetPath()}")
    if first == last:
        level = np.full(sides + 1, first, dtype=float)
    else:
        levels = np.r_[first, np.arange(int(first) + 1, last), last]
        ring_index = np.minimum(levels.astype(int), len(rings) - 2)
        bands = rings[ring_index] + (levels - ring_index)[:, None, None] * (
            rings[ring_index + 1] - rings[ring_index])
        # Use the longest advance across each band so the cross-pass spacing is
        # bounded even on the raised rear lip of a urinal or squat fixture.
        travel = np.r_[0., np.cumsum(np.linalg.norm(np.diff(bands, axis=0), axis=2).max(axis=1))]
        turns = max(1, int(np.ceil(travel[-1] / spacing)))
        radius_turns = np.minimum(np.arange((turns + 1) * sides + 1) / sides, turns)
        level = np.interp(radius_turns * (travel[-1] / turns), travel, levels)
    angular_vertex = (np.arange(len(level)) + sides // 2) % sides

    if rear_start is not None:
        # Under the cistern shelf the brush has to enter the bowl lower.
        rear = np.clip((np.cos(angular_vertex * (2*np.pi/sides)) - .5) * 2, 0., 1.)
        level = np.maximum(level, first + (rear_start-first)*rear)

    def evaluate(rows, angles):
        lower = np.clip(rows.astype(int), 0, len(rings) - 2)
        across = (rows - lower)[:, None]
        return (1 - across) * rings[lower, angles] + across * rings[lower + 1, angles]

    points = evaluate(level, angular_vertex)
    along = evaluate(level, (angular_vertex + 1) % sides) - evaluate(level, (angular_vertex - 1) % sides)
    across = evaluate(np.minimum(level + .025, len(rings) - 1), angular_vertex) - evaluate(
        np.maximum(level - .025, 0), angular_vertex)
    normal = np.cross(along, across)
    return _combined(points, normal, cache.GetLocalToWorldTransform(mesh))


def _loft_mesh(stage, fixture, relative):
    mesh = stage.GetPrimAtPath(fixture.GetPath().AppendPath(relative))
    if not mesh or not mesh.IsA(UsdGeom.Mesh) or not mesh.HasAPI(UsdPhysics.CollisionAPI):
        raise RuntimeError(f"洁具缺少定位所需的碰撞曲面 {fixture.GetPath()} / {relative}")
    return mesh


def _loft_pass(stage, cache, fixture, relative, tool, sides, first, last, spacing, *, rear_start=None):
    mesh = _loft_mesh(stage, fixture, relative)
    coverage = _annulus(mesh, first, last, spacing, cache, sides, rear_start)
    return CleaningPass(tool, str(mesh.GetPath()), (coverage,))


def _outer_wall(mesh, cache, sides, levels, columns, normal):
    """Sweep alternating vertical strips along a wall of the outer loft."""
    rings = np.asarray(UsdGeom.Mesh(mesh).GetPointsAttr().Get()).reshape(-1, sides, 3)
    points = []
    for i, column in enumerate(columns):
        for level in (levels[::-1] if i % 2 else levels):
            k = int(level)
            points.append(rings[k, column] + (level-k)*(rings[k+1, column]-rings[k, column]))
    normals = np.tile(normal, (len(points), 1))
    return _combined(np.asarray(points), normals, cache.GetLocalToWorldTransform(mesh))


def _outer_sides(mesh, cache, sides, levels, offsets):
    return tuple(_outer_wall(mesh, cache, sides, levels,
                             [sign * (sides//4 + i) for i in offsets], (0., sign, 0.))
                 for sign in (-1, 1))


def _flush_counter(center, aperture, front, rear, sides, obstacles, half_width):
    """Cross the flush rim with the lip, keeping its centre on the counter."""
    # Short strokes on either side reach behind the opening without putting
    # the shaft under the spout. Their mouths overlap on the centre line.
    inner = .80 * half_width
    rx, ry = aperture + .002
    if inner >= ry or rear <= center[0] + rx or front >= center[0] - rx:
        raise RuntimeError("台面太窄，无法环绕水盆")
    arc = np.linspace(0., np.arcsin(inner / ry), 12)
    neck = rx * np.cos(arc[-1])

    def bank(sign, edge):
        outer = sign * (edge - center[1])
        # A dispenser cuts off the outer lane. Sweep right up to its side
        # with the next lane instead of losing the whole strip behind it.
        shoulder = (outer + ry) / 2
        limit = rear
        for start, end in obstacles:
            near, far = sorted(sign * (y-center[1]) for y in (start[1], end[1]))
            if near < outer < far and start[0] < limit:
                limit = start[0]
                shoulder = near - .001
        if not ry < shoulder < outer or limit <= front:
            raise RuntimeError("台面障碍物挡住环绕路线，请检查摆放位置")
        x = center[0]
        rows = [(front, outer), (limit, outer)]
        if limit < rear:
            rows.append((limit, shoulder))
        # Sweep the narrow apron from both directions. Leave the rear
        # lane on the ellipse, so the connector never cuts across the bowl.
        rows.extend([(rear, shoulder), (front, shoulder),
                     (front, ry), (x-neck, ry), (x-neck, inner),
                     (front, inner), (front, ry), (rear, ry), (rear, inner)])
        rows.extend(zip(x+rx*np.cos(arc[::-1]), ry*np.sin(arc[::-1])))
        xy = np.array(rows)
        xy[:, 1] = center[1] + sign*xy[:, 1]
        return xy

    angle = np.linspace(0., 2*np.pi, 145)
    loop = center + np.column_stack((rx*np.cos(angle), ry*np.sin(angle)))
    xy = np.vstack((bank(-1, sides[0]), loop[1:-1], bank(1, sides[1])[::-1]))
    # Check full segments, including turns, against the expanded obstacles.
    for start, end in obstacles:
        if np.any(((np.maximum(xy[:-1], xy[1:]) > start) &
                   (np.minimum(xy[:-1], xy[1:]) < end)).all(axis=1)):
            raise RuntimeError("台面障碍物挡住环绕路线，请检查摆放位置")
    return xy


def _vanity_strokes(stage, cache, entry, fixture, counter, pitch, width, depth):
    """Sweep the counter segment assigned to this sink, skipping the vessel and tap."""
    frame = cache.GetLocalToWorldTransform(fixture)
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    bounds = box.ComputeRelativeBound(counter, fixture).ComputeAlignedRange()
    low, high = np.asarray(bounds.GetMin()), np.asarray(bounds.GetMax())
    inverse = frame.GetInverse()
    wing = entry.GetParent()
    for neighbor in wing.GetChildren():
        if not neighbor.GetName().startswith("Vanity") or neighbor == entry:
            continue
        link = neighbor.GetRelationship("cleaning:fixture").GetTargets()
        if not link:
            continue
        origin = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(link[0])).ExtractTranslation()
        midpoint_y = inverse.Transform(origin)[1] * .5
        if midpoint_y < 0:
            low[1] = max(low[1], midpoint_y)
        else:
            high[1] = min(high[1], midpoint_y)

    # Subtract the tool footprint from the free area. Bounds are measured
    # in the sink frame so edits to the washroom props affect the next run.
    vessel = stage.GetPrimAtPath(fixture.GetPath().AppendPath("Porcelain/Vessel"))
    vessel_box = box.ComputeRelativeBound(vessel, fixture).ComputeAlignedRange()
    center = np.asarray(vessel_box.GetMidpoint())[:2]

    aperture = counter.GetAttribute("cleaning:apertureRadii").Get()
    x0 = low[0] + (.005 if aperture is not None else .012)
    x1 = high[0] - .020
    y0, y1 = low[1] + .019, high[1] - .019
    obstacles = []
    mixer = fixture.GetPath().AppendChild("Mixer")
    # Include the tilted lip's projected corners. Raised vessels still
    # require the larger clearance for the nozzle housing.
    margin = (.010, .009) if aperture is not None else (.034, .016)
    footprint = np.array([depth, width]) * .5 + margin
    for prim in Usd.PrimRange(counter.GetParent(), Usd.TraverseInstanceProxies()):
        if prim == counter or prim == vessel or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if prim.GetAttribute("physics:collisionEnabled").Get() is False:
            continue
        bounds = box.ComputeRelativeBound(prim, fixture).ComputeAlignedRange()
        if bounds.IsEmpty():
            continue
        minimum, maximum = np.asarray(bounds.GetMin()), np.asarray(bounds.GetMax())
        if maximum[2] <= high[2] + .003 or minimum[2] >= high[2] + .38:
            continue
        start, end = minimum[:2] - footprint, maximum[:2] + footprint
        if aperture is not None and minimum[2]-high[2] > .15:
            # The extended head is low. At the height of the wall fittings
            # only the narrower shaft, set back towards the aisle, passes.
            start = minimum[:2] + [.060, -.050]
            end = maximum[:2] + [.20, .050]
        if maximum[2] > high[2] + .085:
            # The wrist leans toward the robot on deep reaches. Keep it out
            # of the narrow strip between tall accessories and the back wall.
            end[0] = max(end[0], x1 + .001)
        if prim.GetPath().HasPrefix(mixer):
            start[1] -= .026
            end[1] += .026
        if end[0] > x0 and start[0] < x1 and end[1] > y0 and start[1] < y1:
            obstacles.append((start, end))

    if aperture is not None:
        # The splashback bounds the deep lanes across the whole bay.
        rear = min([x1] + [a[0] for a, b in obstacles if a[1] <= y0 and b[1] >= y1])
        xy = _flush_counter(center, np.array(aperture), x0, rear, (y0, y1), obstacles, width/2)
        xyz = np.column_stack((xy, np.full(len(xy), high[2])))
        yield _combined(xyz, np.tile((0., 0., 1.), (len(xy), 1)), frame)
        return

    radius = .5 * np.asarray(vessel_box.GetSize())[:2] + .012

    def depth_limit(y, other_y):
        """Deepest safe x across a row or its turn to the next row."""
        lo, hi = sorted((y, other_y))
        limit = x1
        for start, end in obstacles:
            if start[1] < hi and end[1] > lo and end[0] > x0:
                limit = min(limit, start[0])
        # The nearest part of the rectangular head must clear the oval
        # throughout the connector, including turns near the rim.
        lateral = max(lo-center[1], center[1]-hi, 0.)
        yr = max(lateral-footprint[1], 0.) / radius[1]
        if yr < 1.:
            span = radius[0] * np.sqrt(1 - yr**2) + footprint[0]
            limit = min(limit, center[0]-span)
        return limit

    # Place the first full-depth pass just outside the rim. Anchor both
    # sides independently so narrow scoops near the front do not disappear
    # when the adjacent fixture or the outer counter edge moves.
    rim = radius[1] + footprint[1]
    rows = []
    for sign, edge in ((-1, y0), (1, y1)):
        outer = sign * (edge-center[1])
        inner = rim + .003
        if outer > inner:
            count = int(np.ceil((outer-inner) / pitch)) + 1
            # Even pairs finish at the front, with room to retract the head.
            distances = np.linspace(inner, outer, count + count % 2)
        else:
            distances = []
        # Where the basin curves away, use shorter strokes on the front corners.
        corners = [rim-pitch, rim-.010]
        offsets = [d for d in corners if 0. < d <= outer] + list(distances)
        rows.extend([center[1] + sign * d for d in offsets])

    strokes = []
    last_y = None
    outbound = True
    for y in rows:
        # Approach from the aisle and stop at the first obstacle.
        limit = depth_limit(y, y)
        if limit <= x0 + .012:
            last_y = None
            continue
        join = depth_limit(y, last_y) if last_y is not None else x0
        if last_y is None or abs(y-last_y) > pitch + 1e-6 or join < x0:
            strokes.append([])
            outbound = True
        stroke = strokes[-1]
        if not outbound:
            # Step back before changing rows where the boundary narrows.
            if stroke[-1][0] > join + 1e-6:
                stroke.append((join, last_y))
            if limit > join + 1e-6:
                stroke.append((join, y))
        start, end = (x0, limit) if outbound else (limit, x0)
        x = np.linspace(start, end, int(np.ceil(abs(end - start) / .018)) + 1)
        stroke.extend(zip(x, np.full(len(x), y)))
        last_y = y
        outbound = not outbound

    for stroke in strokes:
        xyz = np.column_stack((np.asarray(stroke), np.full(len(stroke), high[2])))
        up = np.tile((0, 0, 1), (len(xyz), 1))
        yield _combined(xyz, up, frame)

def _wall_clearance(action, wall, radius, clearance=.004):
    """Trim the urinal's recessed mounting gap near the wall."""
    strokes = []
    for stroke in action.strokes:
        centers_x = stroke[:, 0] + radius * stroke[:, 3]
        allowed = centers_x - radius >= wall + clearance
        breaks = np.flatnonzero(np.diff(np.r_[False, allowed, False]))
        strokes.extend(stroke[start:end] for start, end in zip(breaks[::2], breaks[1::2])
                       if end - start >= 3)
    if not strokes:
        raise RuntimeError("小便器外围没有足够的工具活动空间")
    return CleaningPass(action.tool, action.surface, tuple(strokes))


def _avoid_urinal_spreader(stage, entry, action, forward, base):
    from restroom_motion import ToolMotion

    fixture_path, = entry.GetRelationship("cleaning:fixture").GetTargets()
    spreader = stage.GetPrimAtPath(fixture_path.AppendPath("Flush/Spreader/CollisionProxy"))
    if not spreader or spreader.GetAttribute("physics:collisionEnabled").Get() is False:
        return action
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]).ComputeWorldBound(spreader).ComputeAlignedRange()
    low, high = np.asarray(bounds.GetMin()), np.asarray(bounds.GetMax())
    brush = stage.GetPrimAtPath("/World/Robot/DetachableTools/Brush")
    face = UsdGeom.Sphere(brush.GetChild("WorkingFace"))
    face_center = np.asarray(face.GetLocalTransformation().ExtractTranslation())
    face_radius = face.GetRadiusAttr().Get()
    samples = [(np.zeros(3), face_radius)]
    cache = UsdGeom.XformCache()
    body = list(brush.GetChild("BodyColliders").GetChildren())
    for name in ("RackKey", "StowedRackKey"):
        key = brush.GetChild(name)
        if not key:
            continue
        for shape in Usd.PrimRange(key):
            if (shape.HasAPI(UsdPhysics.CollisionAPI)
                    and shape.GetAttribute("physics:collisionEnabled").Get() is not False):
                body.append(shape)
    for shape in body:
        transform, _ = cache.ComputeRelativeTransform(shape, brush)
        cylinder = UsdGeom.Cylinder(shape)
        cube = UsdGeom.Cube(shape)
        if cylinder:
            axis = "XYZ".index(cylinder.GetAxisAttr().Get())
            radius = cylinder.GetRadiusAttr().Get()
            half = .5 * cylinder.GetHeightAttr().Get()
        elif cube:
            half_axes = .5 * cube.GetSizeAttr().Get() * np.linalg.norm(np.asarray(transform)[:3, :3], axis=1)
            axis = int(np.argmax(half_axes))
            radius = np.linalg.norm(np.delete(half_axes, axis))
            half = .5 * cube.GetSizeAttr().Get()
        else:
            continue
        for fraction in np.linspace(-1., 1., 17):
            local = np.zeros(3)
            local[axis] = half * fraction
            center = np.asarray(transform.Transform(Gf.Vec3d(*local))) - face_center
            samples.append((center, radius))
    local_samples, radii = map(np.asarray, zip(*samples))

    def allowed(values):
        target, normal = values[:3], values[3:]
        orientation = ToolMotion.orientation(normal, forward, "brush", "Urinal", target - base)
        centers = target + normal * face_radius + orientation.apply(local_samples)
        distance = np.linalg.norm(np.maximum(np.maximum(low - centers, centers - high), 0.), axis=1)
        return np.all(distance >= radii + .009)

    strokes = []
    for stroke in action.strokes:
        safe = np.fromiter((allowed(row) for row in stroke), dtype=bool, count=len(stroke))
        breaks = np.flatnonzero(np.diff(np.r_[False, safe, False]))
        strokes.extend(stroke[start:end] for start, end in zip(breaks[::2], breaks[1::2])
                       if end - start >= 3 and np.linalg.norm(stroke[start, :3] - stroke[end - 1, :3]) > .005)
    if not strokes:
        raise RuntimeError("小便器出水口旁没有足够的刷洗空间")
    return replace(action, strokes=tuple(strokes))


def passes_for(stage, entry, vacuum_footprint):
    """Return ordered passes with (world position, outward normal) rows in each stroke.

    Rows in separate strokes are disconnected. In particular, a countertop
    stroke on one side of the basin must be lifted before moving to the other.
    """
    if isinstance(entry, str):
        entry = stage.GetPrimAtPath(entry)
    targets = entry.GetRelationship("cleaning:fixture").GetTargets() if entry else []
    if len(targets) != 1:
        raise RuntimeError("清洁目标缺少洁具模型")
    fixture = stage.GetPrimAtPath(targets[0])
    if not fixture:
        raise RuntimeError(f"未找到清洁目标的洁具模型 {targets[0]}")
    kind = entry.GetName().rstrip("0123456789")
    cache = UsdGeom.XformCache()
    vacuum_width, vacuum_depth = vacuum_footprint

    if kind == "Vanity":
        target = stage.GetPrimAtPath(entry.GetRelationship("cleaning:target").GetTargets()[0])
        counter_path, = target.GetRelationship("cleaning:surface").GetTargets()
        counter = stage.GetPrimAtPath(counter_path)
        # Vacuum only the exposed countertop. The water path follows the
        # inward bands of the porcelain, from the front around to the drain.
        strokes = tuple(_vanity_strokes(stage, cache, entry, fixture, counter, .039, vacuum_width, vacuum_depth))
        if not strokes:
            raise RuntimeError("台面障碍物之间没有足够的清洁空间")
        start = 13.75 if counter.GetAttribute("cleaning:apertureRadii").Get() is not None else 13.7
        rinse = _loft_pass(stage, cache, fixture, "Porcelain/Vessel", "spray", 72, start, 17.6, .048)
        return CleaningPass("vacuum", str(counter_path), strokes, mark_spacing=.030), rinse

    if kind == "Toilet":
        # Reverse each complete lap to unwind the offset nozzle as the
        # wrist rolls over the seat. Always start and end at the front.
        mesh = _loft_mesh(stage, fixture, "OvalSeat")
        laps = [_annulus(mesh, level, level, .038, cache, 48)
                for level in (4.05, 4.50, 4.95)]
        seat_path = np.vstack((laps[0], laps[1][::-1], laps[2]))
        ceramic = _loft_mesh(stage, fixture, "CeramicBowl")
        sides = _outer_sides(ceramic, cache, 48, [3.94, 3., 2., 1.55], [2, -2])
        return (
            CleaningPass("vacuum", str(mesh.GetPath()), (seat_path, *sides),
                         extra_surface=str(ceramic.GetPath())),
            # The seat and rear ledge cover the upper bowl. Its pedestal closes the bottom.
            _loft_pass(stage, cache, fixture, "CeramicBowl", "brush", 48, 7.05, 8.55, .025, rear_start=7.91),
            _loft_pass(stage, cache, fixture, "CeramicBowl", "spray", 48, 7.12, 9.35, .035),
        )
    if kind == "Squat":
        pan = "Porcelain/PanAndFootPlatforms"
        return (
            # The wide nozzle follows the top deck. Keep the round brush above the floor slab.
            _loft_pass(stage, cache, fixture, pan, "vacuum", 72, 4.65, 7.40, .030),
            _loft_pass(stage, cache, fixture, pan, "brush", 72, 8.10, 13.00, .030),
            _loft_pass(stage, cache, fixture, pan, "spray", 72, 8.12, 14.65, .042),
        )
    if kind == "Urinal":
        bowl = "Porcelain/WallHungBowl"
        mesh = stage.GetPrimAtPath("/World/Interior/Architecture/Structure/MenWest")
        box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        wall = box.ComputeWorldBound(mesh).ComputeAlignedRange().GetMax()[0]
        vacuum = _loft_pass(stage, cache, fixture, bowl, "vacuum", 72, 8.30, 9.25, .037)
        shell = stage.GetPrimAtPath(vacuum.surface)
        front = _outer_wall(shell, cache, 72, [7.4, 7., 6., 5., 4.6], [37, 35], (-1., 0., 0.))
        sides = _outer_sides(shell, cache, 72, [7.8, 7., 6., 5.12], [2, 0])
        rim = _wall_clearance(vacuum, wall, 0., clearance=.145)
        target, = entry.GetRelationship("cleaning:target").GetTargets()
        dock = np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(target.AppendChild("Dock"))))
        brush = _loft_pass(stage, cache, fixture, bowl, "brush", 72, 11.65, 17.80, .035)
        return (
            # The nozzle spans the bowl and tilts inward above the front lip.
            CleaningPass("vacuum", rim.surface, (*rim.strokes, front, *sides)),
            _avoid_urinal_spreader(stage, entry, brush, dock[0, :3], dock[3, :3]),
            _loft_pass(stage, cache, fixture, bowl, "spray", 72, 11.35, 17.90, .043),
        )
    raise RuntimeError(f"没有为该洁具配置换工具清洁程序 {entry.GetPath()}")
