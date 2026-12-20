"""Display the articulated water line and the spray fan from the measured nozzle pose."""
from heapq import heappop, heappush
from itertools import product
import math

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, Vt
from scipy.spatial.transform import Rotation


CHASSIS = "/World/Robot/Base/chassis"
TANK = CHASSIS + "/WaterTank"
TOOL = "/World/Robot/DetachableTools/ToiletCloth"
HOSE = CHASSIS + "/WaterSupplyHose"
GUIDE = CHASSIS + "/WaterSupplyGuide"
OUTLET = TOOL + "/SprayOutlet"

_JET_RANGE = .16
# Narrow the fan at the longer basin standoff to keep it inside the lip.
BASIN_JET_RANGE = .220
BASIN_HALF_WIDTH = .025
_PARTICLES = np.arange(96)
_JET_PHASE = (_PARTICLES * .61803398875) % 1.
_JET_LATERAL = 2. * ((_PARTICLES * .41421356237) % 1.) - 1.
_JET_DEPTH = 2. * ((_PARTICLES * .73205080757) % 1.) - 1.


def _port(stage, path, root):
    marker = stage.GetPrimAtPath(path)
    if not marker:
        raise RuntimeError(f"供水组件缺少接口定位点 {path}")
    cache = UsdGeom.XformCache()
    frame = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(root))
    transform = cache.GetLocalToWorldTransform(marker) * frame.GetInverse()
    axis = np.asarray(transform.TransformDir(Gf.Vec3d(0., 0., 1.)))
    return np.asarray(transform.ExtractTranslation()), axis / np.linalg.norm(axis)


_RADIUS = .004
_CLEARANCE = .0012
_STEP = .038
_NEIGHBORS = tuple(sorted(
    (np.array(d, dtype=int) for d in product((-1, 0, 1), repeat=3) if any(d)),
    key=lambda d: int(d @ d),
))


class WaterLineRoute:
    def __init__(self, start, start_axis, guide, tank, tool, guide_path):
        self.start = np.asarray(start)
        self.start_axis = np.asarray(start_axis)
        self.guide = np.asarray(guide)
        self.tank = tank
        self.tool = tool
        self.guide_path = guide_path
        self.trunk = None
        self.previous = None
        self.calls = 0
        self.last_obstacle = ""

    def reset_scene(self, query, point, origin, rotation):
        self.query = query
        self.float3 = point
        self.origin = np.asarray(origin)
        self.rotation = rotation
        self.edges = {}
        self.contacts = {}
        self.calls = 0
        self.last_obstacle = ""
        self.failure = ""

    def _blocked(self, a, b, seating=""):
        key = (tuple(a), tuple(b), seating)
        existing = self.edges.get(key)
        if existing is not None:
            return existing
        self.calls += 1
        movement = b - a
        length = float(np.linalg.norm(movement))
        world = self.rotation.apply(a) + self.origin
        blocked = False

        def receive(hit):
            nonlocal blocked
            path = str(hit.collision)
            if path == self.guide_path or path.startswith(self.guide_path + "/"):
                return True
            distance = float(getattr(hit, "distance", 0.))
            if seating == "source" and path == self.tank + "/TankFitting" and distance <= .006:
                return True
            if seating == "tool" and path.startswith(self.tool + "/") and distance <= .008:
                return True
            if not seating and hasattr(hit, "normal"):
                normal = self.rotation.inv().apply(tuple(hit.normal))
                self.contacts[key] = normal, distance
            blocked = True
            self.last_obstacle = path
            return False

        if length > 1e-6:
            direction = self.rotation.apply(movement / length)
            self.query.sweep_sphere_all(
                _RADIUS + _CLEARANCE, self.float3(*world), self.float3(*direction), length, receive, True
            )
        else:
            self.query.overlap_sphere(_RADIUS + _CLEARANCE, self.float3(*world), receive, False)
        self.edges[key] = blocked
        return blocked

    def clear(self, points):
        return not any(self._blocked(a, b) for a, b in zip(points, points[1:]))

    def _slide(self, span):
        """Keep the last bend and push only the section touching a collider."""
        span = span.copy()
        for _ in range(10):
            for i, (a, b) in enumerate(zip(span, span[1:])):
                if self._blocked(a, b):
                    break
            else:
                return span
            contact = self.contacts.get((tuple(a), tuple(b), ""))
            if contact is None:
                break
            normal, distance = contact
            # If the sweep starts inside the obstacle PhysX reports the negative
            # sweep direction. Query from the other end for a surface normal.
            if distance < 1e-6 and self._blocked(b, a):
                back = self.contacts.get((tuple(b), tuple(a), ""))
                if back and back[1] > 1e-6:
                    normal, distance = back[0], np.linalg.norm(b-a) - back[1]
            center = i + np.clip(distance / max(np.linalg.norm(b-a), 1e-9), 0., 1.)
            weights = np.exp(-.5 * ((np.arange(len(span)) - center) / 1.35)**2)
            span[1:-1] += .006 * weights[1:-1, None] * normal
        return None

    def deform(self, points, home, end, axis, dt):
        """Follow the two ports with a fixed number of vertices, in chassis space."""
        if self._blocked(points[0], points[1], "source") or not self.clear(points[1:5]):
            return None
        for length in (.009, .006, .003):
            first = end + length * axis
            if not self._blocked(end, first, "tool"):
                break
        else:
            self.failure = "terminal"
            return None
        # The guide and the exposed ferrule are pinned. Spread wrist translation
        # along the free section, then relax towards a broad, tangent bend.
        t = np.linspace(0., 1., len(points) - 5)[:, None]
        span = points[4:-1] + t * (first - points[-2])
        span[0], span[-1] = self.guide, first
        reach = np.linalg.norm(first - self.guide)
        u = 1. - t
        high = self.guide + [0., 0., min(.33, .10 + .34 * reach)]
        lead = first + min(.20, .09 + .15 * reach) * axis
        arc = u**3*self.guide + 3*u*u*t*high + 3*u*t*t*lead + t**3*first
        rest = home[4:-1] + t * (first - home[-2])
        pull = min(1., np.linalg.norm(end - home[-1]) / .24)
        delta = rest + pull * (arc - rest) - span
        delta *= min(1., .55 * dt / max(1e-9, np.linalg.norm(delta, axis=1).max()))
        relaxed = span + delta
        relaxed[0], relaxed[-1] = self.guide, first
        if self.clear(relaxed):
            return np.vstack((points[:4], relaxed, end))
        clear = self._slide(span)
        if clear is None:
            clear = self._slide(relaxed)
        if clear is None:
            return None
        return np.vstack((points[:4], clear, end))

    def fit_route(self, route, previous):
        """Retain every collision-checked corner when inserting spare vertices."""
        guide = int(np.argmin(np.linalg.norm(route - self.guide, axis=1)))
        count = len(previous)
        parts = []
        for path, segments in ((route[1:guide+1], 3), (route[guide:-1], count - 6)):
            if len(path) > segments + 1:
                path = self._prune(path)
            if len(path) > segments + 1:
                return None
            lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
            divisions = np.ones(len(lengths), dtype=int)
            for _ in range(segments - len(lengths)):
                divisions[np.argmax(lengths / divisions)] += 1
            for a, b, n in zip(path, path[1:], divisions):
                parts.append(np.linspace(a, b, n, endpoint=False))
        fitted = np.vstack((route[0], *parts, route[-2:]))
        # Try a small part of the detour first, without cutting through the obstacle.
        start = previous[4:-1] + np.linspace(0., 1., count-5)[:, None] * (fitted[-2]-previous[-2])
        for amount in (.06, .15, .35, .65):
            span = start + amount * (fitted[4:-1]-start)
            span[0], span[-1] = fitted[4], fitted[-2]
            if self.clear(span):
                fitted[4:-1] = span
                break
        return fitted

    def _prune(self, path):
        if len(path) < 3:
            return np.asarray(path)
        result = [path[0]]
        begin = 0
        while begin < len(path) - 1:
            for end in range(len(path) - 1, begin, -1):
                if not self._blocked(path[begin], path[end]):
                    result.append(path[end])
                    begin = end
                    break
            else:
                return np.asarray(path)
        return np.asarray(result)

    def _search(self, start, goal):
        """A bounded voxel search couples each edge with a continuous sweep."""
        if not self._blocked(start, goal):
            return np.vstack((start, goal))
        anchor = np.asarray(start)
        minimum = np.maximum((-.85, -1.45, .065), np.minimum(start, goal) - (.25, .30, .35))
        maximum = np.minimum((2.65, 1.55, 2.12), np.maximum(start, goal) + (.35, .35, .48))
        minimum = np.minimum(minimum, np.minimum(start, goal) - .025)
        maximum = np.maximum(maximum, np.maximum(start, goal) + .025)
        neighbors = tuple((delta, float(np.linalg.norm(delta)) * _STEP) for delta in _NEIGHBORS)
        start_key = (0, 0, 0)
        queue = [(0., 0., start_key)]
        best = {start_key: 0.}
        previous = {}
        expansions = 0
        while queue and expansions < 290:
            _, cost, key = heappop(queue)
            if cost > best[key] + 1e-9:
                continue
            expansions += 1
            position = anchor + _STEP * np.asarray(key)
            # The last edge is exact, even if the connector is between grid voxels.
            near_goal = expansions < 40 or np.linalg.norm(position - goal) < .19
            if near_goal and not self._blocked(position, goal):
                path = [goal, position]
                while key != start_key:
                    key = previous[key]
                    path.append(anchor + _STEP * np.asarray(key))
                return self._prune(path[::-1])
            for delta, length in neighbors:
                neighbor = tuple(np.asarray(key) + delta)
                candidate = position + _STEP * delta
                if (candidate < minimum).any() or (candidate > maximum).any():
                    continue
                amount = cost + length
                if amount >= best.get(neighbor, math.inf) - 1e-8 or self._blocked(position, candidate):
                    continue
                best[neighbor] = amount
                previous[neighbor] = key
                priority = amount + 1.42 * float(np.linalg.norm(candidate - goal))
                heappush(queue, (priority, amount, neighbor))
        return None

    def _fixed_trunk(self):
        first = self.start + .014 * self.start_axis
        if self._blocked(self.start, first, "source"):
            return None
        # Keep the hose in its actual guide below the docking tray.
        points = np.vstack((first, self.start + .04 * self.start_axis,
                            self.guide + [.026, -.029, -.053], self.guide))
        if self.clear(points):
            return np.vstack((self.start, points))
        path = self._search(first, self.guide)
        return None if path is None else np.vstack((self.start, path))

    def _templates(self, stem):
        above = self.guide + [-.018, .012, .065]
        highest = max(.705, self.guide[2] + .105, stem[2])
        middle = (self.guide + stem) / 2
        candidates = []
        if self.previous is not None:
            path = self.previous.copy()
            path[-1] = stem
            candidates.append(path)
            if len(path) > 3:
                adjusted = path.copy()
                adjusted[-2] += .46 * (stem - self.previous[-1])
                candidates.append(adjusted)
        candidates.extend((
            np.vstack((self.guide, stem)),
            np.vstack((self.guide, above, stem)),
            np.vstack((self.guide, above, [middle[0], middle[1], highest], stem)),
            np.vstack((self.guide, above, [stem[0], stem[1], highest + .05], stem)),
            np.vstack((self.guide, above, [middle[0], middle[1] - .10, highest + .025], stem)),
            np.vstack((self.guide, above, [middle[0], middle[1] + .10, highest + .025], stem)),
            np.vstack((self.guide, above, [middle[0] - .10, middle[1], highest + .025], stem)),
            np.vstack((self.guide, above, [middle[0] + .10, middle[1], highest + .025], stem)),
        ))
        return candidates

    def _rounded(self, points):
        if len(points) < 3:
            return points
        smooth = [points[0]]
        for index in range(1, len(points) - 1):
            vertex = points[index]
            left = points[index - 1] - vertex
            right = points[index + 1] - vertex
            left_length = np.linalg.norm(left)
            right_length = np.linalg.norm(right)
            before = min(.026, .23 * left_length)
            after = min(.026, .23 * right_length)
            u = vertex + left * before / max(left_length, 1e-9)
            v = vertex + right * after / max(right_length, 1e-9)
            steps = np.linspace(0., 1., 5)[:, None]
            smooth.extend((1. - steps)**2 * u + 2. * (1. - steps) * steps * vertex + steps**2 * v)
        smooth.append(points[-1])
        result = np.asarray(smooth)
        return result if self.clear(result) else points

    def plan(self, end, axis, *, search=True):
        if (self.trunk is None or self._blocked(self.trunk[0], self.trunk[1], "source")
                or not self.clear(self.trunk[1:])):
            self.trunk = self._fixed_trunk() if search else None
        if self.trunk is None:
            self.failure = "source"
            return None
        # Try shorter exposed ferrules when the live wrist is close to
        # the port. Only the terminal ferrule may touch its own fitting.
        for length in (.009, .006, .003):
            first = end + length * axis
            if not self._blocked(end, first, "tool"):
                break
        else:
            self.failure = "terminal"
            return None
        ends = []
        for lead in (.030, .016, length):
            stem = end + lead * axis
            if lead > length and self._blocked(first, stem):
                continue
            ends.append((stem, lead))
            for route in self._templates(stem):
                if self.clear(route):
                    return self._assemble(route, first, end, length, lead)
        if search:
            for stem, lead in ends:
                route = self._search(self.guide, stem)
                if route is not None:
                    return self._assemble(route, first, end, length, lead)
        self.failure = "span"
        return None

    def _assemble(self, route, first, end, length, lead):
        self.previous = route.copy()
        route = self._rounded(route)
        tail = [first, end] if lead > length else [end]
        self.failure = ""
        return np.vstack((self.trunk, route[1:], tail))


def _set_hose(curve, points):
    curve.GetCurveVertexCountsAttr().Set(Vt.IntArray([len(points)]))
    _write_points(curve, points)


def _write_points(curve, points):
    curve.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
    padding = _RADIUS
    curve.GetExtentAttr().Set([Gf.Vec3f(*map(float, points.min(axis=0) - padding)),
                               Gf.Vec3f(*map(float, points.max(axis=0) + padding))])


def author_parked_hose(stage):
    curve = UsdGeom.BasisCurves.Define(stage, HOSE)
    curve.GetPrim().SetDisplayName("水箱至喷头的供水软管")
    curve.CreateTypeAttr(UsdGeom.Tokens.linear)
    curve.CreateCurveVertexCountsAttr()
    curve.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    curve.CreateWidthsAttr([.008])
    curve.SetWidthsInterpolation(UsdGeom.Tokens.constant)
    curve.CreateDisplayColorAttr([Gf.Vec3f(.09, .22, .15)])
    source, source_axis = _port(stage, TANK + "/TankPort", CHASSIS)
    end, _ = _port(stage, TOOL + "/SprayPort", CHASSIS)
    _set_hose(curve, np.asarray([source, source + .014 * source_axis, end], dtype=np.float32))
    return curve


class SpraySystem:
    def __init__(self, stage, layer):
        self.stage = stage
        self.layer = layer
        self.start, self.start_axis = _port(stage, TANK + "/TankPort", CHASSIS)
        self.guide, _ = _port(stage, GUIDE, CHASSIS)
        from carb import Float3, log_warn
        from omni.physx import get_physx_scene_query_interface

        self.port, self.axis = _port(stage, TOOL + "/SprayPort", TOOL)
        self.active = False
        self.jet_range = _JET_RANGE
        self.half_width = .046
        self._query = get_physx_scene_query_interface()
        self._float3 = Float3
        self._log_warn = log_warn
        self._router = WaterLineRoute(self.start, self.start_axis, self.guide, TANK, TOOL, GUIDE)
        self._last_time = None
        self.route_updates = 0
        self.route_search_failures = 0
        self.last_failed_stage = ""
        self.route_queries = 0
        with Usd.EditContext(stage, layer):
            self.hose = UsdGeom.BasisCurves.Get(stage, HOSE)
            if not self.hose:
                self.hose = author_parked_hose(stage)
            # Bind once to the parked curve already present in the USD asset.
            self._home = np.array(self.hose.GetPointsAttr().Get(), dtype=float)
            if len(self._home) < 8 or np.linalg.norm(self._home[4] - self.guide) > .001:
                end, axis = _port(stage, TOOL + "/SprayPort", CHASSIS)
                self._home = np.vstack((self.start, self.start + .014 * self.start_axis,
                                        self.start + .040 * self.start_axis,
                                        self.guide + [.026, -.029, -.053],
                                        np.linspace(self.guide, end + .009 * axis, 13), end))
                self.hose.CreateTypeAttr(UsdGeom.Tokens.linear)
                _set_hose(self.hose, self._home.astype(np.float32))
                self.hose.GetVisibilityAttr().Set(UsdGeom.Tokens.invisible)
            self._last_points = self._home.copy()
            # A new ToolRack can share the cleaning layer with an earlier job.
            rest = self.hose.GetPrim().CreateAttribute("hose:restPoints", Sdf.ValueTypeNames.Point3fArray)
            if rest.HasAuthoredValueOpinion() and len(rest.Get()) == len(self._home):
                self._home = np.array(rest.Get(), dtype=float)
            else:
                rest.Set(Vt.Vec3fArray.FromNumpy(self._home.astype(np.float32)))
            self._known_route = self.hose.GetVisibilityAttr().Get() != UsdGeom.Tokens.invisible
            self.available = self.hose.GetPrim().CreateAttribute("hose:routeAvailable", Sdf.ValueTypeNames.Bool)
            self.available.Set(self._known_route)
            self.running = stage.GetPrimAtPath(TANK).CreateAttribute("spray:running", Sdf.ValueTypeNames.Bool)
            self.running.Set(False)
            self.jet = UsdGeom.Points.Define(stage, OUTLET + "/WaterFan")
            self.jet.GetPrim().SetDisplayName("扇形喷水")
            self.jet.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
            self.jet.CreateDisplayColorAttr([Gf.Vec3f(.34, .76, .95)])
            self.jet.CreateWidthsAttr([.0024])
            self.jet.SetWidthsInterpolation(UsdGeom.Tokens.constant)
            self.jet.CreateExtentAttr([Gf.Vec3f(-.050, -.010, 0.),
                                        Gf.Vec3f(.050, .010, _JET_RANGE + .004)])
            self._write_jet(0.)

    def set_running(self, enabled, *, basin=False):
        self.jet_range = BASIN_JET_RANGE if basin else _JET_RANGE
        self.half_width = BASIN_HALF_WIDTH if basin else .046
        self.active = enabled
        with Usd.EditContext(self.stage, self.layer), Sdf.ChangeBlock():
            self.jet.GetExtentAttr().Set([Gf.Vec3f(-.050, -.010, 0.),
                                          Gf.Vec3f(.050, .010, self.jet_range + .004)])
            if enabled:
                self._write_jet(0.)
            self.running.Set(enabled)
            self.jet.GetVisibilityAttr().Set(UsdGeom.Tokens.inherited if enabled else UsdGeom.Tokens.invisible)

    def _write_jet(self, time):
        axial = (_JET_PHASE + 9. * time) % 1.
        points = np.column_stack((self.half_width * axial * _JET_LATERAL, .007 * axial * _JET_DEPTH,
                                  self.jet_range * axial))
        self.jet.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))

    def update(self, tool_origin, tool_rotation, chassis, time):
        chassis_rotation = Rotation.from_quat(chassis[3:])
        to_chassis = chassis_rotation.inv()
        local_tool = to_chassis * tool_rotation
        end = to_chassis.apply(tool_origin - chassis[:3]) + local_tool.apply(self.port)
        axis = local_tool.apply(self.axis)
        dt = 1/60 if self._last_time is None or time < self._last_time else np.clip(time - self._last_time, 0., .045)
        self._last_time = time
        router = self._router
        router.reset_scene(self._query, self._float3, chassis[:3], chassis_rotation)
        points = router.deform(self._last_points, self._home, end, axis, dt)
        if points is None and router.failure != "terminal":
            route = router.plan(end, axis)
            if route is not None:
                points = router.fit_route(route, self._last_points)
                if points is None:
                    router.failure = "span"
        self.route_updates += 1
        self.route_queries += self._router.calls
        if points is None:
            self.route_search_failures += 1
            self.last_failed_stage = self._router.failure
        point_change = points is not None and (
            not self._known_route or np.max(np.abs(self._last_points - points)) > .00004
        )
        visible = points is not None
        if not point_change and visible == self._known_route and not self.active:
            return
        with Usd.EditContext(self.stage, self.layer), Sdf.ChangeBlock():
            if visible != self._known_route:
                # A candidate can clip while the measured fitting is too
                # close to a link. Publish only a complete clear connection.
                self.hose.GetVisibilityAttr().Set(
                    UsdGeom.Tokens.inherited if visible else UsdGeom.Tokens.invisible
                )
                self.available.Set(visible)
                self._known_route = visible
                if not visible:
                    self._log_warn(
                        "喷水软管找不到无碰撞路径，暂时隐藏管线 "
                        f"({self.last_failed_stage}: {self._router.last_obstacle})"
                    )
            if point_change:
                _write_points(self.hose, points.astype(np.float32))
                self._last_points = points
            if self.active:
                self._write_jet(time)
