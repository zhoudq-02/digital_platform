"""Follow the authored aisle and docking poses using the RANGER AIR steering modules."""
import math
from pathlib import Path
import runpy
import sys
from typing import NamedTuple

import numpy as np
import omni.kit.app
import omni.physics.tensors as tensors
import omni.timeline
import omni.usd
from pxr import UsdGeom


if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from rover_scan import GuardedDrive

STATIONS = {
    "Sorting": "分类桌",
    "Tea": "茶台",
    "Cleaning/Toilet": "马桶",
    "Cleaning/Vanity": "洗手台",
}
_swerve = runpy.run_path(str(Path(__file__).resolve().parents[1] / "mobile_manipulator/swerve.py"))
RESTROOM_TARGETS = "/World/CleaningTargets"
NAV = "/World/Navigation"
BASE = "/World/Robot/Base/chassis"
_speeds = runpy.run_path(str(Path(__file__).with_name("motion_speeds.py")))
speed_limit = _speeds["speed"]


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def heading_vector(angle):
    return np.array([math.cos(angle), math.sin(angle)])


def rounded_route(points, corner_trim):
    """Join the aisle segments with tangent-continuous quadratic bends."""
    samples = [points[0]]
    for before, point, after in zip(points, points[1:], points[2:]):
        incoming, outgoing = point - before, after - point
        into, out_of = np.linalg.norm(incoming), np.linalg.norm(outgoing)
        trim = min(corner_trim, .38 * into, .38 * out_of)
        enter = point - trim * incoming / into
        leave = point + trim * outgoing / out_of
        for t in np.linspace(0., 1., 9):
            samples.append((1 - t)**2 * enter + 2*t*(1 - t) * point + t*t * leave)
    return np.array([*samples, points[-1]])


class RestroomFixture(NamedTuple):
    label: str
    wing: str
    dock: np.ndarray
    heading: float
    approach: np.ndarray


def restroom_fixture(stage, marker, path):
    entry = stage.GetPrimAtPath(path)
    if not entry or str(entry.GetParent().GetParent().GetPath()) != RESTROOM_TARGETS:
        raise ValueError(f"无效的卫生间工位 {path}")
    wing = entry.GetParent().GetName()
    relationship = entry.GetRelationship("cleaning:target")
    targets = relationship.GetTargets() if relationship else []
    if wing not in ("Men", "Women") or len(targets) != 1:
        raise RuntimeError(f"卫生间工位缺少区域或设施关联 {path}")
    dock, heading = marker(targets[0].AppendChild("Dock"))
    approach, _ = marker(targets[0].AppendChild("Approach"))
    return RestroomFixture(entry.GetDisplayName() or str(path), wing, dock, heading, approach)


def restroom_route(stage, marker, target, previous, center, yaw):
    """Route through the two open doorways whenever the origin and target wings differ."""
    waiting, _ = marker(f"{NAV}/Waiting")
    legs = []
    if np.linalg.norm(center - waiting) < 0.20:
        # Waiting and AisleEntry are inside the men's wing in restroom.usda.
        origin_wing = "Men"
        start = waiting
        via = [marker(f"{NAV}/AisleEntry")[0]]
    else:
        if previous is None:
            registry = stage.GetPrimAtPath(RESTROOM_TARGETS)
            entries = (entry for wing in registry.GetChildren() for entry in wing.GetChildren()
                       if entry.GetRelationship("cleaning:target"))
            fixtures = (restroom_fixture(stage, marker, entry.GetPath()) for entry in entries)
            old = min(fixtures, key=lambda f: np.linalg.norm(center - f.dock))
        else:
            old = restroom_fixture(stage, marker, previous)
        offset = np.linalg.norm(center - old.dock)
        yaw_error = abs(wrap(old.heading - yaw))
        if offset > 0.14 or yaw_error > 0.22:
            raise RuntimeError(f"底盘偏离原停车位 {old.label} "
                               f"{offset * 100:.0f} 厘米、{math.degrees(yaw_error):.0f}°，请复位")
        # The robot keeps facing the fixture until the chassis is back in the open aisle.
        legs.append((old.approach, old.heading, True))
        origin_wing = old.wing
        start = old.approach
        via = []
    if origin_wing != target.wing:
        for wing, point in ((origin_wing, "DoorInside"), (origin_wing, "Lobby"),
                            (target.wing, "Lobby"), (target.wing, "DoorInside")):
            via.append(marker(f"{NAV}/{wing}{point}")[0])
    for position in via:
        delta = position - start
        if np.linalg.norm(delta) > 0.015:
            legs.append((position, math.atan2(delta[1], delta[0]), False))
        start = position
    # Reach the aisle-side approach facing the fixture before entering a stall or urinal bay.
    legs.append((target.approach, target.heading, False))
    legs.append((target.dock, target.heading, False))
    return legs


async def drive_to(destination, previous=None):
    """Drive continuously through the aisle and settle at the final dock."""
    destination = str(destination)
    public = destination.startswith(RESTROOM_TARGETS + "/")
    if not public and destination not in STATIONS:
        raise ValueError(f"未知工位 {destination}")
    app = omni.kit.app.get_app()
    timeline = omni.timeline.get_timeline_interface()
    context = omni.usd.get_context()
    stage = context.get_stage()
    if not stage or not timeline.is_playing():
        raise RuntimeError("请先启动场景的物理仿真")
    stage_id = context.get_stage_id()
    frames = UsdGeom.XformCache()

    def marker(path):
        prim = stage.GetPrimAtPath(path)
        if not prim:
            raise RuntimeError(f"场景缺少停车或进站点 {path}")
        frame = frames.GetLocalToWorldTransform(prim)
        front = frame.TransformDir((1, 0, 0))
        return np.array(frame.ExtractTranslation())[:2], math.atan2(front[1], front[0])

    def station(key, point):
        return marker(f"/World/Stations/{key}/{point}")

    fixture = restroom_fixture(stage, marker, destination) if public else None
    title = fixture.label if fixture else STATIONS[destination]
    physics = tensors.create_simulation_view("numpy", stage_id=stage_id)
    robot = physics.create_articulation_view(BASE)
    if robot.count != 1:
        raise RuntimeError("未找到移动底盘")
    chassis = stage.GetPrimAtPath(BASE)
    if public:
        entry = stage.GetPrimAtPath(destination)
        target = stage.GetPrimAtPath(entry.GetRelationship("cleaning:target").GetTargets()[0])
        fixtures = entry.GetRelationship("cleaning:fixture").GetTargets()
        # The worktop is shared across basins and lives outside each basin subtree.
        surfaces = target.GetRelationship("cleaning:surface")
        if surfaces:
            fixtures.extend(surfaces.GetTargets())
    else:
        fixtures = ["/World/Stations/" + destination]
    drive = GuardedDrive(_swerve["Swerve"](robot, chassis), stage, tuple(map(str, fixtures)))
    command = drive.command

    def pose():
        x, y, _, qx, qy, qz, qw = robot.get_root_transforms()[0]
        yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        return np.array([x, y]), yaw

    async def tick():
        while True:
            await app.next_update_async()
            if context.get_stage_id() != stage_id or timeline.is_stopped():
                raise InterruptedError("仿真已停止或场景已切换")
            if timeline.is_playing():
                return

    async def follow(position, heading, reverse=False):
        forward = heading_vector(heading)
        goal = position
        straight_exit = bool(fixture and reverse)
        sideways = np.array([-forward[1], forward[0]])
        travel_key = "reverse" if reverse else "forward"
        aligning = False
        started = last = timeline.get_current_time()
        elapsed = 0.0
        while elapsed < 50:
            center, yaw = pose()
            delta = goal - center
            distance = np.linalg.norm(delta)
            travel_limit = speed_limit(travel_key)
            aligning = not straight_exit and (aligning or distance < 0.009)
            if straight_exit:
                # Keep the nose facing the fixture until the robot crosses the approach plane.
                # A small lateral docking error should not make a reversing robot turn around.
                error = wrap(heading - yaw)
                offset = center - position
                if abs(np.dot(offset, sideways)) > 0.20 or abs(error) > 0.42:
                    raise RuntimeError("底盘偏离退站直线，请复位")
                remaining = np.dot(offset, forward)
                if remaining <= 0.009:
                    command(0, 0)
                    return
                turn_key = "turn"
                turn_limit = speed_limit(turn_key)
                # Ramp straight reverse exits from rest so the elevated payload stays settled.
                acceleration_limit = 0.45 * (timeline.get_current_time() - started)
                speed = min(travel_limit, 1.3 * remaining, acceleration_limit)
                command(-speed, np.clip(2.4 * error, -turn_limit, turn_limit))
            elif aligning:
                error = wrap(heading - yaw)
                if abs(error) < 0.007:
                    command(0, 0)
                    return
                turn_key = "align"
                turn_limit = speed_limit(turn_key)
                command(0, np.clip(2.3 * error, -turn_limit, turn_limit))
            else:
                # Face the bay before entry. Swerve can correct cross-track error
                # without sweeping the rear of the equipment cabinet sideways.
                error = wrap(heading - yaw)
                turn_key = "turn"
                turn_limit = speed_limit(turn_key)
                turn = np.clip(2.4 * error, -turn_limit, turn_limit)
                speed = min(travel_limit, 1.3 * distance, .85 * (timeline.get_current_time() - started))
                if abs(error) > .045:
                    speed = 0.
                travel = delta * (speed / distance)
                front = heading_vector(yaw)
                command(np.dot(front, travel), turn, np.dot([-front[1], front[0]], travel))
            await tick()
            now = timeline.get_current_time()
            # Allow a longer leg when the operator deliberately lowers a speed limit.
            budget_rate = min(1., turn_limit / _speeds["SPEEDS"][turn_key].default)
            if not aligning:
                budget_rate = min(budget_rate, travel_limit / _speeds["SPEEDS"][travel_key].default)
            if not drive.blocked:
                elapsed += max(0, now - last) * budget_rate
            last = now
        raise RuntimeError(f"前往{title}途中超时，请复位")

    async def follow_connection(legs):
        if legs[0][2]:
            # Back out of the bay before starting the forward route.
            await follow(*legs[0])
            legs = legs[1:]
        center, _ = pose()
        points = [center]
        route = legs[:-1] if fixture else legs
        for position, _, _ in route:
            if np.linalg.norm(position - points[-1]) > .015:
                points.append(position)
        if len(points) > 1:
            await track_aisle(rounded_route(points, .23 if fixture else .31))
        if fixture:
            # Finish the turn on the aisle side of the doorway.
            await follow(*legs[-2])
        # The final docking controller keeps the authored parking pose precise.
        await follow(*legs[-1])

    async def track_aisle(path):
        edges = np.diff(path, axis=0)
        lengths = np.linalg.norm(edges, axis=1)
        distances = np.r_[0., np.cumsum(lengths)]
        directions = np.arctan2(edges[:, 1], edges[:, 0])
        changes = np.diff(directions)
        bends = np.abs(np.arctan2(np.sin(changes), np.cos(changes)))
        curvature_ahead = bends / (.5 * (lengths[:-1] + lengths[1:]))
        bend_distances = distances[1:-1]
        progress = speed = elapsed = 0.
        last = timeline.get_current_time()
        while elapsed < 35. + distances[-1] / .20:
            center, yaw = pose()
            window = (distances[1:] >= progress) & (distances[:-1] <= progress + .65)
            along = np.sum((center - path[:-1]) * edges, axis=1) / lengths
            along = np.clip(along, np.clip(progress - distances[:-1], 0., lengths), lengths)
            lateral = path[:-1] + (along / lengths)[:, None] * edges - center
            nearest = np.argmin(np.where(window, np.sum(lateral**2, axis=1), np.inf))
            progress = distances[nearest] + along[nearest]
            remaining = distances[-1] - progress
            if remaining < .24 and np.linalg.norm(path[-1] - center) < .29:
                return

            lookahead = min(.39 if fixture else .48, .24 + .15 * speed)
            ahead = progress + lookahead
            target = np.array([np.interp(ahead, distances, path[:, axis]) for axis in (0, 1)])
            delta = target - center
            error = wrap(math.atan2(delta[1], delta[0]) - yaw)
            curve = 2. * math.sin(error) / max(.08, np.linalg.norm(delta))
            turn_limit = speed_limit("turn")
            cruise = speed_limit("forward")
            # Start slowing down before reaching a tight bend or the docking segment.
            upcoming = bend_distances >= progress - .05
            corner_speed = turn_limit / np.maximum(curvature_ahead[upcoming], .001)
            room = np.maximum(bend_distances[upcoming] - progress - .06, 0.)
            turn_speed = np.sqrt(corner_speed**2 + 1.7 * room)
            requested = min(cruise, turn_limit / max(.001, abs(curve)),
                            math.sqrt(.20**2 + 1.7 * remaining),
                            turn_speed.min(initial=cruise))
            if abs(error) > 1.05:
                requested = min(requested, .11)
                turn = np.clip(2.4 * error, -turn_limit, turn_limit)
            else:
                turn = None
            now = timeline.get_current_time()
            dt = max(now - last, 0.)
            speed = min(requested, speed + .85 * dt)
            if turn is None:
                turn = np.clip(speed * curve, -turn_limit, turn_limit)
            command(speed, turn)
            if drive.blocked:
                speed = 0.
            else:
                elapsed += dt * min(1., cruise / .32, turn_limit / .95)
            last = now
            await tick()
        raise RuntimeError(f"前往{title}的通道跟踪超时，请复位")

    center, yaw = pose()
    dock, dock_yaw = (fixture.dock, fixture.heading) if fixture else station(destination, "Dock")

    async def follow_hall():
        waiting, _ = marker("/World/Navigation/Waiting")
        if np.linalg.norm(center - waiting) < 0.20:
            aisle, _ = marker("/World/Navigation/AisleEntry")
            if destination == "Sorting":
                route = stage.GetPrimAtPath("/World/Navigation").GetRelationship("navigation:sortingRoute")
                markers = route.GetTargets() if route else []
                if len(markers) < 2 or str(markers[-1]) != "/World/Stations/Sorting/Dock":
                    raise RuntimeError("分类工位缺少进站路线")
                waypoints = [marker(path)[0] for path in markers[1:]]
            else:
                waypoints = [aisle, station(destination, "Approach")[0], dock]
            previous = waiting
        else:
            present = (key for key in STATIONS if stage.GetPrimAtPath(f"/World/Stations/{key}/Dock"))
            nearest = min(present, key=lambda key: np.linalg.norm(center - station(key, "Dock")[0]))
            old_dock, old_heading = station(nearest, "Dock")
            offset = np.linalg.norm(center - old_dock)
            yaw_error = abs(wrap(old_heading - yaw))
            if offset > 0.14 or yaw_error > 0.22:
                raise RuntimeError(f"底盘偏离{STATIONS[nearest]}停车位 "
                                   f"{offset * 100:.0f} 厘米、{math.degrees(yaw_error):.0f}°，请复位")
            previous, _ = station(nearest, "Approach")
            forward = heading_vector(dock_yaw)
            lateral = np.dot(center - dock, [-forward[1], forward[0]])
            if nearest == destination and yaw_error < .025 and abs(lateral) < .005:
                # Correct small longitudinal drift between picks without turning at the table.
                await follow(dock, dock_yaw, reverse=np.dot(center - dock, forward) > 0)
                return
            else:
                await follow(previous, old_heading, reverse=True)
                waypoints = [station(destination, "Approach")[0], dock]
        legs = []
        for number, position in enumerate(waypoints):
            leg = position - previous
            if np.linalg.norm(leg) > 0.015:
                heading = dock_yaw if number >= len(waypoints) - 2 else math.atan2(leg[1], leg[0])
                legs.append((position, heading, False))
            previous = position
        if legs:
            await follow_connection(legs)

    try:
        if np.linalg.norm(dock - center) < 0.045 and abs(wrap(dock_yaw - yaw)) < 0.05:
            return
        if fixture:
            await follow_connection(restroom_route(stage, marker, fixture, previous, center, yaw))
        else:
            await follow_hall()
        for _ in range(6):
            await tick()
        center, yaw = pose()
        error = np.linalg.norm(center - dock)
        if error > 0.045 or abs(wrap(dock_yaw - yaw)) > 0.06:
            raise RuntimeError(f"{title}停车误差超限，请复位")
    finally:
        if context.get_stage_id() == stage_id and timeline.is_playing():
            command(0, 0)
