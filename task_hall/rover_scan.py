"""Live collision-scene scans and swept-footprint speed limiting for the RANGER."""
from pathlib import Path
import math

import numpy as np

BASE = '/World/Robot/Base/chassis'
NAMES = ('Front', 'Rear', 'LeftFront', 'LeftRear', 'RightFront', 'RightRear')
PERIOD = .1


def beams(side):
    # Sparse outward hemisphere in the sensor's +Z frame. The denser central
    # layers cover legs, low obstacles and the worktop at docking distances.
    if side:
        horizontal, vertical = np.arange(-54, 55, 9), [-28, -12, 0, 12, 28]
    else:
        horizontal = np.arange(-87, 88, 3.)
        vertical = [-78, -62, -48, -36, -27, -20, -14, -8, -4, 0, 5, 12, 20, 30, 44, 60, 78]
    a, e = np.deg2rad(np.meshgrid(horizontal, vertical)).reshape(2, -1)
    return np.column_stack((np.sin(a)*np.cos(e), np.sin(e), np.cos(a)*np.cos(e)))


def sweep(points, footprint, vx, yaw, vy, dock_hits=None, movable=None):
    """Scale the whole twist, including yaw, to preserve the intended path."""
    speed = math.hypot(vx, vy) + .46 * abs(yaw)
    if speed < 1e-6 or not len(points):
        return 1.
    front, back, width, height = footprint
    # Evaluate future poses at ~25 mm corner travel intervals. Ignore a nearby
    # wall when travelling parallel or moving away from it.
    x, y, z = points.T
    reach = .24 + .28 * speed + speed**2 / 1.6
    active = (z > .035) & (z < height) & (abs(x) < back + reach) & (abs(y) < width + reach)
    x, y = x[active], y[active]
    if not len(x):
        return 1.

    def clearance(u, v):
        return np.maximum(np.maximum(u-front, -u-back), abs(v)-width)

    initial = clearance(x, y)
    # At the last few centimetres only the designated fixture may approach
    # closer. A person crossing in front of it still gets the normal margin.
    margin = .035 if dock_hits is None else np.where(dock_hits[active], .005, .035)
    if movable is not None:
        margin = np.where(movable[active], .18, margin)
    previous = initial
    last = 0.
    for travel in np.linspace(.005, reach, 2 + int(reach/.025)):
        dt = travel / speed
        c, s = math.cos(yaw*dt), math.sin(yaw*dt)
        if abs(yaw) < 1e-6:
            dx, dy = vx*dt, vy*dt
        else:
            dx, dy = (vx*s - vy*(1-c))/yaw, (vy*s + vx*(1-c))/yaw
        gap = clearance(c*(x-dx) + s*(y-dy), c*(y-dy) - s*(x-dx))
        entering = (gap < margin) & (gap < initial - .0001)
        if entering.any():
            fraction = ((previous-margin) / np.maximum(previous-gap, 1e-8))[entering]
            free = last + max(0., fraction.min()) * (travel-last)
            if free < .002:
                return 0.
            # Reserve one scan plus actuation latency and ramp down on approach.
            return min(1., free / (.18*speed + speed**2/1.6 + .012))
        previous, last = gap, travel
    return 1.


class Scanner:
    def __init__(self, stage):
        from omni.physx import get_physx_scene_query_interface
        from pxr import UsdGeom

        self.stage = stage
        self.cast = get_physx_scene_query_interface().raycast_closest
        chassis = stage.GetPrimAtPath(BASE)
        cleaner = bool(chassis.GetChild('EquipmentCabinet'))
        self.footprint = (.280, .360, .289, 1.15) if cleaner else (.280, .322, .250, .90)
        self.radius = chassis.GetAttribute("mobile:wheelRadius").Get()
        self.wheel_ids = None
        self.heads = []
        cache = UsdGeom.XformCache()
        for i, name in enumerate(NAMES):
            head = chassis.GetChild('Perception').GetChild(name)
            if not head:
                raise RuntimeError(f'缺少车载传感器 {name}')
            frame = np.array(cache.ComputeRelativeTransform(head, chassis)[0])
            self.heads.append((frame[3, :3], beams(i >= 2) @ frame[:3, :3], 1.5 if i >= 2 else 12.))
        self.last = -math.inf
        self.release = -math.inf
        self.world = np.empty((0, 3))
        self.factor = 1.
        self.nearest = np.full(6, np.inf)
        self.velocity = None

    def sample(self, robot, now):
        from scipy.spatial.transform import Rotation

        pose = robot.get_root_transforms()[0]
        position = pose[:3]
        rotation = Rotation.from_quat(pose[3:]).as_matrix()
        if now < self.last:
            self.last = self.release = -math.inf
            self.velocity = None
        if now - self.last >= PERIOD - 1e-6:
            velocity = robot.get_root_velocities()[0].copy()
            accel = np.zeros(3) if self.velocity is None else (velocity[:3]-self.velocity[:3])/(now-self.last)
            self.imu = np.r_[rotation.T @ (accel + [0, 0, 9.81]), rotation.T @ velocity[3:]]
            self.velocity = velocity
            if self.wheel_ids is None:
                names = list(robot.shared_metatype.dof_names)
                wheels = ("front_left", "front_right", "rear_left", "rear_right")
                self.wheel_ids = [[names.index(f"{d}_{w}_joint") for w in wheels]
                                  for d in ("drive", "steer")]
            drive, steer = self.wheel_ids
            speeds = robot.get_dof_velocities()[0, drive] * self.radius
            angles = robot.get_dof_positions()[0, steer]
            self.odometry = np.array([speeds @ np.cos(angles), speeds @ np.sin(angles)]) / 4
            cloud = []
            self.paths = []
            bodies = []
            self.nearest.fill(np.inf)
            for i, (mount, directions, limit) in enumerate(self.heads):
                rays = directions @ rotation.T
                # Start just outside the optical surface. PhysX returns a
                # zero-distance self-hit when casting from inside a solid dome.
                offset = .024 if i < 2 else .001
                origins = (position + rotation @ mount + offset*rays).tolist()
                for origin, direction in zip(origins, rays.tolist()):
                    hit = self.cast(origin, direction, limit - offset)
                    if not hit['hit'] or hit['collision'].startswith('/World/Robot/'):
                        continue
                    point = hit['position']
                    cloud.append(tuple(point))
                    self.paths.append(hit["collision"])
                    bodies.append(hit["rigidBody"])
                    if point[2] - position[2] > .035:
                        self.nearest[i] = min(self.nearest[i], hit['distance'] + offset)
            # Classify only measured returns. Moving/kinematic actors get
            # more space than static partitions, including at a dock.
            from pxr import UsdPhysics
            movable = {}
            for path in set(bodies):
                prim = self.stage.GetPrimAtPath(path) if path else None
                movable[path] = bool(prim and prim.HasAPI(UsdPhysics.RigidBodyAPI))
            self.movable = np.fromiter((movable[b] for b in bodies), dtype=bool)
            self.world = np.array(cloud, dtype=np.float32).reshape(-1, 3)
            self.last = now
        # Reproject the previous scan using the measured body motion between frames.
        return (self.world - position) @ rotation

    def limit(self, robot, now, vx, yaw, vy, fixture=None):
        points = self.sample(robot, now)
        targets = None
        if fixture and 0 < vx < .12 and abs(vy) < .02 and abs(yaw) < .06:
            prefixes = tuple(path + "/" for path in fixture)
            targets = np.fromiter((p in fixture or p.startswith(prefixes) for p in self.paths), dtype=bool)
        factor = sweep(points, self.footprint, vx, yaw, vy, targets, self.movable)
        if factor == 0.:
            self.release = now + .25
        self.factor = 0. if now < self.release else factor
        return self.factor

    def save(self, filename):
        if not len(self.world):
            raise ValueError('等待有效点云')
        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        header = (f'ply\nformat ascii 1.0\ncomment world coordinates in metres\nelement vertex {len(self.world)}\n'
                  'property float x\nproperty float y\nproperty float z\nend_header')
        np.savetxt(path, self.world, fmt='%.5f', header=header, comments='')


_current = None


def scanner(stage):
    global _current
    if _current is None or _current.stage != stage:
        _current = Scanner(stage)
    return _current


def reset():
    global _current
    _current = None


class GuardedDrive:
    """Apply the same range guard to route following, jogs and waypoint replay."""
    def __init__(self, wheels, stage, fixture=None):
        import omni.timeline

        self.wheels = wheels
        self.fixture = fixture
        self.scan = scanner(stage)
        self.clock = omni.timeline.get_timeline_interface()
        self.blocked = False
        self.waiting = self.clear_since = None

    def command(self, vx, yaw, vy=0.):
        if not (vx or vy or yaw):
            self.scan.factor = 1.
            self.wheels.command(0., 0.)
            return
        now = self.clock.get_current_time()
        try:
            scale = self.scan.limit(self.wheels.robot, now, vx, yaw, vy, self.fixture)
            self.blocked = scale == 0.
            if scale < .05:
                self.clear_since = None
                if self.waiting is None:
                    self.waiting = now
                if now-self.waiting > 30:
                    raise RuntimeError('雷达检测到路线持续受阻，底盘已停车，请检查通道')
            elif self.waiting is not None:
                # Brief returns above the threshold at a stop must not reset
                # the timeout while the vehicle is still blocked.
                if self.clear_since is None:
                    self.clear_since = now
                elif now - self.clear_since > 1.:
                    self.waiting = self.clear_since = None
            self.wheels.command(vx*scale, yaw*scale, vy*scale)
        except Exception:
            self.wheels.command(0., 0.)
            raise
