"""Deform the corrugated hose between the chassis socket and the moving floor nozzle."""
import numpy as np
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation
from pxr import Gf, Usd, UsdGeom, UsdPhysics, Vt
from scipy.interpolate import CubicHermiteSpline

_CHASSIS = "/World/Robot/Base/chassis"
_VACUUM = "/World/Robot/DetachableTools/Vacuum"
_RACK_JOINT = "/World/Robot/ToolLatches/VacuumRack"
ASSEMBLY = _CHASSIS + "/VacuumAssembly"
HOSE = ASSEMBLY + "/ToolIntakeHose"
# A fixed elbow carries suction under the tray to the vertical deck fitting.
INLET = np.array([-.16905, -.21566, .494])
SOCKET = np.array([-.128, -.159, .565])
OUTGOING = np.array([0., 0., 1.])
# Ø32 mm at the ferrules, with room for the Ø34.8 mm corrugation crests.
RADIUS = .0176
_RINGS = 101
_SIDES = 12
_ANGLE = 2. * np.pi * np.arange(_SIDES) / _SIDES
_CORRUGATION = .0174 - .0007 * (1. - np.cos(np.pi * np.arange(_RINGS)))
# The smooth ferrules do not stretch with the corrugated middle.
_CORRUGATION[:4] = _CORRUGATION[-4:] = .016
_HEAD_LEAD = .035212
_HEAD_LEADS = (_HEAD_LEAD, .025, .014)
_FERRULE_LENGTH = .009
_RING_FRACTIONS = np.linspace(0., 1., _RINGS)
_PULL = _RING_FRACTIONS ** 2 * (3. - 2. * _RING_FRACTIONS)
_TAIL_RINGS = 5
_TAIL_FRACTIONS = np.linspace(1., 0., _TAIL_RINGS)
_TWIST_WEIGHT = np.clip(3. * _PULL - 2., 0., 1.) ** 2
_LEAD_WEIGHT = np.clip((_RING_FRACTIONS - .77) / .19, 0., 1.)
_LEAD_WEIGHT = _LEAD_WEIGHT ** 2 * (3. - 2. * _LEAD_WEIGHT)
_PAIR_START, _PAIR_END = np.triu_indices(_RINGS, k=1)
_BEND_RADIUS = 2.25 * RADIUS
_INDEX = np.arange(_RINGS * _SIDES).reshape(_RINGS, _SIDES)
_FACES = np.stack((_INDEX[:-1], np.roll(_INDEX[:-1], -1, axis=1),
                   np.roll(_INDEX[1:], -1, axis=1), _INDEX[1:]), axis=-1)
_COUNTS = Vt.IntArray([4] * ((_RINGS - 1) * _SIDES))
_INDICES = Vt.IntArray.FromNumpy(_FACES.astype(np.int32).ravel())


# Outboard guide offset, guide lift, nozzle-side X and Z offsets, short lead.
_ROUTES = (
    (0., 0., 0., 0., False),
    (0., 0., 0., -.034, True),
    (0., .105, 0., .032, True),
    (.095, .09, .085, .018, True),
    (-.125, .15, -.095, .032, True),
    (-.17, .26, 0., .065, True),
    (.17, .22, .09, .09, True),
    (.30, .26, .09, .015, True),
    (-.30, .23, -.09, .02, True),
    (0., .13, .125, -.035, True),
    (-.08, .13, -.13, -.03, True),
    (.09, .31, .125, .12, True),
    (.11, .22, .21, .028, True),
    (-.11, .32, -.21, .025, True),
)


def parked_endpoint(stage, *, locked=False):
    """Read the nozzle position and takeoff axis in the chassis frame."""
    nozzle = stage.GetPrimAtPath(_VACUUM + "/FloorNozzle")
    outlet = UsdGeom.Xformable(nozzle.GetChild("HosePort")).GetLocalTransformation()
    if locked:
        joint = UsdPhysics.Joint.Get(stage, _RACK_JOINT)
        frame0 = Gf.Matrix4d(Gf.Rotation(Gf.Quatd(joint.GetLocalRot0Attr().Get())),
                             Gf.Vec3d(joint.GetLocalPos0Attr().Get()))
        frame1 = Gf.Matrix4d(Gf.Rotation(Gf.Quatd(joint.GetLocalRot1Attr().Get())),
                             Gf.Vec3d(joint.GetLocalPos1Attr().Get()))
        nozzle_to_chassis = UsdGeom.Xformable(nozzle).GetLocalTransformation() * frame1.GetInverse() * frame0
    else:
        cache = UsdGeom.XformCache()
        chassis = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(_CHASSIS))
        nozzle_to_chassis = cache.GetLocalToWorldTransform(nozzle) * chassis.GetInverse()
    transform = outlet * nozzle_to_chassis
    port = np.asarray(transform.ExtractTranslation())
    axis = np.asarray(transform.TransformDir(Gf.Vec3d(0., 1., 0.)))
    return port, axis / np.linalg.norm(axis)


def spine(port, axis, parked_port, route=0, *, head_lead=_HEAD_LEAD):
    """Lead out of the sockets tangentially and keep slack on the rack side."""
    pull = min(1., np.linalg.norm(port - parked_port) / .36)
    exit_guide = SOCKET + .065 * OUTGOING
    elbow = np.array([-.116, -.160, .694]) + pull * np.array([.033, -.032, .033])
    bend = np.array([-.144, -.197, .750]) + pull * np.array([.067, -.181, .107])
    outboard, lift, forward, vertical, short = _ROUTES[route]
    bend[1] += outboard
    bend[2] += lift
    extra_lead = (.008 + .018 * pull) if short else (.015 + .038 * pull)
    lead = head_lead + extra_lead
    rise = pull * max(0., axis[2])
    approach = port + (lead + .021 + .025 * rise) * axis
    approach += [.059 - .032 * pull + forward, .005 - .023 * pull, vertical + .022 * rise]
    knots = np.array([SOCKET, exit_guide, elbow, bend, approach, port + lead * axis, port])
    return _sample_spine(knots, axis, head_lead=head_lead)


def parked_spine(port, axis):
    """Stow the hose inboard beside the forward edge of the vacuum saddle."""
    knots = np.array([SOCKET, SOCKET + .068 * OUTGOING, [-.127, -.165, .691],
                      [-.148, -.195, .745], [-.190, -.229, .763],
                      port + .043 * axis, port])
    return _sample_spine(knots, axis)


def _sample_spine(knots, axis, tangent=None, *, head_lead=_HEAD_LEAD):
    distances = np.linalg.norm(np.diff(knots, axis=0), axis=1)
    t = np.r_[0., np.cumsum(np.maximum(distances, .005))]
    if tangent is None:
        tangent = np.empty_like(knots)
        tangent[0] = OUTGOING
        tangent[1:-1] = (knots[2:] - knots[:-2]) / (t[2:] - t[:-2])[:, None]
    tangent[-2:] = -axis
    spline = CubicHermiteSpline(t, knots, tangent)
    dense = spline(np.linspace(0., t[-1], 256))
    arclength = np.r_[0., np.cumsum(np.linalg.norm(np.diff(dense, axis=0), axis=1))]
    length = arclength[-1]
    ferrule = min(_FERRULE_LENGTH, .10 * length)
    distances = np.r_[np.linspace(0., ferrule, 4, endpoint=False),
                      np.linspace(ferrule, length - head_lead, _RINGS - 8),
                      length - head_lead * _TAIL_FRACTIONS[1:]]
    samples = np.interp(distances, arclength, np.linspace(0., t[-1], 256))
    centers = spline(samples)
    directions = spline(samples, nu=1)
    directions /= np.maximum(np.linalg.norm(directions, axis=1)[:, None], 1e-9)
    return centers, directions


def _close_rings(centers, distances):
    # Adjacent rings naturally lie closer than a tube diameter. Only test
    # spans far enough apart along the hose to fold back into each other.
    separate = distances[_PAIR_END] - distances[_PAIR_START] > 4. * RADIUS
    return separate & (pdist(centers, "sqeuclidean") < (2. * RADIUS) ** 2)


def _shape(centers):
    steps = np.diff(centers, axis=0)
    lengths = np.linalg.norm(steps, axis=1)
    distances = np.r_[0., np.cumsum(lengths)]
    crossings = np.count_nonzero(_close_rings(centers, distances))
    directions = steps / np.maximum(lengths[:, None], 1e-9)
    chords = .5 * (lengths[:-1] + lengths[1:])
    turns = np.linalg.norm(np.diff(directions, axis=0), axis=1)
    tight_bends = np.maximum(0., _BEND_RADIUS * turns - chords).sum()
    return crossings, tight_bends, distances[-1]


def _free_window(ring):
    rings = np.arange(_RINGS)
    envelope = np.clip(np.minimum(rings - 3, _RINGS - _TAIL_RINGS - rings) / 5., 0., 1.)
    window = np.maximum(0., 1. - abs(rings - ring) / 17.) * envelope
    return (window ** 2 * (3. - 2. * window))[:, None]


def _section_frame(directions):
    normals = np.cross(directions, (1., 0., 0.))
    first = normals[0] / np.linalg.norm(normals[0])
    normals[0] = first
    for i in range(1, _RINGS):
        tangent = directions[i]
        radial = normals[i - 1] - tangent * np.dot(tangent, normals[i - 1])
        if np.linalg.norm(radial) < .01:
            radial = np.cross(tangent, (0., 0., 1.))
        normals[i] = radial / max(np.linalg.norm(radial), 1e-9)
    return normals, np.cross(directions, normals)


def hose_points(centers, directions):
    normals, second = _section_frame(directions)
    radials = normals[:, None, :] * np.cos(_ANGLE)[None, :, None]
    radials += second[:, None, :] * np.sin(_ANGLE)[None, :, None]
    points = centers[:, None, :] + _CORRUGATION[:, None, None] * radials
    return points.reshape(-1, 3).astype(np.float32)


def author_hose(stage):
    mesh = UsdGeom.Mesh.Define(stage, HOSE)
    mesh.GetPrim().SetDisplayName("后置进气管至集尘箱伸缩软管")
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateFaceVertexCountsAttr(_COUNTS)
    mesh.CreateFaceVertexIndicesAttr(_INDICES)
    mesh.CreateDisplayColorAttr([Gf.Vec3f(.064, .080, .085)])
    set_points(mesh, hose_points(*parked_spine(*parked_endpoint(stage))))


def set_points(mesh, points):
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
    mesh.GetExtentAttr().Set([Gf.Vec3f(*map(float, points.min(axis=0))), Gf.Vec3f(*map(float, points.max(axis=0)))])


class HoseSkin:
    """Bind a source tube mesh to the existing hose centerline."""

    def __init__(self, mesh):
        self.mesh = mesh
        prim = mesh.GetPrim()
        self.coords = prim.GetAttribute("hose:bindCoordinates").Get() if mesh else None
        if self.coords is None:
            return
        self.coords = np.asarray(self.coords)
        self.normals = np.asarray(prim.GetAttribute("hose:bindNormals").Get())
        rings = self.coords[:, 0] * (_RINGS - 1)
        self.left = np.minimum(rings.astype(int), _RINGS - 2)
        self.blend = (rings - self.left)[:, None]

    def _sample(self, values):
        return (1. - self.blend) * values[self.left] + self.blend * values[self.left + 1]

    def write(self, centers, directions):
        if self.coords is None:
            set_points(self.mesh, hose_points(centers, directions))
            return
        # The round nozzle fitting acts as a swivel. Keep the hose skin in a
        # parallel-transport frame so spinning the nozzle does not wind it up.
        radial, _ = _section_frame(directions)
        tangent = self._sample(directions)
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-9)
        radial = self._sample(radial)
        radial -= np.sum(radial * tangent, axis=1, keepdims=True) * tangent
        radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-9)
        sideways = np.cross(tangent, radial)
        points = self._sample(centers) + self.coords[:, 1:2] * radial + self.coords[:, 2:3] * sideways
        normals = self.normals[:, :1] * radial + self.normals[:, 1:2] * sideways + self.normals[:, 2:] * tangent
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
        set_points(self.mesh, points.astype(np.float32))
        self.mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals.astype(np.float32)))


class SuctionHose:
    def __init__(self, stage, layer):
        from omni.physx import get_physx_scene_query_interface

        self.stage = stage
        self.layer = layer
        self.mesh = UsdGeom.Mesh.Get(stage, HOSE)
        self.skin = HoseSkin(self.mesh)
        self.parked_port, self.live_axis = parked_endpoint(stage, locked=True)
        self.centers, _ = parked_spine(self.parked_port, self.live_axis)
        self.target = self.centers
        self.plan_end = self.parked_port
        self.plan_axis = self.live_axis
        self.plan_lead = _HEAD_LEAD
        self.query = get_physx_scene_query_interface()
        self.route = 0
        self.self_contacts = 0
        self.settled = True
        self.parked = True
        self.time = None

    def _blocked(self, point, ring):
        blocked = False

        def hit(report):
            nonlocal blocked
            path = str(report.collision)
            # Port overlap is intentional at the two seated endpoints.
            if ring < 8 and ("NozzleDock" in path or "IntakeLine" in path):
                return True
            if ring >= _RINGS - 8 and path.startswith("/World/Robot/DetachableTools/Vacuum/"):
                return True
            blocked = True
            return False

        import carb
        self.query.overlap_sphere(RADIUS + .001, carb.Float3(*map(float, point)), hit, False)
        return blocked

    def _contacts(self, centers, chassis_origin, chassis_rotation, limit):
        indices = np.arange(4, len(centers) - 4, 2)
        world_points = chassis_rotation.apply(centers[indices]) + chassis_origin
        contacts = []
        for ring, point in zip(indices, world_points):
            if self._blocked(point, ring):
                contacts.append(ring)
                if len(contacts) >= limit:
                    break
        return contacts

    def _clear_lead(self, end, axis, chassis_origin, chassis_rotation):
        terminal = chassis_rotation.apply(end) + chassis_origin
        direction = chassis_rotation.apply(axis)
        # Preserve a straight ferrule. The first corrugations can start
        # bending sooner when an arm link or wall is beside the connector.
        for lead in _HEAD_LEADS[:-1]:
            if not self._blocked(terminal + lead * direction, _RINGS - 1):
                return lead
        return _HEAD_LEADS[-1]

    def _bend_away(self, centers, contacts, chassis_origin, chassis_rotation):
        # Move a short section of hose while preserving both port directions.
        for _ in range(2):
            ring = contacts[len(contacts) // 2]
            window = _free_window(ring)
            best = centers
            initial = len(contacts)
            crossings, bend, _ = _shape(centers)
            for offset in ((0., -.021, .007), (0., -.035, 0.), (0., .022, .007),
                           (.023, 0., 0.), (-.026, 0., .008), (0., 0., .025),
                           (0., -.055, .018), (0., .055, .026), (0., 0., -.045),
                           (.065, .025, .045), (-.065, -.025, .045)):
                bent = centers + window * offset
                new_crossings, new_bend, _ = _shape(bent)
                if new_crossings > crossings or new_bend > bend + .02:
                    continue
                remaining = self._contacts(bent, chassis_origin, chassis_rotation, len(contacts))
                if len(remaining) < len(contacts):
                    best, contacts = bent, remaining
                if not contacts:
                    break
            if len(contacts) == initial:
                break
            centers = best
            if not contacts:
                break
        return centers, contacts

    def _open_fold(self, centers, contacts, shape, chassis_origin, chassis_rotation):
        crossings, bend, _ = shape
        distances = np.r_[0., np.cumsum(np.linalg.norm(np.diff(centers, axis=0), axis=1))]
        close = _close_rings(centers, distances)
        starts, ends = _PAIR_START[close], _PAIR_END[close]
        gaps = centers[starts] - centers[ends]
        sizes = np.linalg.norm(gaps, axis=1)
        closest = np.argmin(sizes)
        offset = gaps[closest] / max(sizes[closest], 1e-9)
        start = _free_window(starts[closest])
        end = _free_window(ends[closest])
        best = centers, contacts, shape
        for window in (start - end, start, -end):
            for step in (.012, .024, .043):
                opened = centers + window * (step * offset)
                score = _shape(opened)
                if score[0] >= best[2][0] or score[1] > bend + .025:
                    continue
                remaining = self._contacts(opened, chassis_origin, chassis_rotation, len(contacts) + 1)
                if len(remaining) <= len(contacts):
                    if score[0] == 0:
                        return opened, remaining, score
                    best = opened, remaining, score
        return best

    def _plan(self, end, axis, lead, chassis_origin, chassis_rotation, parked):
        if parked:
            self.route = 0
            return parked_spine(end, axis)[0]

        previous, _ = spine(end, axis, self.parked_port, self.route, head_lead=lead)
        old_crossings, old_bend, old_length = _shape(previous)
        old_contacts = None
        if not old_crossings and old_bend <= .025:
            old_contacts = self._contacts(previous, chassis_origin, chassis_rotation, _RINGS)
            if not old_contacts:
                return previous

        candidates = []
        for index in range(len(_ROUTES)):
            if index == self.route:
                centers = previous
                crossings, bend, length = old_crossings, old_bend, old_length
            else:
                centers, _ = spine(end, axis, self.parked_port, index, head_lead=lead)
                crossings, bend, length = _shape(centers)
            drift = np.linalg.norm(self.centers - centers, axis=1).max()
            # Favor the last clear route and a short broad curve. Switching
            # sides of the arm during motion can sweep the hose across a link.
            cost = bend + .12 * length + .15 * drift + .02 * (index != self.route)
            candidates.append(((crossings, cost), index, centers))
        best_score = (True, _RINGS, _RINGS * _RINGS)
        best_index = self.route
        best_path = self.centers
        best_contacts = list(range(_RINGS))
        for (crossings, _), index, path in sorted(candidates, key=lambda entry: entry[0]):
            score_prefix = crossings > 0
            if score_prefix > best_score[0]:
                break
            limit = len(best_contacts) + 1
            contacts = old_contacts if index == self.route and old_contacts is not None else (
                self._contacts(path, chassis_origin, chassis_rotation, limit)
            )
            score = (score_prefix, len(contacts), crossings)
            if score < best_score:
                best_index, best_path, best_contacts, best_score = index, path, contacts, score
            if not contacts and not crossings:
                break
        self.route = best_index
        if best_contacts:
            best_path, _ = self._bend_away(best_path, best_contacts, chassis_origin, chassis_rotation)
        return best_path

    def _seat_end(self, centers, end, axis, previous_axis, lead):
        """Follow the wrist at the tail and blend progressively into the free span."""
        anchored = centers + _PULL[:, None] * (end - centers[-1])
        turn = np.cross(previous_axis, axis)
        angle = np.arctan2(np.linalg.norm(turn), np.dot(previous_axis, axis))
        if abs(angle) > 1e-6 and np.linalg.norm(turn) > 1e-6:
            radials = centers - centers[-1]
            swivel = Rotation.from_rotvec(turn * angle / np.linalg.norm(turn))
            anchored += _TWIST_WEIGHT[:, None] * (swivel.apply(radials) - radials)
        old_lead = np.dot(centers[-_TAIL_RINGS] - centers[-1], previous_axis)
        anchored += _LEAD_WEIGHT[:, None] * (lead - old_lead) * axis
        anchored[-_TAIL_RINGS:] = end + lead * _TAIL_FRACTIONS[:, None] * axis
        return anchored

    def update(self, end, axis, chassis_origin, chassis_rotation, *, parked=False, time):
        if not self.mesh:
            return
        dt = 1. / 60. if self.time is None else np.clip(time - self.time, 0., .045)
        self.time = time
        lead = _HEAD_LEAD if parked else self._clear_lead(end, axis, chassis_origin, chassis_rotation)
        if (parked != self.parked or np.linalg.norm(end - self.plan_end) >= .004
                or np.linalg.norm(axis - self.plan_axis) >= .06 or lead != self.plan_lead):
            self.target = self._plan(end, axis, lead, chassis_origin, chassis_rotation, parked)
            self.plan_end, self.plan_axis, self.plan_lead = end, axis, lead
            self.parked = parked

        centers = self._seat_end(self.centers, end, axis, self.live_axis, lead)
        target = self._seat_end(self.target, end, axis, self.plan_axis, lead)
        before = self._contacts(centers, chassis_origin, chassis_rotation, _RINGS)
        if before:
            centers, before = self._bend_away(centers, before, chassis_origin, chassis_rotation)
        shape = _shape(centers)
        if shape[0]:
            centers, before, shape = self._open_fold(centers, before, shape, chassis_origin, chassis_rotation)
        crossings, bend, _ = shape
        _, target_bend, _ = _shape(target)

        delta = target - centers
        distance = np.linalg.norm(delta, axis=1).max()
        advance = min(1., 1.05 * dt / max(distance, 1e-9))
        if advance and distance > 1e-5:
            for fraction in (advance, .5 * advance, .25 * advance):
                blended = centers + fraction * delta
                next_crossings, next_bend, _ = _shape(blended)
                if next_crossings > crossings or next_bend > max(bend, target_bend) + .01:
                    continue
                hits = self._contacts(blended, chassis_origin, chassis_rotation, len(before) + 1)
                if len(hits) <= len(before):
                    centers = blended
                    crossings = next_crossings
                    break

        self.self_contacts = crossings
        self.settled = np.linalg.norm(target - centers, axis=1).max() < .001
        if np.max(np.abs(self.centers - centers)) < .00004 and np.linalg.norm(self.live_axis - axis) < .002:
            return
        tangents = np.gradient(centers, axis=0)
        tangents /= np.maximum(np.linalg.norm(tangents, axis=1)[:, None], 1e-9)
        tangents[0], tangents[-_TAIL_RINGS:] = OUTGOING, -axis
        with Usd.EditContext(self.stage, self.layer):
            self.skin.write(centers, tangents)
        self.centers = centers
        self.live_axis = axis
