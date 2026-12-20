"""Rebuild the RANGER tool bay and its parked hose with Isaac's USD Python."""

from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.interpolate import CubicHermiteSpline

import restroom_hose as hose
import restroom_spray as water

HERE = Path(__file__).resolve().parent
BASE = "/World/Robot/Base/chassis"
CAB = BASE + "/EquipmentCabinet"
RACK = BASE + "/CleaningToolRack"
LOOKS = BASE + "/CleaningToolPedestal/Looks/"
BAY = RACK + "/RecessedTray"


def geometry(prim, vertices, faces):
    mesh = UsdGeom.Mesh(prim)
    vertices = np.asarray(vertices, dtype=np.float32)
    mesh.CreatePointsAttr().Set(Vt.Vec3fArray.FromNumpy(vertices))
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([int(i) for face in faces for i in face])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr([Gf.Vec3f(*map(float, v)) for v in (vertices.min(0), vertices.max(0))])


def surface(prim):
    vertices = np.asarray(prim.GetAttribute("points").Get())
    indices = np.asarray(prim.GetAttribute("faceVertexIndices").Get())
    counts = np.asarray(prim.GetAttribute("faceVertexCounts").Get())
    return vertices, np.split(indices, np.cumsum(counts)[:-1])


def shoulder(points):
    # Move the descending edge forward to enclose the parked nozzle. Fade
    # into the original skin below the tray and keep the rear rim height.
    x, y, z = points.T
    stations = [-0.244, -0.228, -0.206, -0.176, -0.153, -0.133, -0.111, -0.088, -0.061, -0.045, -0.030, 0.0]
    old = [
        0.670,
        0.663774,
        0.654642,
        0.634412,
        0.61110,
        0.58510,
        0.569852,
        0.560426,
        0.550418,
        0.548091,
        0.545909,
        0.543,
    ]
    new = [0.670, 0.670, 0.670, 0.670, 0.670, 0.668, 0.662, 0.645, 0.593, 0.560, 0.547, 0.543]
    top = np.interp(x, stations, old)
    weight = np.clip((z - 0.506) / (top - 0.506), 0, 1)
    result = points.copy()
    result[:, 2] += (np.abs(y) > 0.32) * weight * (np.interp(x, stations, new) - top)
    return result


def close_shoulder(stage):
    # Restore the uninterrupted shoulder with the matching opposite contour.
    # Work in the cabinet's original mesh coordinates, before chassis scaling.
    shell = stage.GetPrimAtPath(CAB + "/ContinuousShell")
    vertices, faces = surface(shell)
    x, y, z = vertices.T
    band = (x >= -0.2761) & (x <= -0.1329) & (z >= 0.4569)
    port, solid = band & (y < -0.328), band & (y > 0.328)
    keep = [f for f in faces if not port[f].all()]
    patch = [f for f in faces if solid[f].all()]
    if not patch or len(keep) == len(faces):
        raise ValueError("Cannot identify the cabinet shoulder")
    output = list(vertices)
    normals = list(np.asarray(shell.GetAttribute("normals").Get()))
    lookup = {tuple(v): i for i, v in enumerate(vertices)}
    for face in patch:
        reflected = []
        for i in reversed(face):
            v = vertices[i].copy()
            v[1] *= -1
            if tuple(v) not in lookup:
                lookup[tuple(v)] = len(output)
                output.append(v)
                normals.append(None)
            normals[lookup[tuple(v)]] = normals[i] * [1, -1, 1]
            reflected.append(lookup[tuple(v)])
        keep.append(reflected)
    used = np.unique(np.concatenate(keep))
    original = np.asarray(output)[used]
    moved = shoulder(original)
    faces = [np.searchsorted(used, f) for f in keep]
    geometry(shell, moved, faces)
    # Keep the side highlights continuous across unequally spaced shoulder
    # sections. The outer lip shares its vertex normals with the long side.
    normal = np.asarray(normals)[used]
    x, y, z = moved.T
    region = (x > -0.27) & (x < 0) & (np.abs(y) > 0.328) & (z > 0.505)
    profile = np.unique(x[region])
    heights = np.array([z[region & (x == t)].max() for t in profile])
    slopes = np.gradient(heights, profile)
    for t, h, slope in zip(profile, heights, slopes):
        top = region & (x == t) & (z == h)
        crown = np.array([-slope, 0.0, 1.0])
        crown /= np.linalg.norm(crown)
        normal[top] = crown
        outer = top & (np.abs(y) > 0.345)
        normal[outer] *= 0.085
        normal[outer, 1] = np.sign(y[outer]) * np.sqrt(1 - 0.085**2)
    shell.GetAttribute("normals").Set(Vt.Vec3fArray.FromNumpy(normal.astype(np.float32)))

    # Replace the opening's compound collision shapes with mirrored convex hulls.
    shapes = stage.GetPrimAtPath(CAB + "/ContinuousShellColliders")
    for part in list(shapes.GetChildren()):
        vertices, faces = surface(part)
        x, y, z = vertices.T
        adjusted = shoulder(vertices)
        if np.any(vertices != adjusted):
            geometry(part, adjusted, faces)
        if x.min() < -0.2631 or x.max() > -0.1329 or z.max() < 0.457:
            continue
        if y.max() < -0.328:
            part.SetActive(False)
        elif y.min() > 0.328:
            path = shapes.GetPath().AppendChild("Right" + part.GetName())
            hull = UsdGeom.Mesh.Define(stage, path).GetPrim()
            geometry(hull, adjusted * [1, -1, 1], [f[::-1] for f in faces])
            UsdGeom.Imageable(hull).CreatePurposeAttr("guide")
            collision(hull)


def collision(prim):
    UsdPhysics.CollisionAPI.Apply(prim)
    if prim.IsA(UsdGeom.Mesh):
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
    prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float, custom=False).Set(0.001)


def finish(prim, material, solid=True):
    mat = UsdShade.Material.Get(prim.GetStage(), LOOKS + material)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)
    if solid:
        collision(prim)


def tray(stage):
    # Layout in millimetres relative to the robot. Only the rear corners wrap
    # around the radiused tail. Keep all three physical exchange frames unchanged.
    frame = UsdGeom.Xform.Define(stage, BAY)
    frame.GetPrim().SetDisplayName("内嵌式圆角工具托盘")
    rack = stage.GetPrimAtPath(RACK)
    root = stage.GetPrimAtPath("/World/Robot")
    origin = UsdGeom.XformCache().ComputeRelativeTransform(rack, root)[0].ExtractTranslation()
    frame.AddTranslateOp().Set(-origin)

    def panel(name, back, front, half, radius, low, high, material):
        arc = np.linspace(0, np.pi / 2, 13)
        corner = np.column_stack((back + radius * (1 - np.sin(arc)), half - radius * (1 - np.cos(arc))))
        outline = np.vstack(([front, -half], [front, half], corner, corner[::-1] * [1, -1]))
        n = len(outline)
        vertices = [(x, y, z) for z in (low, high) for x, y in outline]
        faces = [range(n - 1, -1, -1), range(n, 2 * n)]
        for i in range(n):
            j = (i + 1) % n
            faces.append((i, j, j + n, i + n))
        mesh = UsdGeom.Mesh.Define(stage, BAY + "/" + name).GetPrim()
        geometry(mesh, np.asarray(vertices) * 0.001, faces)
        finish(mesh, material)

    def rib(name, x0, x1, y0, y1, low=544.5, high=562.5):
        cube = UsdGeom.Cube.Define(stage, BAY + "/" + name)
        cube.CreateSizeAttr(1)
        cube.AddTranslateOp().Set(Gf.Vec3d(x0 + x1, y0 + y1, low + high) * 0.0005)
        cube.AddScaleOp().Set(Gf.Vec3f(x1 - x0, y1 - y0, high - low) * 0.001)
        finish(cube.GetPrim(), "BrushedAluminum")

    panel("Pan", -337, -152, 264, 54, 562.5, 568.5, "CastAluminum")
    panel("Mat", -335, -154, 262, 52, 568.5, 570.5, "ShelfLiner")
    rib("RearRail", -327, -307, -212, 212)
    rib("FrontRail", -174, -152, -209, 209)
    rib("LeftBearer", -307, -174, 183, 203)
    rib("RightBearer", -307, -174, -203, -183)
    # The front return supports the brush bins and leaves two passages only
    # for the suction elbow and the narrow water supply guide.
    rib("MagazineSupport", -152, -104, -57, 261, 562.5, 570.5)
    rib("PortDivider", -152, -104, -134, -96, 562.5, 570.5)
    rib("OuterReturn", -152, -104, -261, -184, 562.5, 570.5)
    # Countersunk heads sit over the two cross rails, below the brush head.
    for i, (x, y) in enumerate([(-317, -202), (-317, 133), (-163, -196), (-163, 121)]):
        screw = UsdGeom.Cylinder.Define(stage, BAY + "/Fastener" + str(i))
        screw.CreateRadiusAttr(0.005)
        screw.CreateHeightAttr(0.001)
        screw.AddTranslateOp().Set(Gf.Vec3d(x, y, 571) * 0.001)
        finish(screw.GetPrim(), "StainlessSteel", False)


def duct(stage):
    # Under-tray return elbow. The flexible section starts above the deck.
    path = BASE + "/VacuumAssembly/NozzleDockReturn"
    pivot = np.array(
        [
            hose.INLET,
            [-0.163, -0.242, 0.494],
            [-0.135, -0.243, 0.500],
            [-0.128, -0.208, 0.511],
            [-0.128, -0.167, 0.528],
            hose.SOCKET,
        ]
    )
    t = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pivot, axis=0), axis=1))]
    tangent = np.gradient(pivot, t, axis=0)
    tangent[0], tangent[-1] = [0.0, -1.0, 0.0], hose.OUTGOING
    line = CubicHermiteSpline(t, pivot, tangent)
    at = np.linspace(0, t[-1], hose._RINGS)
    centers, tangent = line(at), line(at, nu=1)
    tangent /= np.linalg.norm(tangent, axis=1)[:, None]
    u, v = hose._section_frame(tangent)
    sides = 24
    angles = np.arange(sides) * (2 * np.pi / sides)
    vertices = centers[:, None, :] + 0.015 * (
        u[:, None, :] * np.cos(angles)[:, None] + v[:, None, :] * np.sin(angles)[:, None]
    )
    faces = []
    for i in range(len(centers) - 1):
        for j in range(sides):
            a, b = i * sides + j, i * sides + (j + 1) % sides
            faces.append((a, b, b + sides, a + sides))
    pipe = UsdGeom.Mesh.Define(stage, path).GetPrim()
    geometry(pipe, vertices.reshape(-1, 3), faces)
    finish(pipe, "ShelfLiner", False)
    collar = UsdGeom.Cylinder.Define(stage, path + "/Seal")
    collar.CreateRadiusAttr(0.021)
    collar.CreateHeightAttr(0.010)
    collar.AddTranslateOp().Set(Gf.Vec3d(*hose.SOCKET) - Gf.Vec3d(0, 0, 0.005))
    finish(collar.GetPrim(), "BrushedAluminum")


def build():
    stage = Usd.Stage.Open(str(HERE / "restroom.usda"))
    root = stage.GetRootLayer()
    # Read from the source geometry even when rebuilding an existing overlay.
    root.subLayerPaths = [p for p in root.subLayerPaths if not p.endswith("ranger_tool_bay.usdc")]
    stage.SetEditTarget(stage.GetSessionLayer())
    close_shoulder(stage)
    tray(stage)
    duct(stage)
    stage.GetSessionLayer().Export(str(HERE / "assets/ranger_tool_bay.usdc"))

    lines = Sdf.Layer.CreateAnonymous()
    stage.GetSessionLayer().subLayerPaths = [lines.identifier]
    stage.SetEditTarget(lines)
    skin = hose.HoseSkin(UsdGeom.Mesh.Get(stage, hose.HOSE))
    skin.write(*hose.parked_spine(*hose.parked_endpoint(stage, locked=True)))
    curve = UsdGeom.BasisCurves.Get(stage, water.HOSE)
    points = np.array(curve.GetPointsAttr().Get())
    points[4], _ = water._port(stage, water.GUIDE, water.CHASSIS)
    water._set_hose(curve, points)
    lines.Export(str(HERE / "assets/ranger_hose.usdc"))


if __name__ == "__main__":
    build()
