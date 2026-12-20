"""Sample collision-free workpiece starts in the marked picking area of the sorting station."""
from pathlib import Path
import random
import runpy

from pxr import Gf, Sdf, Usd, UsdGeom

STATION = "/World/Stations/Sorting"
CLASSES = runpy.run_path(str(Path(__file__).with_name("sorting_classes.py")))["CLASSES"]
# Clearance for open AG-105 fingers and a separate silhouette in the wrist depth image.
MIN_SPACING = .115


def area_bounds(stage):
    station = stage.GetPrimAtPath(STATION)
    mat = station.GetChild("PickArea").GetChild("Mat")
    bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default"]).ComputeRelativeBound(mat, station)
    box = bounds.ComputeAlignedRange()
    return box.GetMin(), box.GetMax()


def sample_layout(stage, rng=None):
    rng = rng if rng is not None else random.SystemRandom()
    low, high = area_bounds(stage)
    group = stage.GetPrimAtPath(STATION + "/Workpieces")
    table = stage.GetPrimAtPath(STATION + "/Table/Top/WearLayer")
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
    top = cache.ComputeRelativeBound(table, group.GetParent()).ComputeAlignedRange().max[2]
    limits = {}
    for _, name in CLASSES.values():
        body = group.GetChild(name)
        shape = cache.ComputeRelativeBound(body, body).ComputeAlignedRange()
        collider = cache.ComputeRelativeBound(body.GetChild("Collider"), body).ComputeAlignedRange()
        # Body starts upright in the workpiece group's station-aligned local frame.
        limits[name] = (low[0] - shape.min[0] + .014, high[0] - shape.max[0] - .014,
                        low[1] - shape.min[1] + .014, high[1] - shape.max[1] - .014,
                        top - collider.min[2] + .0004)
    names = list(limits)
    for _ in range(30):
        rng.shuffle(names)
        points = {}
        for name in names:
            x0, x1, y0, y1, z = limits[name]
            if x0 > x1 or y0 > y1:
                raise RuntimeError("抓取区过小，无法摆下全部物品")
            for _ in range(120):
                x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
                if all((x - p[0])**2 + (y - p[1])**2 >= MIN_SPACING**2 for p in points.values()):
                    points[name] = (x, y, z)
                    break
            else:
                break
        if len(points) == len(names):
            return points
    raise RuntimeError("抓取区内没有为五件物品找到足够间距")


def place_layout(stage, points, physics=None):
    group = stage.GetPrimAtPath(STATION + "/Workpieces")
    bodies = {str(group.GetChild(name).GetPath()): Gf.Vec3d(*pos) for name, pos in points.items()}
    # Use a private session sublayer for the stopped preview. PhysX publishes live
    # poses to the root layer, so the preview must be removed before live updates.
    session = stage.GetSessionLayer()
    preview = next((layer for layer in stage.GetLayerStack()
                    if layer.anonymous and layer.GetDisplayName() == "sorting-starts.usda"
                    and layer.identifier in session.subLayerPaths), None)
    if physics is None:
        if preview is None:
            preview = Sdf.Layer.CreateAnonymous("sorting-starts.usda")
            session.subLayerPaths.insert(0, preview.identifier)
        attrs = [(stage.GetPrimAtPath(path).GetAttribute("xformOp:translate"), pos)
                 for path, pos in bodies.items()]
        with Usd.EditContext(stage, preview), Sdf.ChangeBlock():
            for attr, pos in attrs:
                attr.Set(pos)
        return

    import numpy as np

    view = physics.create_rigid_body_view(str(group.GetPath()) + "/*")
    paths = list(view.prim_paths)
    if not bodies.keys() <= set(paths):
        raise RuntimeError("物理仿真中未找到五类工件")
    indices = np.asarray([i for i, path in enumerate(paths) if path in bodies], dtype=np.uint32)
    frame = UsdGeom.XformCache().GetLocalToWorldTransform(group)
    quat = frame.ExtractRotationQuat().GetNormalized()
    poses = view.get_transforms().copy()
    velocities = view.get_velocities().copy()
    for i in indices:
        poses[i, :3] = frame.Transform(bodies[paths[i]])
        poses[i, 3:] = (*quat.GetImaginary(), quat.GetReal())
    velocities[indices] = 0
    if preview is not None:
        session.subLayerPaths.remove(preview.identifier)
    view.set_transforms(poses, indices)
    view.set_velocities(velocities, indices)
