"""Build a standalone USD wrist attachment from the selected workbench model, offline."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, Vt
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
OPTICAL_TO_USD = np.diag([1., -1., -1.])
PARTS = (
    ("body", "Housing", (.14, .15, .16)),
    ("front_window", "FrontWindow", (.08, .09, .11)),
    ("rgb_lens", "RGBLens", (.19, .32, .40)),
)
STL = np.dtype([("n", "<f4", 3), ("p", "<f4", (3, 3)), ("attr", "<u2")])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def put(prim, name, kind, value):
    prim.CreateAttribute("calibration:" + name, kind, custom=True).Set(value)


def pose(shape, position, axes):
    shape.AddTranslateOp().Set(Gf.Vec3d(*position))
    x, y, z, w = Rotation.from_matrix(axes).as_quat()
    shape.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(w, x, y, z))


def plate(stage, path, center, axes, dimensions, hidden=False):
    box = UsdGeom.Cube.Define(stage, path)
    box.CreateSizeAttr(1.)
    pose(box, center, axes)
    box.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*dimensions))
    UsdPhysics.CollisionAPI.Apply(box.GetPrim()).CreateCollisionEnabledAttr(True)
    if hidden:
        box.MakeInvisible()
    else:
        box.CreateDisplayColorAttr([(0.10, 0.11, 0.13)])


def mesh(stage, camera, path, name, color, origin, guard, half):
    data = np.fromfile(path, dtype=STL, offset=84)
    if not len(data) or path.stat().st_size != 84 + 50 * len(data):
        raise ValueError(f"Invalid binary STL: {path}")
    # CAD has its origin on the case face, with X and Y reversed in RGB coordinates.
    optical = data["p"].reshape(-1, 3) * [-1., -1., 1.] + origin
    if not np.isfinite(optical).all() or (np.abs(optical - guard) > half + 1e-5).any():
        raise ValueError(f"CAD outside wrist collision envelope: {path}")
    points, indices = np.unique((optical @ OPTICAL_TO_USD * .001).astype('f'), axis=0, return_inverse=True)
    part = UsdGeom.Mesh.Define(stage, camera.GetPath().AppendChild(name))
    part.CreateSubdivisionSchemeAttr("none")
    part.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
    part.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(data), 3, dtype='i')))
    part.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(indices.ravel().astype('i')))
    part.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(part.GetPointsAttr().Get()))
    part.CreateDisplayColorAttr([color])
    put(part.GetPrim(), "meshSha256", Sdf.ValueTypeNames.String, sha(path))


def check_scenes(cal, K, guard, half, model):
    expected = cal.transform_mm.copy()
    expected[:3, 3] *= .001
    for scene in (HERE / "inspection.usda", HERE.parent / "task_hall/three_zones.usda",
                  HERE.parent / "task_hall/restroom.usda"):
        stage = Usd.Stage.Open(str(scene))
        cache = UsdGeom.XformCache()
        arm = stage.GetPrimAtPath("/World/Robot/Arm")
        grip = arm.GetChild("gripper_base_link")
        cam = grip.GetChild("SortingRGBD")
        def world(prim):
            return np.asarray(cache.GetLocalToWorldTransform(prim)).T
        actual = np.linalg.solve(world(arm.GetChild("Link6")), world(cam)) @ np.diag([1, -1, -1, 1])
        np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=0)
        if cam.GetAttribute("calibration:sourceSha256").Get() != sha(cal.path):
            raise ValueError(f"{scene}: stale hand-eye metadata")
        w, h = cam.GetAttribute("calibration:imageSize").Get()
        if (w, h) != cal.image_size:
            raise ValueError(f"{scene}: wrong image size")
        proj = np.array(UsdGeom.Camera(cam).GetCamera(0).frustum.ComputeProjectionMatrix())
        np.testing.assert_allclose([proj[0, 0]*w/2, proj[1, 1]*h/2, (1-proj[2, 0])*w/2, (1+proj[2, 1])*h/2],
                                   [K[0, 0], K[1, 1], K[0, 2], K[1, 2]], atol=1e-4)
        cover = cam.GetChild("Clearance")
        guard_pose = np.linalg.solve(world(cam), world(cover))
        np.testing.assert_allclose(guard_pose[:3, 3], OPTICAL_TO_USD @ guard * .001, atol=1e-7)
        np.testing.assert_allclose(guard_pose[:3, :3], np.diag(half * .002), atol=1e-7)
        bracket = grip.GetChild("BerxelBracket")
        for obj in [cover, bracket.GetChild("ArmPlate"), bracket.GetChild("HousingPlate")]:
            if not obj.HasAPI(UsdPhysics.CollisionAPI) or not obj.GetAttribute("physics:collisionEnabled").Get():
                raise ValueError(f"{scene}: missing wrist collider")
        for filename, part, _ in PARTS:
            shape = cam.GetChild(part)
            source = model / f"meshes/ihawk100r_{filename}.stl"
            if shape.GetAttribute("calibration:meshSha256").Get() != sha(source):
                raise ValueError(f"{scene}: outdated CAD mesh {part}")
            points = np.asarray(shape.GetAttribute("points").Get())
            if shape.HasAPI(UsdPhysics.CollisionAPI) or (np.abs(points @ OPTICAL_TO_USD * 1000 - guard) > half + .001).any():
                raise ValueError(f"{scene}: duplicate or insufficient collision coverage for {part}")
            if part == "RGBLens":
                np.testing.assert_allclose((points.min(0) + points.max(0))[:2] / 2, 0, atol=1e-6)
        print(scene.name, "OK")


def build(project, check_only):
    sys.path.insert(0, str(project))
    from utils.model_handeye import load_handeye_display
    from utils import wrist_camera_geometry as geo
    cal = load_handeye_display(project)
    if not cal:
        raise ValueError("No selected RGB hand-eye calibration")
    doc = json.loads(cal.path.read_text())
    intrinsic = cal.path.parents[2] / "intrinsics.json"
    intr = json.loads(intrinsic.read_text())
    if (sha(intrinsic) != doc["intrinsics_sha256"] or intr["camera_serial"] != cal.camera_serial
            or tuple(intr["image_size"]) != cal.image_size):
        raise ValueError("RGB intrinsics do not match the hand-eye record")
    model = project / "datas/simulation/nova5_ag105"
    cad = json.loads((model / "model_sources.json").read_text())["wrist_camera_cad"]
    mount = ET.parse(model / "task_scene.xml").find(".//body[@name='tool_mount']")
    offset = np.fromstring(mount.get("pos"), sep=" ")
    if not np.allclose(offset, [0., 0., .01]) or mount.get("quat") != "1 0 0 0":
        raise ValueError("Review Link6 to gripper adapter before updating")
    if check_only:
        return check_scenes(cal, np.asarray(intr["K"]), np.array(geo.CAMERA_CLEARANCE_CENTER_OPTICAL_MM),
                            np.array(geo.CAMERA_CLEARANCE_HALF_EXTENTS_MM), model)
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(stage.DefinePrim("/Wrist"))
    camera = UsdGeom.Camera.Define(stage, "/Wrist/SortingRGBD")
    rot = cal.transform_mm[:3, :3]
    optical = cal.transform_mm[:3, 3] * .001 - offset
    pose(camera, optical, rot @ OPTICAL_TO_USD)
    w, h = cal.image_size
    K = np.asarray(intr["K"])
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    # Rectified pinhole for matching RGB and depth, with the calibrated principal point.
    f = 15.
    camera.CreateFocalLengthAttr(f)
    camera.CreateHorizontalApertureAttr(w * f / fx)
    camera.CreateVerticalApertureAttr(h * f / fy)
    camera.CreateHorizontalApertureOffsetAttr((w / 2 - cx) * f / fx)
    camera.CreateVerticalApertureOffsetAttr((cy - h / 2) * f / fy)
    camera.CreateClippingRangeAttr((.025, 5.))
    prim = camera.GetPrim()
    t = Sdf.ValueTypeNames
    for k, v in dict(handeyeFile=str(cal.path.relative_to(project)), sourceSha256=sha(cal.path),
                     cameraSerial=cal.camera_serial, intrinsicsSha256=sha(intrinsic),
                     cameraModel=cad["model"], stepSha256=cad["step_sha256"]).items():
        put(prim, k, t.String, v)
    put(prim, "qualityChecksPassed", t.Bool, cal.quality_checks_passed)
    put(prim, "physicallyValidated", t.Bool, cal.physically_validated)
    put(prim, "imageSize", t.Int2, Gf.Vec2i(w, h))
    put(prim, "intrinsics", t.Double4, Gf.Vec4d(fx, fy, cx, cy))
    put(prim, "sourceDistortion", t.DoubleArray, intr["distortion"])
    guard = np.array(geo.CAMERA_CLEARANCE_CENTER_OPTICAL_MM)
    half = np.array(geo.CAMERA_CLEARANCE_HALF_EXTENTS_MM)
    center = np.array(geo.CAMERA_BODY_CENTER_OPTICAL_MM)
    depth = geo.CAMERA_BODY_SIZE_MM[2] / 2
    origin = center + [0., 0., depth]
    for part, name, color in PARTS:
        mesh(stage, camera, model / f"meshes/ihawk100r_{part}.stl", name, color, origin, guard, half)
    plate(stage, "/Wrist/SortingRGBD/Clearance", OPTICAL_TO_USD @ guard * .001,
          np.eye(3), 2 * half * .001, hidden=True)
    # Match the workbench's two-piece schematic bracket, anchored to the gripper.
    end = optical + rot @ ((center - [0., 0., depth]) * .001)
    start = np.array([0., 0., .045])
    elbow = np.array([end[0], end[1], start[2]])
    UsdGeom.Xform.Define(stage, "/Wrist/BerxelBracket")
    for name, a, b, normal in (("ArmPlate", start, elbow, [0., 0., 1.]),
                                ("HousingPlate", elbow, end, [0., 1., 0.])):
        length = np.linalg.norm(b - a)
        if length < 1e-6:
            raise ValueError("Degenerate wrist bracket")
        along = (b - a) / length
        across = np.cross(along, normal)
        across /= np.linalg.norm(across)
        axes = np.column_stack((across, along, np.cross(across, along)))
        plate(stage, "/Wrist/BerxelBracket/" + name, (a + b) / 2., axes, [.024, length, .008])
    output = HERE / "assets/ihawk100r.usdc"
    tmp = output.with_suffix(".new.usdc")
    if not stage.GetRootLayer().Export(str(tmp)):
        raise RuntimeError("Wrist export failed")
    tmp.replace(output)
    print(output, cal.path.name, cal.transform_mm[:3, 3], cal.image_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path, nargs="?", default=HERE.parents[1] / "robotic_arm")
    parser.add_argument("--check", action="store_true", help="Check the three composed USD scenes without writing files")
    args = parser.parse_args()
    build(args.project.resolve(), args.check)
