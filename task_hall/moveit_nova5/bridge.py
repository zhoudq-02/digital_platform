"""Local-only MoveIt adapter. All poses are metres, joint samples are radians."""
import asyncio
import json
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
from pxr import UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
ARM = "/World/Robot/Arm/"
LINKS = ["base_link", *("Link%d" % i for i in range(1, 7))]


def matrix(p, r):
    m = np.eye(4)
    m[:3, :3] = r.as_matrix()
    m[:3, 3] = p
    return m


def pose(m):
    return dict(p=m[:3, 3].tolist(), q=Rotation.from_matrix(m[:3, :3]).as_quat().tolist())


def bounds(prim):
    # Authored extent may still be the default 2 m cube on procedural USD shapes.
    kind = prim.GetTypeName()
    if kind == "Mesh":
        points = np.asarray(prim.GetAttribute("points").Get())
        lo, hi = points.min(0), points.max(0)
        return (lo + hi) / 2, np.maximum(hi - lo, .0001)
    if kind == "Cube":
        return np.zeros(3), np.full(3, prim.GetAttribute("size").Get())
    if kind not in ("Cylinder", "Sphere", "Capsule", "Cone"):
        raise RuntimeError(f"MoveIt 未支持的碰撞体 {prim.GetPath()} ({kind})")
    diameter = 2. * prim.GetAttribute("radius").Get()
    size = np.full(3, diameter)
    if kind != "Sphere":
        axis = "XYZ".index(prim.GetAttribute("axis").Get())
        size[axis] = prim.GetAttribute("height").Get() + (diameter if kind == "Capsule" else 0)
    return np.zeros(3), size


def box(transform, prim):
    center, size = bounds(prim)
    tf = transform.copy()
    tf[:3, 3] += tf[:3, :3] @ center
    axes = tf[:3, :3].copy()
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    u, _, v = np.linalg.svd(axes)
    tf[:3, :3] = u @ v
    # Enclose the transformed box even with nonuniform scale and shear.
    return tf, np.maximum(np.abs(tf[:3, :3].T @ axes) @ size, .0001)


def numbers(a):
    return " ".join(map(str, a))


def scene(stage, link_world, attached=None):
    """Snapshot enabled colliders into the current arm base frame, including the moving riser."""
    root = ET.parse(ROOT / "model/nova5_robot.urdf").getroot()
    links = {link.get("name"): link for link in root.findall("link")}
    for link in links.values():
        for child in list(link):
            if child.tag in ("visual", "collision"):
                link.remove(child)
    inv = {key: np.linalg.inv(link_world[key]) for key in LINKS}
    cache = UsdGeom.XformCache()
    world = []
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or prim.GetAttribute("physics:collisionEnabled").Get() is False:
            continue
        name = str(prim.GetPath())
        path = name[len(ARM):].split("/")[0] if name.startswith(ARM) else ""
        link = path if path in inv else "Link6" if path else None
        if attached and (name == attached or name.startswith(attached + "/")):
            link = "Link6"
        transform = np.asarray(cache.GetLocalToWorldTransform(prim)).T
        if path:
            # Use live tensor link poses, including the fingers, instead of rest transforms.
            frame = stage.GetPrimAtPath(ARM + path)
            if path in link_world:
                transform = link_world[path] @ np.linalg.solve(np.asarray(cache.GetLocalToWorldTransform(frame)).T, transform)
        if link:
            m, size = box(inv[link] @ transform, prim)
            node = ET.SubElement(links[link], "collision")
            ET.SubElement(node, "origin", xyz=numbers(m[:3, 3]),
                          rpy=numbers(Rotation.from_matrix(m[:3, :3]).as_euler("xyz")))
            ET.SubElement(ET.SubElement(node, "geometry"), "box", size=numbers(size))
        else:
            m, size = box(inv["base_link"] @ transform, prim)
            # Reserve 50 mm on each side of the projecting tap while swinging
            # the loaded wrist between the rack and the work surface. The
            # low Cartesian cleaning pass uses the actual tap geometry.
            if attached == "/World/Robot/DetachableTools/Vacuum" and "/WallMixer/" in name:
                size = size + .100
            # Cull only geometry completely outside the arm + tool workspace.
            if np.linalg.norm(m[:3, 3]) <= 2. + np.linalg.norm(size) * .5:
                world.append(dict(name=name, size=size.tolist(), **pose(m)))
    for key in LINKS:
        if links[key].find("collision") is None:
            raise RuntimeError(f"MoveIt 场景缺少碰撞体 {key}")
    return dict(urdf=ET.tostring(root, encoding="unicode"), world=world)


def solve(request):
    # Kit bundles incompatible C++/Python libraries. Never inherit its search paths.
    prefix = ROOT / "deps/opt/ros/humble"
    ros = Path("/opt/ros/humble")
    env = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8",
           "LD_LIBRARY_PATH": ":".join(map(str, [prefix / "lib", prefix / "lib/x86_64-linux-gnu",
               ROOT / "deps/usr/lib/x86_64-linux-gnu", ros / "lib", ros / "lib/x86_64-linux-gnu"]))}
    try:
        result = subprocess.run([str(ROOT / "planner")], input=json.dumps(request, allow_nan=False),
                                capture_output=True, text=True, cwd=ROOT, env=env, timeout=7)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"MoveIt 本地规划器无法运行或超时 {exc}") from exc
    if result.returncode:
        raise RuntimeError("MoveIt " + (result.stderr.strip().splitlines() or ["规划器异常退出"])[-1])
    data = json.loads(result.stdout.splitlines()[-1])
    samples = np.asarray(data["samples"], dtype=float)
    if (samples.ndim != 2 or samples.shape[1] != 7 or len(samples) < 2
            or not np.isfinite(samples).all() or samples[0, 0] != 0 or np.any(np.diff(samples[:, 0]) <= 0)
            or np.max(np.abs(samples[0, 1:] - request["start"])) > 1e-6
            or ("goal" in request and np.max(np.abs(samples[-1, 1:] - request["goal"])) > 1e-6)):
        raise RuntimeError("MoveIt 返回无效或不完整的轨迹")
    return samples[:, 0], samples[:, 1:], data["detour"]


def live_links(arm):
    poses = arm.robot.get_link_transforms()[0]
    return {name: matrix(p[:3], Rotation.from_quat(p[3:])) for name, p in zip(
        arm.robot.shared_metatype.link_names, poses) if name in LINKS or name.startswith("gripper_")}


async def plan(arm, *, vmax, amax, goal=None, target=None, orientation=None):
    if arm.motion_safety_check:
        arm.motion_safety_check()
    links = live_links(arm)
    request = scene(arm.context.get_stage(), links, arm.moveit_attached)
    start = arm.robot.get_dof_positions()[0, arm.arm].astype(float)
    request.update(start=start.tolist(), vmax=vmax.tolist(), amax=amax.tolist())
    if target is None:
        request["goal"] = np.asarray(goal, dtype=float).tolist()
    else:
        point, hand, _ = arm.geometry()
        request["tcp"] = pose(np.linalg.solve(links["base_link"], matrix(target, orientation)))
        request["offset"] = pose(np.linalg.solve(links["Link6"], matrix(point, hand)))
    work = asyncio.get_running_loop().run_in_executor(None, solve, request)
    try:
        async for _, _dt in arm.steps(float("inf")):
            if work.done():
                break
        times, samples, detour = work.result()
    finally:
        work.cancel()
    now = live_links(arm)["base_link"]
    if (np.max(np.abs(now - links["base_link"])) > .005
            or np.max(np.abs(arm.robot.get_dof_positions()[0, arm.arm] - start)) > .025):
        raise RuntimeError("MoveIt 规划期间底座或关节移动，请停稳后重试")
    print(f'MoveIt · {"绕障" if detour else "直达"} · {len(samples)} 点 · {times[-1]:.2f} 秒 · 上限 {np.degrees(max(vmax)):.0f}°/s、{np.degrees(max(amax)):.0f}°/s² · {len(request["world"])} 个环境碰撞体', flush=True)
    return times, samples
