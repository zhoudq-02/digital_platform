"""Use wrist RGB-D detections to sort workpieces, then verify physical grasp and placement."""
import runpy
from pathlib import Path

import numpy as np
import omni.physics.tensors as tensors
import omni.timeline
import omni.usd
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation


STATION = "/World/Stations/Sorting"
_arm = runpy.run_path(str(Path(__file__).with_name("arm_motion.py")))
ArmMotion = _arm["ArmMotion"]
PICK_SITES = _arm["PICK_SITES"]
OPEN, CLOSED = _arm["OPEN"], _arm["CLOSED"]
drive_to = runpy.run_path(str(Path(__file__).with_name("station_navigation.py")))["drive_to"]
WristVision = runpy.run_path(str(Path(__file__).with_name("sorting_vision.py")))["WristVision"]
CLASSES = runpy.run_path(str(Path(__file__).with_name("sorting_classes.py")))["CLASSES"]


area_bounds = runpy.run_path(str(Path(__file__).with_name("sorting_layout.py")))["area_bounds"]


class SortingArm(ArmMotion):
    def __init__(self, stage, physics, item):
        super().__init__(stage, physics)
        self.stage = stage
        self.item = item
        self.name, asset = CLASSES[item]
        self.bin_name = self.name + "框"
        drop_name = asset + "Drop"
        cache = UsdGeom.XformCache()

        def frame(path):
            return np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T.copy()

        self.station = frame(STATION)
        self.station_rotation = self.station[:3, :3]
        self.low, self.high = np.array(area_bounds(stage))
        self.dock = frame(STATION + "/Dock")[:3, 3]
        self.pick_sites = [(frame(f"{STATION}/Targets/{site}")[:3, 3], angles)
                           for site, angles in PICK_SITES.items()]
        drop_frame = stage.GetPrimAtPath(f"{STATION}/Targets/{drop_name}")
        bins = drop_frame.GetRelationship("sorting:bin").GetTargets()
        if len(bins) != 1:
            raise RuntimeError(f"{self.bin_name}投放点缺少唯一的分类框引用")
        container = stage.GetPrimAtPath(bins[0])
        self.bin_inverse = np.linalg.inv(frame(container.GetPath()))
        self.drop = frame(drop_frame.GetPath())[:3, 3]
        self.vertical = Rotation.from_matrix(self.station_rotation @ np.diag([1.0, -1.0, -1.0]))
        self.bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "guide", "render", "proxy"])
        self.inner_min = np.array([self.local_bounds(container, "WallFront").max[0],
                                   self.local_bounds(container, "WallRight").max[1]])
        self.inner_max = np.array([self.local_bounds(container, "WallBack").min[0],
                                   self.local_bounds(container, "WallLeft").min[1]])
        self.floor_height = self.local_bounds(container, "Floor").max[2]
        self.rim_height = self.local_bounds(container, "WallFront").max[2]

    def local_bounds(self, parent, child):
        return self.bounds.ComputeRelativeBound(parent.GetChild(child), parent).ComputeAlignedRange()

    async def observe(self, camera, on_phase, on_observation):
        offset = np.linalg.norm(self.robot.get_root_transforms()[0, :2] - self.dock[:2])
        if offset > .14:
            raise RuntimeError("请先停靠分类工位")
        if offset >= .045:
            on_phase("正在校正分类停车位")
            await drive_to("Sorting")
        on_phase("机械臂正在移至腕部相机的观察位")
        await self.move_joints(_arm["OUTSIDE_RISE"], _arm["HOME_JAW"], 1.8)
        await self.move_joints(_arm["OUTSIDE_VERTICAL"], OPEN, 2.8)
        # Seeds and table bounds define the observation workspace, never the object's pose.
        seed = np.mean([q for _, q in self.pick_sites], axis=0)
        await self.move_joints(seed, OPEN, 2.4)
        # The calibrated wrist sees a patch of the mat at each observation pose.
        # Overlapping lateral views include the two edges and clear fingertip occlusion.
        center = (self.low + self.high) / 2
        views = [(center[0]-.042, center[1]-.015), (center[0]-.088, self.low[1]+.123),
                 (center[0]-.048, self.high[1]-.087), (center[0]+.008, center[1]-.075)]
        on_phase(f"腕部相机正在用 RGB-D 图像寻找{self.name}")
        for x, y in views:
            observation = self.station @ [x, y, self.high[2]+.202, 1.]
            await self.move_tcp(observation[:3], OPEN, 1.65, .55)
            detections = await camera.detect()
            if on_observation:
                on_observation(camera.preview_rgb, detections)
            if self.item in detections:
                break
        if self.item not in detections:
            raise RuntimeError(f"腕部相机未识别到待分拣的{self.name}，请检查拾取区、遮挡和识别画面")
        pick = np.array(detections[self.item], dtype=float, copy=True)
        if pick.shape != (3,) or not np.all(np.isfinite(pick)):
            raise RuntimeError(f"{self.name}的深度定位无效")
        on_phase(f"视觉已定位{self.name}，正在接近抓取位置")
        return pick

    def motion_seed(self, pick):
        local = np.linalg.solve(self.station, np.r_[pick, 1.])[:3]
        if np.any(local[:2] < self.low[:2]) or np.any(local[:2] > self.high[:2]):
            raise RuntimeError(f"腕部相机已识别到{self.name}，但它位于抓取区外")
        return min(self.pick_sites, key=lambda site: np.linalg.norm(pick - site[0]))[1]

    def verify_lift(self, lifted_tcp):
        # PhysX data is used only after lifting, to check which body actually followed
        # the gripper. No semantic label, object transform or prim name guides the pick.
        group = self.stage.GetPrimAtPath(STATION + "/Workpieces")
        candidates = []
        for body in group.GetChildren():
            view = self.physics.create_rigid_body_view(str(body.GetPath()))
            if view.count == 1:
                location = view.get_transforms()[0, :3]
                if np.linalg.norm(location - lifted_tcp) < 0.035:
                    candidates.append((body, view))
        if len(candidates) != 1:
            raise RuntimeError(f"{self.name}未被单独抬起，请检查视觉抓取位置")
        body, self.block_view = candidates[0]
        if body.GetAttribute("sorting:class").Get() != self.item:
            raise RuntimeError(f"抬起的工件与识别的{self.name}不一致，请复位检查")
        collider = body.GetChild("Collider")
        if not collider:
            raise RuntimeError("已夹取的工件缺少用于入框验证的碰撞体")
        self.moveit_attached = str(body.GetPath())
        self.cylinder = collider.IsA(UsdGeom.Cylinder)
        self.block_half = np.asarray(self.local_bounds(body, "Collider").GetSize()) * 0.5

    def block(self):
        return self.block_view.get_transforms()[0, :3].copy()

    def resting_in_bin(self):
        pose = self.block_view.get_transforms()[0]
        center = (self.bin_inverse @ np.r_[pose[:3], 1])[:3]
        rotation = self.bin_inverse[:3, :3] @ Rotation.from_quat(pose[3:]).as_matrix()
        if self.cylinder:
            half = (self.block_half[0] * np.linalg.norm(rotation[:, :2], axis=1)
                    + self.block_half[2] * np.abs(rotation[:, 2]))
        else:
            half = np.abs(rotation) @ self.block_half
        inside = np.all(center[:2] - half[:2] >= self.inner_min)
        inside &= np.all(center[:2] + half[:2] <= self.inner_max)
        inside &= center[2] + half[2] <= self.rim_height
        supported = abs(center[2] - half[2] - self.floor_height) < 0.004
        velocity = self.block_view.get_velocities()[0]
        still = np.linalg.norm(velocity[:3]) < 0.03 and np.linalg.norm(velocity[3:]) < 0.12
        return inside and supported and still

    async def run(self, camera, on_phase, on_observation):
        measured = await self.observe(camera, on_phase, on_observation)
        seed = self.motion_seed(measured)
        up = self.station_rotation[:, 2]
        local = np.linalg.solve(self.station, np.r_[measured, 1.])
        # At the far corner, first lift vertically past neighbouring objects, then
        # move inward as the wrist rises to keep the elbow away from full extension.
        local[0] = min(local[0], .178)
        local[1] = max(local[1], -.288)
        above = (self.station @ local)[:3] + .105 * up
        clearance = measured + .048 * up
        pick = measured + 0.002 * up
        await self.move_joints(seed, OPEN, 1.4)
        await self.move_tcp(above, OPEN, 1.65)
        await self.move_tcp(clearance, OPEN, 1.25, phase="lower")
        await self.move_tcp(pick, OPEN, 1.8, phase="lower")
        if np.linalg.norm(self.geometry()[0] - pick) > 0.007:
            raise RuntimeError(f"夹爪未到达{self.name}上方，请检查工位")
        on_phase(f"正在夹取{self.name}")
        await self.move_tcp(pick, CLOSED, 0.7, 0.6, phase="close")
        on_phase(f"正在抬起{self.name}")
        await self.move_tcp(clearance, CLOSED, 1.1, phase="lift")
        await self.move_tcp(above, CLOSED, 1.55, phase="lift")
        self.verify_lift(above)
        lift = self.block()
        if lift[2] < pick[2] + 0.067:
            raise RuntimeError(f"{self.name}未随夹爪抬起，请先复位再试")
        on_phase(f"正在移向{self.bin_name}")
        transfer_time = max(2.4, np.linalg.norm(above - self.drop) / .135)
        await self.move_tcp(self.drop, CLOSED, transfer_time, .85)
        held = self.block()
        if np.linalg.norm(held - self.drop) > 0.035 or held[2] < pick[2] + 0.067:
            raise RuntimeError(f"移载途中{self.name}脱离夹爪")
        on_phase("正在松开夹爪")
        await self.move_tcp(self.drop, OPEN, 0.7, 0.75, phase="open")
        self.moveit_attached = None
        on_phase("正在收回机械臂")
        await self.move_tcp(above, OPEN, transfer_time)
        await self.retract()
        on_phase(f"正在检查{self.name}入框")
        last = None
        for _ in range(2):
            async for _elapsed, _dt in self.steps(0.35):
                pass
            pos = self.block()
            if not self.resting_in_bin():
                raise RuntimeError(f"{self.name}未在{self.bin_name}内落稳")
            if last is not None and np.linalg.norm(pos - last) > 0.002:
                raise RuntimeError(f"{self.name}仍在移动")
            last = pos
        return {"visual_center_m": measured.tolist(), "lift_height_m": float(lift[2] - measured[2]),
                "resting_center_m": pos.tolist()}


def _scene():
    context = omni.usd.get_context()
    stage = context.get_stage()
    if not omni.timeline.get_timeline_interface().is_playing() or not stage or not stage.GetPrimAtPath(STATION):
        raise RuntimeError("请在运行中的三区场景内操作")
    return stage, tensors.create_simulation_view("numpy", stage_id=context.get_stage_id())


def _ignore_phase(_message):
    pass


async def _run_classes(items, on_phase, on_item_done, on_observation, model=None):
    stage, physics = _scene()
    camera = WristVision(stage, model=model)
    try:
        arms = []
        results = {}
        for item in items:
            arm = SortingArm(stage, physics, item)
            result = await arm.run(camera, on_phase or _ignore_phase, on_observation)
            results[item] = result
            arms.append(arm)
            if on_item_done:
                on_item_done(item, result)
        for arm in arms:
            if not arm.resting_in_bin():
                raise RuntimeError(f"{arm.name}未在{arm.bin_name}内落稳")
        return results
    finally:
        camera.close()


async def run_pick(on_phase=None, item="bottle", on_observation=None, model=None):
    """Use a new wrist RGB-D observation to pick a single requested class."""
    results = await _run_classes((item,), on_phase, None, on_observation, model)
    return results[item]


async def run_sorting(on_phase=None, on_item_done=None, on_observation=None, model=None):
    """Reacquire and physically verify all five classes in dataset order."""
    return await _run_classes(CLASSES, on_phase, on_item_done, on_observation, model)
