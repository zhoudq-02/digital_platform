"""Wrist RGB-D measurements for the five demonstration props on the sorting table."""
from functools import lru_cache
from pathlib import Path
import runpy
from uuid import uuid4

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from scipy.spatial.transform import Rotation


CAMERA = "/World/Robot/Arm/gripper_base_link/SortingRGBD"
STATION = "/World/Stations/Sorting"


CLASSES = runpy.run_path(str(Path(__file__).with_name("sorting_classes.py")))["CLASSES"]
# Minimum visible length/width along the station axes for the five upright props.
# Reject a partially hidden object and let the wrist observe from the next pose.
MIN_VISIBLE_XY = {
    "bottle": (.028, .067),
    "carton of milk": (.027, .067),
    "cardboard shipping box": (.035, .052),
    "potato chip bag": (.033, .050),
    "crumpled tissue paper": (.034, .038),
}
BOX_COLORS = dict(zip(CLASSES, [(52, 194, 135), (68, 170, 236), (213, 157, 101),
                               (255, 178, 48), (191, 160, 224)]))


@lru_cache(maxsize=1)
def label_font():
    return ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 13, index=2)


def draw_detections(preview, boxes):
    image = Image.fromarray(preview)
    draw = ImageDraw.Draw(image)
    for label, (left, up, right, down) in boxes.items():
        color = BOX_COLORS[label]
        name = CLASSES[label][0]
        draw.rectangle((left, up, right, down), outline=color, width=2)
        y = max(0, up - 17)
        draw.rectangle((left, y, left + int(draw.textlength(name, font=label_font())) + 4, y + 16), fill=color)
        draw.text((left + 2, y + 1), name, font=label_font(), fill=(22, 28, 31), anchor="lt")
    return np.asarray(image)


def appearance(pixels, extent):
    """Use measured RGB and silhouette size; the bottle and paper are both pale."""
    r, g, b = pixels.astype(float).T
    width, length = extent
    chroma = np.maximum.reduce([r, g, b]) - np.minimum.reduce([r, g, b])
    warm = (r > g + 10) & (g > b + 8)
    saturated_red = (r > g + 48) & (r > b + 68)
    # The HOPE carton has a long narrow profile with multicoloured printed panels.
    if width < .038 and length > .065 and np.mean(saturated_red) > .10:
        return "carton of milk"
    if np.mean(warm) > .30:
        return "potato chip bag" if np.mean(saturated_red) > .15 else "cardboard shipping box"
    if np.median(chroma) < 22 and np.median(g) > 96:
        if length > .065 and width < .040:
            return "bottle"
        if .034 <= width and length < .060:
            return "crumpled tissue paper"
    return None

def workspace_samples(depth, camera_params, world_from_station, table, bins):
    h, w = depth.shape
    ys, xs = np.nonzero(np.isfinite(depth) & (depth > 0))
    z = depth[ys, xs].astype(float)
    projection = np.asarray(camera_params["cameraProjection"], dtype=float).reshape(4, 4)
    view = np.asarray(camera_params["cameraViewTransform"], dtype=float).reshape(4, 4)
    u = 2 * (xs + .5) / w - 1
    v = 1 - 2 * (ys + .5) / h
    cam = np.column_stack(((u + projection[2, 0]) * z / projection[0, 0],
                           (v + projection[2, 1]) * z / projection[1, 1], -z, np.ones_like(z)))
    xyz = cam @ (np.linalg.inv(view) @ np.linalg.inv(world_from_station))
    top = table[1, 2]
    height = xyz[:, 2] - top
    inside = ((height > .007) & (height < .065)
              & np.all(xyz[:, :2] > table[0, :2], axis=1)
              & np.all(xyz[:, :2] < table[1, :2], axis=1))
    for low, high in bins:
        inside &= ~np.all((xyz[:, :2] >= low[:2] - .003) & (xyz[:, :2] <= high[:2] + .003), axis=1)

    return ys, xs, xyz, inside, top


def segment_workpieces(rgb, depth, camera_params, world_from_station, table, bins):
    preview = np.ascontiguousarray(rgb[:, :, :3]).copy()
    h, w = depth.shape
    ys, xs, xyz, inside, top = workspace_samples(depth, camera_params, world_from_station, table, bins)
    binary = np.zeros((h, w), dtype=bool)
    binary[ys[inside], xs[inside]] = True
    regions, count = ndimage.label(ndimage.binary_closing(binary))
    ids = regions[ys, xs]
    measured = {}
    boxes = {}
    ambiguous = set()
    for idx in range(1, count + 1):
        mask = inside & (ids == idx)
        if mask.sum() < 90:
            continue
        xx, yy = xs[mask], ys[mask]
        if xx.min() < 3 or xx.max() >= w - 3 or yy.min() < 3 or yy.max() >= h - 3:
            continue
        cloud = xyz[mask, :3]
        low, high = np.quantile(cloud[:, :2], [.01, .99], axis=0)
        if min(high - low) < .024 or max(high - low) > .095:
            continue
        label = appearance(preview[yy, xx], high - low)
        if label is None or label in ambiguous or np.any(high - low < MIN_VISIBLE_XY[label]):
            continue
        if label in measured:
            del measured[label]
            del boxes[label]
            ambiguous.add(label)
            continue
        center = np.r_[(low + high) * .5, (top + np.quantile(cloud[:, 2], .96)) * .5, 1.]
        measured[label] = (center @ world_from_station)[:3]
        boxes[label] = (int(xx.min()) - 2, int(yy.min()) - 2, int(xx.max()) + 2, int(yy.max()) + 2)
    return measured, draw_detections(preview, boxes)



class WristVision:
    def __init__(self, stage, model=None):
        self.model = model
        import omni.kit.app
        import omni.physics.tensors as tensors
        import omni.replicator.core as rep
        import omni.timeline
        import omni.usd
        from pxr import Usd, UsdGeom

        self.stage = stage
        self.context = omni.usd.get_context()
        self.stage_id = self.context.get_stage_id()
        self.physics = tensors.create_simulation_view("numpy", stage_id=self.stage_id)
        self.robot = self.physics.create_articulation_view("/World/Robot/Base/chassis")
        if self.robot.count != 1:
            raise RuntimeError("找不到腕部相机所属的移动机械臂")
        self.hand_index = list(self.robot.shared_metatype.link_names).index("gripper_base_link")
        self.app = omni.kit.app.get_app()
        self.timeline = omni.timeline.get_timeline_interface()
        self.product = None
        self.annotators = {}
        self.preview_rgb = None
        station = stage.GetPrimAtPath(STATION)
        self.world_from_station = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(station))
        bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])

        def fixture(prim):
            box = bounds.ComputeRelativeBound(prim, station).ComputeAlignedRange()
            return np.array([box.GetMin(), box.GetMax()])

        self.grasp_sizes = {}
        if self.model is not None:
            for label, (_, asset) in CLASSES.items():
                body = station.GetChild("Workpieces").GetChild(asset)
                size = np.asarray(bounds.ComputeRelativeBound(body, body).ComputeAlignedRange().GetSize())
                self.grasp_sizes[label] = np.r_[np.sort(size[:2]), size[2]]

        self.table = fixture(stage.GetPrimAtPath(STATION + "/PickArea/Mat"))
        self.bins = [fixture(p) for p in stage.GetPrimAtPath(STATION + "/Bins").GetChildren()]

        prim = stage.GetPrimAtPath(CAMERA)
        if not prim or not prim.IsA(UsdGeom.Camera):
            raise RuntimeError("机器人模型缺少腕部 RGB-D 相机，请重新加载三区场景")
        try:
            self.resolution = tuple(prim.GetAttribute("calibration:imageSize").Get() or (480, 360))
            self.camera_to_hand = np.asarray(UsdGeom.Xformable(prim).GetLocalTransformation())
            # Kit can return a stale default view for a newly recycled product path.
            # A distinct named product and an independent wrist-pose check prevent
            # accepting overview-camera data as a second wrist observation.
            self.product = rep.create.render_product(
                CAMERA, self.resolution, force_new=True, name="SortingWrist_" + uuid4().hex[:12])
            for name in ("rgb", "distance_to_image_plane", "CameraParams"):
                anno = rep.annotators.get(name, device="cpu")
                anno.attach(self.product)
                self.annotators[name] = anno
        except Exception:
            self.close()
            raise

    def is_wrist_view(self, params):
        view = np.asarray(params["cameraViewTransform"], dtype=float).reshape(4, 4)
        if not np.isfinite(view).all() or abs(np.linalg.det(view[:3, :3])) < 0.5:
            return False
        rendered = np.linalg.inv(view)
        hand = self.robot.get_link_transforms()[0, self.hand_index]
        rotation = Rotation.from_quat(hand[3:].copy())
        center = hand[:3] + rotation.apply(self.camera_to_hand[3, :3])
        axes = rotation.apply(self.camera_to_hand[:3, :3])
        aligned = (axes * rendered[:3, :3]).sum(axis=1)
        return np.linalg.norm(rendered[3, :3] - center) < 0.025 and np.min(aligned) > 0.985

    async def detect(self):
        # Read the same render product only after the observation pose is settled.
        # Ordinary Kit updates preserve the GUI's play/pause and physics timeline.
        valid_frames = 0
        playing_frames = 0
        while playing_frames < 150:
            await self.app.next_update_async()
            if self.context.get_stage_id() != self.stage_id or self.timeline.is_stopped():
                raise InterruptedError("仿真已停止")
            if not self.timeline.is_playing():
                continue
            playing_frames += 1
            rgb = self.annotators["rgb"].get_data()
            depth = self.annotators["distance_to_image_plane"].get_data()
            params = self.annotators["CameraParams"].get_data()
            w, h = self.resolution
            if (not isinstance(rgb, np.ndarray) or rgb.shape[:2] != (h, w)
                    or not isinstance(depth, np.ndarray) or depth.size != h*w
                    or not isinstance(params, dict) or "cameraViewTransform" not in params
                    or "cameraProjection" not in params):
                continue
            depth = depth.reshape(h, w)
            if not np.any(rgb[:, :, :3]) or np.count_nonzero(np.isfinite(depth) & (depth > 0)) < 100:
                continue
            if not self.is_wrist_view(params):
                valid_frames = 0
                continue
            valid_frames += 1
            if valid_frames >= 4:
                if self.model is not None:
                    from wrist_models.results import overlay, sorting_centers
                    # Snapshot the RGB and projected depth before Kit advances either buffer.
                    image = rgb[:, :, :3].copy()
                    samples = workspace_samples(depth, params, self.world_from_station, self.table, self.bins)
                    data = await self.model.infer(image)
                    if self.context.get_stage_id() != self.stage_id or self.timeline.is_stopped():
                        raise InterruptedError("仿真已停止")
                    self.preview_rgb = overlay(image, data["detections"])
                    return sorting_centers(data["detections"], (h, w), samples, self.world_from_station,
                                           self.grasp_sizes)
                result, self.preview_rgb = segment_workpieces(
                    rgb, depth, params, self.world_from_station, self.table, self.bins)
                return result
        raise RuntimeError("腕部相机未取得与当前腕部位姿匹配的 RGB-D 画面，请确认 RTX 渲染已启用")

    def close(self):
        if self.context.get_stage_id() == self.stage_id:
            for anno in self.annotators.values():
                anno.detach(self.product)
            if self.product is not None:
                self.product.destroy()
        self.annotators.clear()
        self.product = None
