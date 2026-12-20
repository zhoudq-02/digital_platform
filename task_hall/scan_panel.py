"""A separate top view keeps debug points out of both onboard cameras."""
from datetime import datetime
import logging
from pathlib import Path

import numpy as np

import rover_scan


def top_view(points, footprint):
    # 6 x 4 m, forward up and port left. Grid spacing is one metre.
    image = np.full((200, 300, 4), [13, 25, 34, 255], dtype=np.uint8)
    image[::50, :, :3] = image[:, ::50, :3] = [36, 55, 65]
    front, back, width, _ = footprint
    image[round(100-50*front):round(100+50*back),
          round(150-50*width):round(150+50*width), :3] = [130, 162, 178]
    image[85:93, 148:153, :3] = [245, 250, 255]
    x, y, z = points.T
    i, j = np.rint(100-50*x).astype(int), np.rint(150-50*y).astype(int)
    mask = (i >= 0) & (i < 199) & (j >= 0) & (j < 299) & (z > .035)
    colors = np.where((z[mask] < .8)[:, None], [61, 221, 192], [247, 183, 99])
    for di in range(2):
        for dj in range(2):
            image[i[mask]+di, j[mask]+dj, :3] = colors
    return image


class ScanPanel:
    def __init__(self, panel):
        import omni.ui as ui

        self.panel = panel
        self.provider = ui.ByteImageProvider()
        self.stage_id = self.robot = self.scan = None
        self.updated = -1.
        with ui.CollapsableFrame("3D 雷达与动态避障", collapsed=False), ui.VStack(height=0, spacing=3):
            self.status = ui.Label("仿真启动后自动扫描", height=22)
            ui.ImageWithProvider(self.provider, height=160, fill_policy=ui.IwpFillPolicy.IWP_PRESERVE_ASPECT_FIT)
            ui.Label("车头朝上 · 每格 1 m · 橙色为高处回波", height=22)
            self.distances = ui.Label("", height=22)
            self.motion = ui.Label("", height=22)
            with ui.HStack(height=28, spacing=4):
                self.start_button = ui.Button("原地扫描", clicked_fn=self.start, enabled=False)
                self.export = ui.Button("保存当前点云 PLY", clicked_fn=self.save, enabled=False)
            self.note = ui.Label("", height=20)
        self.clear()

    def clear(self):
        self.stage_id = self.robot = self.scan = self.physics = None
        self.updated = -1.
        self.status.text = "仿真启动后自动扫描"
        self.distances.text = self.motion.text = self.note.text = ""
        self.export.enabled = False
        self.provider.set_bytes_data([13, 25, 34, 255], [1, 1])
        rover_scan.reset()

    def can_start(self):
        p = self.panel
        return (p.state == "ready" and not p.worker and not p.service.extended
                and not p.timeline.is_playing() and p.is_hall())

    def start(self):
        if self.can_start():
            self.panel.timeline.play()

    def save(self):
        if self.scan is None:
            return
        folder = Path(__file__).resolve().parents[1] / 'output'
        path = folder / datetime.now().strftime("scan-%Y%m%d-%H%M%S-%f.ply")
        try:
            self.scan.save(path)
            self.note.text = 'output/' + path.name
        except (ValueError, OSError) as exc:
            self.note.text = str(exc)

    def tick(self):
        p = self.panel
        self.start_button.enabled = self.can_start()
        if self.stage_id is not None and (p.scene_id != self.stage_id or p.timeline.is_stopped()):
            self.clear()
        now = p.timeline.get_current_time()
        if not p.timeline.is_playing() or now < .08 or now-self.updated < .15 or not p.is_hall():
            return
        self.updated = now
        try:
            if self.robot is None:
                import omni.physics.tensors as tensors
                self.stage_id = p.scene_id
                self.physics = tensors.create_simulation_view("numpy", stage_id=p.scene_id)
                self.scan = rover_scan.scanner(p.context.get_stage())
                robot = self.physics.create_articulation_view(rover_scan.BASE)
                if robot.count != 1:
                    return
                self.robot = robot
            scan = self.scan
            points = scan.sample(self.robot, now)
            rgba = top_view(points, scan.footprint)
            self.provider.set_bytes_data(rgba.reshape(-1).tolist(), [300, 200])
            state = '遇障停车' if scan.factor == 0 else '正在减速' if scan.factor < 1 else '扫描中'
            self.status.text = f"JT128 × 2  ·  {len(points)} 点  ·  {state}"
            d = scan.nearest
            self.distances.text = '  '.join(
                f'{label} {x:.2f}' if np.isfinite(x) else label + ' --'
                for label, x in zip('前后左右', (d[0], d[1], min(d[2:4]), min(d[4:])))) + ' m'
            self.motion.text = f"轮速里程计 {np.linalg.norm(scan.odometry):.2f} m/s   IMU {scan.imu[-1]:+.2f} rad/s"
            self.export.enabled = bool(len(points))
        except Exception:
            if self.status.text != '扫描不可用':
                logging.exception('Cannot update range display')
            self.status.text = '扫描不可用'
            self.export.enabled = False
            self.robot = None
