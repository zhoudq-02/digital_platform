"""Interactive task console for the cleaning platform and scene editor."""
import asyncio
import logging
import os
import sys
import runpy
from pathlib import Path

import numpy as np
import omni.kit.app
from omni.kit.menu.utils import MenuItemDescription, add_menu_items
from omni.kit.viewport.utility import get_active_viewport
import omni.timeline
import omni.ui as ui
import omni.usd
from pxr import Gf, Sdf, Usd, UsdGeom


HALL = Path(os.environ.get("TASK_HALL_DIR") or Path(__file__).resolve().parent)
if str(HALL) not in sys.path:
    sys.path.insert(0, str(HALL))
from scan_panel import ScanPanel
from pad_panel import GamepadPanel
from restroom_controls import RestroomControls
from restroom_service_drawer import CAMERA as SERVICE_CAMERA, ServiceControls
from wrist_models.control import WristModels
from motion_speeds import build_controls as build_speed_controls

SCENE = HALL / "three_zones.usda"
BATHROOM = HALL / "restroom.usda"
CameraMonitor = runpy.run_path(str(HALL / "live_cameras.py"))["CameraMonitor"]
CAMERA_VIEWS = (
    ("wrist", "腕部相机", "/World/Robot/Arm/gripper_base_link/SortingRGBD"),
    ("base", "车头相机", "/World/Robot/Base/chassis/FrontRGB"),
)
OVERVIEW = Sdf.Path("/World/Cameras/Overview")
FREE_CAMERA = Sdf.Path("/OmniverseKit_Persp")
FREE_VIEW_HELP = "Alt + 左键环绕　中键平移　滚轮缩放　右键转向"
WINDOW = "Task Control"
sorting_layout = runpy.run_path(str(HALL / "sorting_layout.py"))

# A selection builds the progress rows and determines the scene camera at each dock.
SORT_CLASSES = runpy.run_path(str(HALL / "sorting_classes.py"))["CLASSES"]
MODES = ("full", "clean", "tea", "single", "drive")
SELECTOR_LABELS = ("视觉分类抓取（五类物品）", "卫生间清洁", "沏茶", "视觉单件分拣（瓶子）", "仅底盘进站")
RUN_LABELS = {"full": "开始视觉分拣", "clean": "开始模拟清洁", "tea": "开始沏茶",
              "single": "开始瓶子分拣", "drive": "前往分类工位"}
ITEMS = {"full": tuple(SORT_CLASSES), "clean": ("toilet", "vanity"), "tea": ("cup", "brew", "serve"),
         "single": ("bottle",), "drive": ()}
STEP_TEXT = {**{key: name + "入框" for key, (name, _) in SORT_CLASSES.items()}, "toilet": "清洁马桶",
             "vanity": "清洁洗手台面", "selected_fixture": "清洁洁具", "cup": "放杯就位", "brew": "冲泡茶水", "serve": "送杯就位"}
DOCKS = {
    "Sorting": ("分类工位", Sdf.Path("/World/Cameras/SortingDetail")),
    "Cleaning/Toilet": ("马桶工位", Sdf.Path("/World/Cameras/ToiletDetail")),
    "Cleaning/Vanity": ("洗手台工位", Sdf.Path("/World/Cameras/VanityDetail")),
    "Tea": ("沏茶工位", Sdf.Path("/World/Cameras/TeaDetail")),
}
INITIAL_DOCK = {"full": "Sorting", "clean": "Cleaning/Toilet", "tea": "Tea", "single": "Sorting", "drive": "Sorting"}
DETAIL_CAMERAS = {camera for _, camera in DOCKS.values()}
RESTROOM_VIEWS = (
    ("自动跟随任务", "auto"), ("男厕全景", "overview"), ("公共入口", "Lobby"),
    ("男厕隔间", "MenStalls"), ("男厕洗手区", "MenWash"), ("男厕小便池", "MenUrinals"),
    ("女厕隔间", "WomenStalls"), ("女厕洗手区", "WomenWash"), ("整体俯视", "SitePlan"),
    ("当前工位近景", "detail"), ("蹲便器近景", "SquatDetail"), ("工具架近景", "ToolRackCamera"),
    ("吸尘组件近景", "VacuumAssemblyCamera"), ("供水组件近景", "SprayAssemblyCamera"),
    ("车尾检修", SERVICE_CAMERA),
)
RESTROOM_CAMERAS = {key: Sdf.Path("/World/Cameras/" + key) for _, key in RESTROOM_VIEWS
                    if key not in ("auto", "overview", "detail")}
for camera in ("ToolRackCamera", "VacuumAssemblyCamera", "SprayAssemblyCamera", SERVICE_CAMERA):
    RESTROOM_CAMERAS[camera] = Sdf.Path("/World/Robot/Base/chassis/" + camera)
PLATFORM_RESTROOM_VIEWS = (RESTROOM_VIEWS[0], ("自由视角", "free"), *RESTROOM_VIEWS[1:])
BUSY = {"driving", "picking", "working"}


class TaskPanel:
    def __init__(self):
        self.app = omni.kit.app.get_app()
        self.context = omni.usd.get_context()
        self.timeline = omni.timeline.get_timeline_interface()
        self.worker = None
        self.detail_viewport = None
        self.camera_mode = "auto"
        self.free_camera_stage_id = None
        self.hidden_editing_windows = None
        self.state = "loading"
        self.point_ready = self.manual_pose = False
        self.mode = "clean"
        self.parked_at = None
        self.destination = INITIAL_DOCK[self.mode]
        self.visual_resets = {}
        self.finished_steps = set()
        self.completed_items = []
        self.scene_id = None
        self.was_stopped = True
        self.sort_positions = None
        self.layout_preview_pending = False

        self.observation_available = False
        self.image_provider = ui.ByteImageProvider()
        self.camera_views = {}
        self.models = WristModels(self)
        self.cleaning_batch = ()
        self.room = RestroomControls(self.select_fixture)
        self.service = ServiceControls(self)
        self.model_frame_before_cleaning = None
        self.platform = os.environ.get("TASK_HALL_MODE") == "platform"
        self.overview = Sdf.Path("/World/Cameras/RestroomWide")
        self.points = None
        self.scene_view = None
        self.realtime = None
        if self.platform:
            if os.environ.get("DIGITAL_REALTIME", "1") != "0":
                from realtime import Realtime
                self.realtime = Realtime()
            platform_ui = runpy.run_path(str(HALL / "platform_ui.py"))
            self.fit_window = platform_ui["fill_window"]
            from cleaning_point_ui import CleaningPointControls
            self.points = CleaningPointControls(self)
            from omni.kit.window.title import get_main_window_title
            title = (HALL / "platform_title.txt").read_text(encoding="utf-8").strip()
            self.window_title = get_main_window_title()
            if self.window_title:
                self.window_title.set_app_name(title)
                self.window_title.set_app_version("")
            platform_ui["build"](self, title)
        else:
            self.build_editor()
            self.selector.model.add_item_changed_fn(self.change_mode)
            self.menu = [MenuItemDescription(name=WINDOW, onclick_fn=self.show)]
            add_menu_items(self.menu, "Window")
        self.set_state("loading", "正在打开场景")
        self.update_sub = self.app.get_update_event_stream().create_subscription_to_pop(self.on_update)
        self.shutdown_sub = self.app.get_shutdown_event_stream().create_subscription_to_pop(
            lambda _event: self.models.close())
        asyncio.ensure_future(self.open_scene())

    def build_editor(self):
        self.window = ui.Window(WINDOW, width=420, height=635, raster_policy=ui.RasterPolicy.NEVER)
        with self.window.frame, ui.VStack(spacing=4):
            with ui.HStack(height=31, spacing=5):
                ui.Label("机器人控制台", style={"font_size": 21})
                self.layout_button = ui.Button("演示布局", width=82, clicked_fn=self.toggle_layout)
            self.build_cameras(132)
            with ui.ScrollingFrame(horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF), ui.VStack(spacing=6):
                with ui.HStack(height=30, spacing=5):
                    ui.Label("任务", width=42)
                    self.selector = ui.ComboBox(MODES.index(self.mode), *SELECTOR_LABELS)
                self.room.build()
                self.run_button = ui.Button(RUN_LABELS[self.mode], height=36, clicked_fn=self.start_selected)
                self.build_moveit()
                self.speed_models = build_speed_controls()
                self.models.build()
                self.build_shuffle_button()
                self.build_progress()
                self.status = ui.Label("正在打开场景", height=32, word_wrap=True)
                self.build_lens_controls()
                self.reset_button = ui.Button("复位到等候区", height=28, clicked_fn=self.reset)
                self.service.build()
                self.gamepad = GamepadPanel(self)
                self.scan_panel = ScanPanel(self)
                self.build_observation()

    def build_moveit(self):
        if os.environ.get("DIGITAL_MOVJ", "moveit") != "moveit":
            return
        from teaching import Teaching
        self.teach = Teaching(self)
        with ui.CollapsableFrame("MoveIt 点动", collapsed=True), ui.VStack(spacing=4, height=0):
            ui.Label("指尖中心 · 世界坐标（毫米）· 保持当前朝向", height=22)
            self.xyz_fields = []
            with ui.HStack(spacing=5, height=28):
                for axis in "XYZ":
                    ui.Label(axis, width=14)
                    self.xyz_fields.append(ui.FloatField(precision=2).model)
            with ui.HStack(spacing=6, height=30):
                self.xyz_read = ui.Button("读取当前位置", clicked_fn=lambda: self.start_point(False))
                self.xyz_go = ui.Button("规划并移动", clicked_fn=lambda: self.start_point(True))

    def start_point(self, move):
        if (self.worker or not self.is_hall() or self.service.extended
                or self.state not in ("ready", "parked", "finished")):
            return
        if move and not self.point_ready:
            return
        target = np.array([m.as_float for m in self.xyz_fields]) / 1000. if move else None
        previous = self.state
        self.set_state("working", "MoveIt 正在规划" if move else "正在读取指尖位置")
        self.worker = asyncio.ensure_future(self.run_point(self.scene_id, previous, target))
        self.worker.add_done_callback(self.clear_worker)

    async def run_point(self, stage_id, previous, target):
        arm = None
        import omni.physics.tensors as tensors
        try:
            if not self.timeline.is_playing():
                self.timeline.play()
            for _ in range(16):
                await self.app.next_update_async()
                self.require_running(stage_id)
            view = tensors.create_simulation_view("numpy", stage_id=stage_id)
            motion = runpy.run_path(str(HALL / "arm_motion.py"))
            arm = motion["ArmMotion"](self.context.get_stage(), view)
            tcp, hand, _ = arm.geometry()
            if target is None:
                for field, value in zip(self.xyz_fields, tcp):
                    field.set_value(float(value * 1000))
                self.point_ready = True
                self.set_state(previous, "已读取指尖位置，修改坐标后可规划移动")
            else:
                await arm.move_to(target, hand)
                self.manual_pose = True
                self.require_running(stage_id)
                error = np.linalg.norm(arm.geometry()[0] - target) * 1000
                self.set_state(previous, f"MoveIt 已到位，偏差 {error:.2f} 毫米。自动任务前请复位")
        except (InterruptedError, asyncio.CancelledError):
            if self.state in BUSY and self.context.get_stage_id() == stage_id:
                self.reset()
        except Exception as exc:
            if self.context.get_stage_id() != stage_id or self.state not in BUSY:
                return
            if target is not None and arm is not None and not arm.command_issued:
                self.set_state(previous, f"{exc}。未移动，可修改坐标重试")
                return
            logging.exception("MoveIt point move failed")
            self.set_state("error", str(exc) or "MoveIt 点动失败，请复位")

    def build_shuffle_button(self):
        self.shuffle_button = ui.Button("重新随机摆放", height=32, clicked_fn=self.shuffle_sorting)

    def shuffle_sorting(self):
        if not self.shuffle_button.enabled or not self.is_hall() or (self.worker and not self.worker.done()):
            return
        stage = self.context.get_stage()
        try:
            positions = sorting_layout["sample_layout"](stage)
            physics = None
            if not self.timeline.is_stopped():
                import omni.physics.tensors as tensors
                physics = tensors.create_simulation_view("numpy", stage_id=self.scene_id)
            sorting_layout["place_layout"](stage, positions, physics)
        except Exception:
            logging.exception("Randomizing sorting workpieces failed")
            self.set_state("error", "随机摆放失败，请复位后重试")
            return
        self.sort_positions = positions
        self.layout_preview_pending = physics is None
        self.finished_steps.difference_update(SORT_CLASSES)
        self.completed_items.clear()
        self.observation_available = False
        if self.camera_mode != "free":
            self.camera_mode = "auto"
        self.apply_camera(arrived=True)
        self.set_state("parked" if self.parked_at else "ready", "已重新随机摆放五件物品")

    def build_cameras(self, height):
        with ui.HStack(height=height, spacing=10):
            for key, label, path in CAMERA_VIEWS:
                with ui.VStack(spacing=4):
                    ui.Label(label, height=22, name="camera")
                    self.camera_views[key] = CameraMonitor(ui.Frame(raster_policy=ui.RasterPolicy.NEVER), path,
                                                        (480, 360) if key == "wrist" else (384, 288))

    def build_progress(self):
        with ui.HStack(height=26):
            ui.Label("执行进度", name="section")
            self.count = ui.Label("", alignment=ui.Alignment.RIGHT_CENTER, name="accent")
        self.rows, self.step_status = {}, {}
        for key, label in (("drive", "底盘进站"), *STEP_TEXT.items()):
            row = ui.HStack(height=25)
            with row:
                heading = ui.Label(label)
                if key == "drive":
                    self.drive_label = heading
                elif key == "selected_fixture":
                    self.fixture_step_label = heading
                self.step_status[key] = ui.Label("", alignment=ui.Alignment.RIGHT_CENTER, name="secondary")
            self.rows[key] = row

    def build_lens_controls(self):
        self.hall_lenses = ui.HStack(height=30, spacing=5, width=252 if self.platform else 166)
        with self.hall_lenses:
            self.overview_button = ui.Button("全景", clicked_fn=lambda: self.choose_camera("overview"))
            self.detail_button = ui.Button("工位近景", clicked_fn=lambda: self.choose_camera("detail"))
            if self.platform:
                self.free_view_button = ui.Button(
                    "自由视角", tooltip=FREE_VIEW_HELP, clicked_fn=lambda: self.choose_camera("free"))
        self.room_lenses = ui.HStack(height=30, spacing=5, width=230, visible=False)
        self.room_camera_choices = PLATFORM_RESTROOM_VIEWS if self.platform else RESTROOM_VIEWS
        with self.room_lenses:
            ui.Label("区域视角", width=70)
            self.room_camera = ui.ComboBox(
                0, *(label for label, _ in self.room_camera_choices),
                tooltip=FREE_VIEW_HELP if self.platform else "")
        self.room_camera.model.add_item_changed_fn(self.change_room_camera)

    def change_room_camera(self, model, _item):
        if self.room_camera.enabled and self.in_bathroom():
            _, mode = self.room_camera_choices[model.get_item_value_model().as_int]
            if self.camera_mode != mode:
                self.choose_camera(mode)

    def build_observation(self):
        self.observation_group = ui.VStack(spacing=4, height=0, visible=False)
        with self.observation_group:
            self.observation_label = ui.Label("", height=30, word_wrap=True, name="camera")
            ui.ImageWithProvider(self.image_provider, height=145, fill_policy=ui.IwpFillPolicy.IWP_PRESERVE_ASPECT_FIT)

    def show(self, *_):
        self.window.visible = True
        self.window.focus()

    def toggle_layout(self):
        if self.hidden_editing_windows is None:
            titles = ("Content", "Isaac Sim Assets", "Console", "Property")
            self.hidden_editing_windows = [
                title for title in titles if (editor := ui.Workspace.get_window(title)) and editor.visible]
            for title in self.hidden_editing_windows:
                ui.Workspace.show_window(title, False)
            self.layout_button.text = "编辑布局"
        else:
            for title in self.hidden_editing_windows:
                ui.Workspace.show_window(title, True)
            self.hidden_editing_windows = None
            self.layout_button.text = "演示布局"

    def change_mode(self, model, _item):
        self.select_mode(MODES[model.get_item_value_model().as_int])

    def select_mode(self, mode):
        if self.platform or self.in_bathroom() or self.state not in ("ready", "parked", "finished") or self.mode == mode:
            return
        self.mode = mode
        self.destination = self.initial_dock()
        self.completed_items[:] = [key for key in self.step_keys() if key in self.finished_steps]
        if self.completed_items:
            self.set_state("parked", "已执行过此任务的步骤，复位后可重试")
        elif self.parked_at:
            self.set_state("parked", "机器人已停靠" + self.dock_label(self.parked_at) + "，可继续下一项任务")
        else:
            self.set_state("ready", "等候区就绪")

    def initial_dock(self):
        if self.mode == "clean" and self.in_bathroom() and self.room.focused:
            return self.room.focused.path
        return INITIAL_DOCK[self.mode]

    def step_keys(self):
        if self.mode == "clean" and self.in_bathroom():
            return self.cleaning_batch or tuple(self.room.selected_paths)
        return ITEMS[self.mode]

    def dock_label(self, destination):
        if destination in self.room.entries:
            return self.room.entries[destination].label
        return DOCKS[destination][0]

    def select_fixture(self, fixture):
        if self.mode != "clean" or self.state not in ("ready", "parked", "finished"):
            return
        self.cleaning_batch = ()
        self.destination = fixture.path
        self.completed_items[:] = [key for key in self.step_keys() if key in self.finished_steps]
        state = "parked" if self.parked_at else "ready"
        message = "再次点击已选编号可取消" if self.room.selected_paths else "点选要清洁的编号，可多选"
        self.set_state(state, message)
        if self.camera_mode in ("auto", "detail"):
            self.apply_camera(arrived=True, explicit=True)

    def refresh_controls(self):
        selectable = self.state in ("ready", "parked", "finished")
        if not self.platform:
            self.selector.enabled = selectable and not self.in_bathroom()
        else:
            self.state_label.text = {
                "loading": "加载中", "ready": "就绪", "driving": "行驶中", "working": "执行中",
                "picking": "执行中", "parked": "已停靠", "finished": "已完成", "resetting": "复位中",
                "error": "需要处理", "other": "场景不可用",
            }[self.state]
        bathroom = self.in_bathroom()
        room_active = bathroom and self.mode == "clean"
        keys = self.step_keys()
        self.room.refresh(room_active, selectable, self.finished_steps, keys)
        self.run_button.text = RUN_LABELS[self.mode]
        if room_active:
            count = len(self.room.selected_paths)
            self.run_button.text = f"开始清洁（{count} 处）" if count else "开始清洁"
        self.service.refresh()
        self.gamepad.refresh()
        if self.points:
            self.points.refresh(room_active and selectable)
        if hasattr(self, "xyz_read"):
            self.xyz_read.enabled = selectable and not self.service.extended and self.worker is None
            self.xyz_go.enabled = self.xyz_read.enabled and self.point_ready
            self.teach.refresh(self.xyz_read.enabled)
        overlapping = bool(self.finished_steps.intersection(keys))
        at_sorting = self.mode == "drive" and self.parked_at == "Sorting"
        self.run_button.enabled = (selectable and not self.manual_pose and not self.service.extended and not overlapping
                                   and not at_sorting and (not room_active or bool(self.room.selected_paths)))
        self.reset_button.enabled = self.state in BUSY | {"ready", "parked", "finished", "error"}
        self.overview_button.enabled = self.detail_button.enabled = self.reset_button.enabled
        if self.platform:
            self.free_view_button.enabled = self.reset_button.enabled
        self.hall_lenses.visible = not bathroom
        self.room_lenses.visible = bathroom
        self.room_camera.enabled = bathroom and self.reset_button.enabled
        sort = self.mode in ("full", "single")
        self.models.set_enabled(self.state in ("ready", "parked", "finished", "error")
                                or (self.state in BUSY and not sort))
        if sort and not self.models.ready:
            self.run_button.enabled = False
        self.observation_group.visible = sort and self.observation_available
        if not self.platform:
            self.shuffle_button.visible = sort
            self.shuffle_button.enabled = selectable and sort
        counter = "已入框" if sort else "已完成"
        self.count.text = f"{counter}  {len(self.completed_items)} / {len(keys)}" if keys else ""
        target = self.room.selected_paths[0] if room_active and self.room.selected_paths else self.destination
        self.drive_label.text = "底盘停靠 · " + self.dock_label(target)
        self.rows["drive"].visible = not room_active or bool(keys)
        docked = self.parked_at == target
        self.step_status["drive"].text = ("已停靠" if docked else "行驶中" if self.state == "driving"
                                          else "未完成" if self.state == "error" else "待进站")
        pending = next((key for key in keys if key not in self.completed_items), None)
        if room_active:
            self.fixture_step_label.text = "清洁 · " + self.dock_label(target)
        for row in STEP_TEXT:
            key = target if row == "selected_fixture" and room_active else row
            self.rows[row].visible = key in keys
            if key in self.completed_items:
                self.step_status[row].text = counter
            elif self.state in ("working", "picking") and key == pending:
                self.step_status[row].text = "执行中"
            else:
                self.step_status[row].text = "待执行"

    def set_state(self, state, message):
        self.state = state
        self.status.text = message
        self.refresh_controls()
        print(f"Task Control [{state}] {message}", flush=True)

    def clear_progress(self):
        self.point_ready = self.manual_pose = False
        self.cleaning_batch = ()
        self.room.selected_paths.clear()
        self.observation_available = False
        self.completed_items.clear()
        self.finished_steps.clear()
        self.visual_resets.clear()
        self.parked_at = None
        self.destination = self.initial_dock()

    def is_hall(self):
        if self.platform:
            return self.in_bathroom()
        stage = self.context.get_stage()
        return bool(stage and stage.GetRootLayer().realPath in (str(SCENE), str(BATHROOM)))

    def in_bathroom(self):
        stage = self.context.get_stage()
        return bool(stage and stage.GetRootLayer().realPath == str(BATHROOM))

    def sync_scene_mode(self):
        if self.realtime:
            self.rate_label.text = "实时倍率 --"
            self.realtime.bind(self.context.get_stage())
        self.reset_camera_choice()
        bathroom = self.in_bathroom()
        stage = self.context.get_stage() if bathroom else None
        if hasattr(self, "teach"):
            self.teach.bind("restroom" if bathroom else "three_zones")
        self.room.load(stage)
        self.service.bind(stage)
        if bathroom and self.model_frame_before_cleaning is None:
            self.model_frame_before_cleaning = self.models.frame.collapsed
            self.models.frame.collapsed = True
        elif not bathroom and self.model_frame_before_cleaning is not None:
            self.models.frame.collapsed = self.model_frame_before_cleaning
            self.model_frame_before_cleaning = None
        if bathroom:
            self.mode = "clean"
            self.overview = Sdf.Path("/World/Cameras/RestroomWide")
        else:
            self.overview = OVERVIEW
            if self.mode == "clean":
                self.mode = "full"
        self.destination = self.initial_dock()
        if not self.platform:
            self.selector.model.get_item_value_model().set_value(MODES.index(self.mode))

    def bind_camera_views(self):
        stage = self.context.get_stage() if self.is_hall() else None
        for monitor in self.camera_views.values():
            monitor.bind(stage)

    async def open_scene(self):
        for _ in range(10):
            await self.app.next_update_async()
        try:
            if not self.is_hall():
                stage = self.context.get_stage()
                if not self.platform and stage and stage.GetRootLayer().realPath:
                    self.set_state("other", "请打开任务大厅或独立卫生间")
                    return
                ok, error = await self.context.open_stage_async(str(BATHROOM))
                if not ok:
                    raise RuntimeError(error)
            for _ in range(5):
                await self.app.next_update_async()
            self.scene_id = self.context.get_stage_id()
            self.was_stopped = self.timeline.is_stopped()
            self.sync_scene_mode()
            self.bind_camera_views()
            if self.platform:
                self.apply_camera(arrived=False)
            else:
                self.window.deferred_dock_in("Stage", ui.DockPolicy.TARGET_WINDOW_IS_ACTIVE)
            self.set_state("ready", "点选要清洁的编号，可多选" if self.in_bathroom() else "等候区就绪")
        except Exception:
            logging.exception("Opening the task scene failed")
            self.set_state("other", "场景打开失败，请检查路径")

    def on_update(self, _):
        if self.platform:
            self.fit_window(self.window)
            # Kit appends the USD path on open and whenever the dirty flag changes.
            if self.window_title:
                self.window_title.set_title("")
        if self.state == "loading":
            return
        current_id = self.context.get_stage_id()
        if current_id != self.scene_id:
            self.models.close()
            self.models.status.text = "当前使用场景规则"
            if self.worker:
                self.worker.cancel()
            self.detail_viewport = None
            self.reset_camera_choice()
            self.clear_progress()
            self.scene_id = current_id
            self.layout_preview_pending = False
            self.sort_positions = None
            self.bind_camera_views()
            if self.is_hall():
                self.sync_scene_mode()
                if self.platform:
                    self.apply_camera(arrived=False)
                self.set_state("ready", "点选要清洁的编号，可多选" if self.in_bathroom() else "等候区就绪")
            else:
                self.service.bind(None)
                self.set_state("other", "请打开卫生间场景" if self.platform else "请打开任务大厅或独立卫生间")
        if self.service.extended and self.timeline.is_playing():
            self.timeline.pause()
        stopped = self.timeline.is_stopped()
        if self.layout_preview_pending and self.timeline.is_playing() and self.timeline.get_current_time() > 0:
            import omni.physics.tensors as tensors
            physics = tensors.create_simulation_view("numpy", stage_id=current_id)
            sorting_layout["place_layout"](self.context.get_stage(), self.sort_positions, physics)
            self.layout_preview_pending = False
        if stopped and not self.was_stopped and self.sort_positions and self.state == "ready":
            sorting_layout["place_layout"](self.context.get_stage(), self.sort_positions)
            self.layout_preview_pending = True
        if stopped and not self.was_stopped and (self.manual_pose and self.state == "ready" or self.state in BUSY | {"parked", "finished", "error"}):
            self.reset()
        self.was_stopped = stopped
        if self.realtime:
            self.realtime.update(self.timeline.is_playing(), self.rate_label)
        self.models.tick()
        self.scan_panel.tick()

    def start_selected(self):
        if self.service.extended:
            self.set_state(self.state, "请先推回检修抽屉")
            return
        if self.worker or not self.run_button.enabled or not self.is_hall():
            return
        if self.mode in ("full", "single") and self.models.client:
            missing = self.models.missing_classes(ITEMS[self.mode])
            if missing:
                names = "、".join(SORT_CLASSES[key][0] for key in missing)
                self.set_state(self.state, "当前模型词表缺少" + names + "，可更换模型或调整执行范围")
                return
        if self.mode == "clean" and self.in_bathroom():
            self.cleaning_batch = tuple(self.room.selected_paths)
            self.room.selected_paths.clear()
            self.completed_items.clear()
            self.room.focus(self.room.entries[self.cleaning_batch[0]])
        self.point_ready = False
        self.destination = self.initial_dock()
        self.set_state("driving", "准备执行任务")
        selected_model = self.models if self.mode in ("full", "single") and self.models.active else None
        self.worker = asyncio.ensure_future(self.run_task(self.scene_id, self.mode, selected_model))
        self.worker.add_done_callback(self.clear_worker)

    def start_classification(self):
        self.start_mode("full")

    def start_sorting(self):
        self.start_mode("single")

    def start(self):
        self.start_mode("drive")

    def start_mode(self, mode):
        if not self.platform and self.selector.enabled:
            self.selector.model.get_item_value_model().set_value(MODES.index(mode))
            self.start_selected()

    def clear_worker(self, task):
        if self.worker is task:
            self.worker = None
            self.refresh_controls()

    def reset_camera_choice(self):
        self.camera_mode = "auto"
        self.service.cancel_drag()
        self.room_camera.model.get_item_value_model().set_value(0)
        if self.platform:
            self.free_view_manipulator.visible = False

    def choose_camera(self, mode):
        self.camera_mode = mode
        if self.in_bathroom():
            index = next(i for i, (_, key) in enumerate(self.room_camera_choices) if key == mode)
            self.room_camera.model.get_item_value_model().set_value(index)
        self.apply_camera(arrived=self.parked_at == self.destination, explicit=True)
        self.service.cancel_drag()

    def show_free_camera(self, viewport):
        stage = self.context.get_stage()
        if self.free_camera_stage_id != self.scene_id or not stage.GetPrimAtPath(FREE_CAMERA):
            source = UsdGeom.Camera.Get(stage, viewport.camera_path or self.overview)
            if not source or source.GetProjectionAttr().Get() != UsdGeom.Tokens.perspective:
                source = UsdGeom.Camera.Get(stage, self.overview)
            time = viewport.time
            lens = source.GetCamera(time)
            focus = source.GetPrim().GetAttribute("omni:kit:centerOfInterest")
            center = focus.Get(time) if focus else None
            if not center or center.GetLength() < .001:
                eye = lens.transform.ExtractTranslation()
                down = lens.transform.TransformDir(Gf.Vec3d(0, 0, 1))[2]
                distance = max(1., min(7., (eye[2] - .6) / max(.1, down)))
                center = Gf.Vec3d(0, 0, -distance)
            # Seed only the session camera so Kit writes mouse movements to the session layer.
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                camera = UsdGeom.Camera.Define(stage, FREE_CAMERA)
                camera.SetFromCamera(lens)
                camera.GetPrim().CreateAttribute(
                    "omni:kit:centerOfInterest", Sdf.ValueTypeNames.Vector3d, custom=True).Set(center)
            self.free_camera_stage_id = self.scene_id
        viewport.camera_path = FREE_CAMERA
        self.detail_viewport = None
        self.free_view_manipulator.visible = True
        self.free_view_button.name = "selected"

    def apply_camera(self, arrived, explicit=False):
        viewport = self.scene_view.viewport_api if self.platform else get_active_viewport()
        if not viewport or not self.is_hall():
            return
        if self.platform:
            if self.camera_mode == "free":
                self.show_free_camera(viewport)
                return
            self.free_view_manipulator.visible = False
            self.free_view_button.name = ""
        room_cameras = {f.camera for f in self.room.entries.values() if f.camera}
        # Leave a camera selected directly in the viewport under the operator's control.
        owned_cameras = DETAIL_CAMERAS | set(RESTROOM_CAMERAS.values()) | room_cameras | {self.overview}
        if not self.platform and not explicit and self.camera_mode == "auto" and viewport.camera_path not in owned_cameras:
            return
        near = self.camera_mode == "detail" or (self.camera_mode == "auto" and arrived)
        fixture = self.room.entries.get(self.destination)
        if fixture:
            area = ("MenUrinals" if fixture.kind == "Urinal" else
                    fixture.wing + ("Wash" if fixture.kind == "Vanity" else "Stalls"))
            detail = fixture.camera or RESTROOM_CAMERAS[area]
        else:
            detail = DOCKS[self.destination][1]
        camera = detail if near else self.overview
        if fixture and self.camera_mode == "auto" and self.state == "driving" and not arrived:
            camera = RESTROOM_CAMERAS["SitePlan"]
        camera = RESTROOM_CAMERAS.get(self.camera_mode, camera)
        if self.context.get_stage().GetPrimAtPath(camera):
            viewport.camera_path = camera
            self.detail_viewport = viewport if camera != self.overview else None

    def restore_overview(self):
        if self.camera_mode == "free":
            return
        viewport = self.scene_view.viewport_api if self.platform else self.detail_viewport
        self.detail_viewport = None
        self.reset_camera_choice()
        task_cameras = DETAIL_CAMERAS | set(RESTROOM_CAMERAS.values()) | {f.camera for f in self.room.entries.values()}
        if viewport and (self.platform or viewport.camera_path in task_cameras):
            viewport.camera_path = self.overview

    def show_phase(self, message):
        if self.state in BUSY:
            self.set_state(self.state, message)
            if (self.camera_mode == "auto" and self.state == "working"
                    and self.destination in self.room.entries):
                viewport = self.scene_view.viewport_api if self.platform else get_active_viewport()
                if message.startswith("正在对准") and viewport:
                    if self.platform or viewport.camera_path in RESTROOM_CAMERAS.values() or any(
                            entry.camera == viewport.camera_path for entry in self.room.entries.values()):
                        viewport.camera_path = RESTROOM_CAMERAS["ToolRackCamera"]
                elif "正在调整" in message or "清洁完成" in message:
                    self.apply_camera(arrived=True)

    def show_observation(self, rgb, detections):
        if self.state not in BUSY or rgb is None:
            return
        height, width = rgb.shape[:2]
        rgba = np.empty((height, width, 4), dtype=np.uint8)
        rgba[:, :, :3] = rgb
        rgba[:, :, 3] = 255
        self.image_provider.set_bytes_data(rgba.reshape(-1).tolist(), [width, height])
        names = {key: name for key, (name, _) in SORT_CLASSES.items()}
        seen = "、".join(names[key] for key in names if key in detections)
        self.observation_label.text = "腕部相机 · 最近识别：" + (seen or "未发现目标")
        self.observation_available = True
        self.observation_group.visible = True

    def item_done(self, key, _result=None):
        if self.state in BUSY and key in self.step_keys() and key not in self.completed_items:
            self.completed_items.append(key)
            if key in self.cleaning_batch:
                self.finished_steps.add(key)
            self.refresh_controls()

    async def drive(self, destination, navigate, stage_id):
        self.require_running(stage_id)
        self.destination = destination
        if self.parked_at != destination:
            previous = self.parked_at
            self.parked_at = None
            self.set_state("driving", "正在前往" + self.dock_label(destination))
            self.apply_camera(arrived=False)
            if destination in self.room.entries:
                await navigate(destination, previous=previous)
            else:
                await navigate(destination)
            self.require_running(stage_id)
            self.parked_at = destination
        if self.mode != "drive":
            self.apply_camera(arrived=True)
        work = "picking" if self.mode in ("full", "single") else "working"
        self.set_state(work, "已停靠" + self.dock_label(destination))

    def require_running(self, stage_id):
        if self.context.get_stage_id() != stage_id or self.state not in BUSY or self.timeline.is_stopped():
            raise InterruptedError()

    async def run_task(self, stage_id, mode, selected_model=None):
        try:
            if self.context.get_stage_id() != stage_id or self.state not in BUSY:
                raise InterruptedError()
            if not self.timeline.is_playing():
                self.timeline.play()
            for _ in range(6):
                await self.app.next_update_async()
                self.require_running(stage_id)
            navigate = runpy.run_path(str(HALL / "station_navigation.py"))["drive_to"]

            async def drive_to(destination):
                await self.drive(destination, navigate, stage_id)

            if mode in ("clean", "tea"):
                name = "cleaning" if mode == "clean" else "tea"
                module = runpy.run_path(str(HALL / f"{name}_task.py"))
                self.visual_resets[mode] = module["reset_visuals"]
                if mode == "clean" and self.in_bathroom():
                    for path in self.cleaning_batch:
                        self.require_running(stage_id)
                        target = self.room.entries[path]
                        self.room.focus(target)
                        self.destination = path
                        self.set_state("driving", "准备清洁" + target.label)
                        await module["run_cleaning"](drive_to, self.show_phase, self.item_done, target_path=path,
                                                     point_controls=self.points)
                        if path not in self.finished_steps:
                            raise RuntimeError(target.label + "尚未完成，清洁已停止")
                    message = (f"已完成清洁，共 {len(self.cleaning_batch)} 处" if len(self.cleaning_batch) > 1
                               else target.label + "已清洁，可继续选择其他洁具")
                else:
                    await module["run_" + name](drive_to, self.show_phase, self.item_done)
                    message = "清洁完成，两处表面已擦拭" if mode == "clean" else "沏茶完成，茶杯已送达"
            else:
                await drive_to("Sorting")
                if mode == "drive":
                    self.set_state("parked", "已停靠分类工位")
                    return
                if selected_model is not None and not selected_model.ready:
                    raise RuntimeError("腕部模型已停止，请复位并重新加载")
                picker = runpy.run_path(str(HALL / "pick_red.py"))
                if mode == "full":
                    await picker["run_sorting"](on_phase=self.show_phase, on_item_done=self.item_done,
                                                on_observation=self.show_observation, model=selected_model)
                    message = "分类完成，五件物品均已在对应框内落稳"
                else:
                    await picker["run_pick"](on_phase=self.show_phase, item="bottle",
                                             on_observation=self.show_observation, model=selected_model)
                    self.item_done("bottle")
                    message = "瓶子已落稳在瓶子框内"
            self.require_running(stage_id)
            if self.completed_items != list(self.step_keys()):
                raise RuntimeError("任务步骤尚未全部完成")
            self.finished_steps.update(self.completed_items)
            self.set_state("finished", message)
        except (InterruptedError, asyncio.CancelledError):
            if self.state in BUSY and self.context.get_stage_id() == stage_id:
                self.reset()
        except Exception as error:
            logging.exception("Three-zone task failed")
            if self.context.get_stage_id() == stage_id and self.state != "resetting":
                message = str(error) if isinstance(error, RuntimeError) and str(error) else "任务未完成，请复位再试"
                self.set_state("error", message)

    def reset(self):
        if not self.reset_button.enabled or not self.is_hall():
            return
        self.set_state("resetting", "正在复位")
        asyncio.ensure_future(self.reset_scene(self.scene_id))

    async def reset_scene(self, stage_id):
        self.service.close()
        if hasattr(self, "teach"):
            self.teach.actual.text = "点击读取当前姿态"
            self.teach.note.text = self.teach.load_error or "复位后保留已记录点位"
        self.timeline.stop()
        job = self.worker
        if job is not None:
            job.cancel()
            try:
                await job
            except asyncio.CancelledError:
                pass
        for _ in range(4):
            await self.app.next_update_async()
        if self.context.get_stage_id() == stage_id:
            try:
                if self.sort_positions is not None:
                    sorting_layout["place_layout"](self.context.get_stage(), self.sort_positions)
                    self.layout_preview_pending = True
                for restore in self.visual_resets.values():
                    restore(self.context.get_stage())
            except Exception:
                logging.exception("Resetting task visuals failed")
                self.set_state("error", "复位失败，请再次复位")
                return
            self.restore_overview()
            self.clear_progress()
            self.set_state("ready", "点选要清洁的编号，可多选" if self.in_bathroom() else "等候区就绪")


panel = TaskPanel()
