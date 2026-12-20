"""Operator controls for one fixture/tool at a time. Preview lives in the session layer."""
import logging

import numpy as np
import omni.ui as ui
import omni.ui.scene as sc
from pxr import Sdf, Usd, UsdGeom

from cleaning_area import AreaMap, Overlay, LIVE

from cleaning_surface import WorkSurface
from cleaning_points import PointRoute, PointSettings, at

ROOT = Sdf.Path("/CleaningPointPreview")
TOOLS = {"vacuum": "吸尘", "brush": "刷洗", "spray": "喷水"}
BOWL_TOOLS = {"vacuum": "外壁吸尘", "brush": "内壁刷洗", "spray": "内壁冲洗"}


class PickPoint(sc.ClickGesture):
    def __init__(self, controls):
        super().__init__(mouse_button=0, modifiers=0)
        self.controls = controls

    def on_ended(self, *_):
        self.controls.pick(tuple(self.sender.gesture_payload.mouse))


class CleaningPointControls:
    def __init__(self, panel):
        self.panel = panel
        self.fixture = self.route = self.preview_stage = self.tracker = None
        self.overlay = self.preview_route = None
        self.live_surfaces = {}
        self.tool = "vacuum"
        self.editing = self.adding = False
        self.history = []
        self.index = 0
        self.request = None
        try:
            self.settings = PointSettings()
        except (OSError, ValueError):
            logging.exception("Cannot load cleaning point settings")
            self.settings = None

    def attach(self, viewport):
        self.viewport = viewport
        self.gesture = PickPoint(self)
        self.screen = sc.Screen(gesture=self.gesture, visible=False)

    def build(self):
        with ui.HStack(height=28, spacing=6):
            self.visibility = ui.CheckBox(width=20).model
            self.visibility.set_value(self.settings is None or self.settings.data['visible'])
            ui.Label("显示清扫区域", tooltip="蓝色为计划范围，绿色为工具实际扫过的范围")
            self.toggle_button = ui.Button("编辑清扫点", clicked_fn=self.toggle)
        self.visibility.add_value_changed_fn(self.change_visibility)
        self.group = ui.VStack(spacing=5, height=0, visible=False)
        with self.group:
            with ui.HStack(height=28, spacing=5):
                self.target = ui.Label("", width=155, name="secondary")
                self.buttons = {tool: ui.Button(label, clicked_fn=lambda k=tool: self.select(k))
                                for tool, label in TOOLS.items()}
            with ui.HStack(height=28, spacing=5):
                self.mix = ui.Button("自动路线 + 自定义点", clicked_fn=lambda: self.change("mix"))
                self.only = ui.Button("仅自定义点", clicked_fn=lambda: self.change("only"))
            with ui.HStack(height=28, spacing=5):
                self.prev = ui.Button("上一点", clicked_fn=lambda: self.step(-1))
                self.number = ui.Label("", alignment=ui.Alignment.CENTER)
                self.next = ui.Button("下一点", clicked_fn=lambda: self.step(1))
                self.insert = ui.Button("中间加点", clicked_fn=self.midpoint, tooltip="在本点与下一点之间沿原路线加点")
            with ui.HStack(height=30, spacing=5):
                self.add = ui.Button("点选添加", clicked_fn=self.arm_pick)
                self.delete = ui.Button("删除选中", clicked_fn=lambda: self.change("delete"))
                self.undo = ui.Button("撤销", clicked_fn=lambda: self.change("undo"))
                ui.Button("恢复默认", clicked_fn=lambda: self.change("reset"), tooltip="仅恢复当前编号和工具")
            self.note = ui.Label("", height=38, word_wrap=True, name="accent")

    def clear_live(self):
        stage = self.panel.context.get_stage()
        if stage and stage.GetPrimAtPath(LIVE):
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                stage.RemovePrim(LIVE)
        self.live_surfaces.clear()
        self.tracker = None

    def bind_tracker(self, tracker, entry, action, strokes, forward, origin, footprint):
        stage = tracker.stage
        surface = WorkSurface(stage, entry, action)
        area = AreaMap(stage, surface, strokes, forward, origin, footprint)
        # Exterior and interior can share one mesh. Preserve exterior
        # coverage while rinsing, replacing only the interior brush tint.
        region = 'outer' if action.tool == 'vacuum' else 'inner'
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            previous = self.live_surfaces.get(region)
            if previous:
                stage.RemovePrim(previous)
        path = LIVE.AppendChild(action.tool)
        self.live_surfaces[region] = path
        tracker.overlay = Overlay(stage, path, area, live=True)
        self.tracker = tracker
        self.set_live_visibility()

    def set_live_visibility(self):
        stage = self.panel.context.get_stage()
        if stage and stage.GetPrimAtPath(LIVE):
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                root = UsdGeom.Xform.Define(stage, LIVE)
                root.CreateVisibilityAttr().Set('inherited' if self.visibility.as_bool and not self.editing
                                                else 'invisible')

    def change_visibility(self, model):
        self.set_live_visibility()
        if not model.as_bool and self.editing:
            self.toggle()
        if self.settings:
            try:
                self.settings.save(visible=model.as_bool)
            except OSError:
                self.panel.status.text = "显示设置仅本次生效，文件写入失败"

    def refresh(self, editable):
        focus = self.panel.room.focused
        editable = bool(editable and focus and self.panel.worker is None and not self.panel.service.extended)
        self.toggle_button.enabled = editable
        if not editable:
            self.editing = False
        if self.panel.state in ("loading", "resetting", "other"):
            self.clear_live()
        self.screen.visible = self.group.visible = self.editing
        self.toggle_button.text = "结束编辑" if self.editing else "编辑清扫点"
        if self.editing:
            self.panel.service.handle_input.visible = False
            if self.fixture != focus:
                self.fixture = focus
                self.select("vacuum" if focus.kind == "Vanity" and self.tool == "brush" else self.tool)
        elif self.fixture:
            self.clear_preview()
            self.fixture = self.route = None
            self.history.clear()
            self.set_live_visibility()

    def toggle(self):
        if not self.editing and not self.toggle_button.enabled:
            return
        self.editing = not self.editing
        if self.editing:
            self.visibility.set_value(True)
            self.set_live_visibility()
            if self.panel.camera_mode != "free":
                self.panel.destination = self.panel.room.focused.path
                if self.panel.camera_mode == "auto":
                    self.panel.apply_camera(arrived=True, explicit=True)
                else:
                    self.panel.choose_camera("detail")
        self.panel.refresh_controls()

    def select(self, tool):
        if not self.editing:
            return
        self.tool = tool
        self.adding = False
        self.index = 0
        self.history.clear()
        self.target.text = self.fixture.label
        self.key = self.fixture.path + "/" + tool
        for key, button in self.buttons.items():
            button.text = (TOOLS if self.fixture.kind == "Vanity" else BOWL_TOOLS)[key]
            button.visible = key != "brush" or self.fixture.kind != "Vanity"
            button.name = "selected" if key == tool else "tab"
        self.clear_preview()
        self.route = self.action = self.surface = None
        try:
            from restroom_cleaning import cleaning_passes, frame_of, load
            stage = self.panel.context.get_stage()
            entry = stage.GetPrimAtPath(self.fixture.path)
            self.action = next(a for a in cleaning_passes(stage, entry) if a.tool == tool)
            if not self.settings:
                raise ValueError("清扫点配置读取失败")
            self.surface = WorkSurface(stage, entry, self.action)
            target, = entry.GetRelationship("cleaning:target").GetTargets()
            dock = frame_of(stage.GetPrimAtPath(target.AppendChild("Dock")))
            self.forward = dock[:3,0]
            self.origin = dock[:3,3] - .05*self.forward
            compact = self.fixture.kind == 'Vanity'
            if compact and tool == 'spray':
                self.origin = frame_of(stage.GetPrimAtPath(self.action.surface))[:3,3]
            self.footprint = load("restroom_tools")["cleaning_footprint"](tool, compact)
            self.route = PointRoute(self.action, self.settings.data['routes'].get(self.key), self.surface)
            self.draw()
        except Exception as exc:
            logging.exception("Cannot preview cleaning points")
            self.route = None
            self.draw(str(exc))

    def clear_preview(self):
        self.overlay = self.preview_route = None
        self.request = None
        stage = self.preview_stage
        if stage:
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                stage.RemovePrim(ROOT)
        self.preview_stage = None

    def draw(self, message=""):
        self.request = None
        items = self.route.items() if self.route else []
        self.index = min(max(0, self.index), max(0, len(items)-1))
        self.number.text = f"{self.index+1} / {len(items)}" if items else "无可用点"
        self.prev.enabled = self.index > 0
        self.next.enabled = self.index+1 < len(items)
        self.insert.enabled = self.next.enabled and items[self.index][0] == items[self.index+1][0]
        self.delete.enabled = bool(items)
        self.add.enabled = self.route is not None
        self.mix.enabled = self.only.enabled = self.route is not None
        self.mix.name = "selected" if self.route and not self.route.only else "tab"
        self.only.name = "selected" if self.route and self.route.only else "tab"
        self.add.name = "selected" if self.adding else "tab"
        self.add.text = "结束加点" if self.adding else "点选添加"
        self.undo.enabled = bool(self.history)
        self.note.text = message or "蓝色为计划区域，黄色为选中位置的覆盖范围。点击区域选点。"
        if not items:
            if self.route:
                self.note.text = ("请直接点击清扫面。加第一个点后才会保存此模式。"
                                  if self.adding else "请点选添加，或切换到自动路线。")
            self.clear_preview()
            return
        if self.preview_route is not self.route:
            self.clear_preview()
            stage = self.preview_stage = self.panel.context.get_stage()
            strokes, _ = self.route.compile()
            area = AreaMap(stage, self.surface, strokes, self.forward, self.origin, self.footprint)
            self.overlay = Overlay(stage, ROOT, area)
            self.preview_route = self.route
        self.overlay.update(items[self.index][2])
        if not message and self.surface.kind != 'Vanity':
            planned = self.overlay.area.area_fraction(measured=False)
            self.note.text = f"蓝色为计划区域，预计覆盖面积 {planned:.1%}。黄色为选中点的范围。"

    def step(self, direction):
        self.index += direction
        self.adding = False
        self.draw()

    def midpoint(self):
        if not self.editing or not self.insert.enabled:
            return
        a, b = self.route.items()[self.index:self.index+2]
        i = a[0]
        if i == -1:
            self.change("between", (a[2][:3]+b[2][:3])*.5)
            return
        row = at(self.action.strokes[i], self.route.arcs[i], [.5*(a[1]+b[1])])[0]
        self.change("insert", row[:3])

    def arm_pick(self):
        self.adding = not self.adding
        self.draw("请在当前工具的清扫面上单击。再次点击按钮取消。" if self.adding else "")

    def change(self, operation, xyz=None):
        if not self.editing or not self.settings or self.action is None or self.surface is None:
            return
        route = self.route
        before = route.record() if route else None
        try:
            if operation == "reset":
                route = PointRoute(self.action, surface=self.surface)
            elif operation == "undo":
                route = PointRoute(self.action, self.history[-1], self.surface)
            else:
                route = PointRoute(self.action, before, self.surface)
                if operation in ("only", "mix"):
                    route.only = operation == "only"
                    self.index = 0
                elif operation == "insert":
                    row = route.insert(xyz)
                elif operation in ("add", "between"):
                    pos = route.items()[self.index][1]+1 if operation == "between" else None
                    row = route.add(xyz, pos)
                else:
                    route.delete(self.index)
            if route.only and not route.manual:
                if operation == "only":
                    self.route = route
                    self.adding = True
                    self.draw()
                    return
                route.only = False
            route.compile()
            self.settings.save(key=self.key, route=route)
        except (OSError, ValueError, RuntimeError) as exc:
            self.note.text = str(exc)
            return
        if operation == "undo":
            self.history.pop()
        elif before:
            self.history.append(before)
        if operation in ("add", "between", "insert"):
            self.index = next(j for j, item in enumerate(route.items()) if item[2] is row or np.array_equal(item[2], row))
        self.route = route
        self.adding = operation == "add"
        if self.adding:
            self.draw("已保存，可继续点选。点击结束加点退出。")
            return
        self.draw("已删除。请检查更新后的路线。" if operation == "delete" else "")

    def pick(self, mouse):
        if not self.editing or not self.route:
            return
        pixel, inside = self.viewport.map_ndc_to_texture_pixel(mouse)
        if not inside:
            return
        token = self.request = object()
        camera = self.viewport.camera_path

        def picked(path, position, *_):
            if token is not self.request or self.viewport.camera_path != camera or not self.editing:
                return
            self.request = None
            if not path or position is None:
                self.note.text = "请点击当前洁具的清扫面"
                return
            self.hit(str(path), np.asarray(position, dtype=float))

        self.viewport.request_query(pixel, picked, query_name="restroom-cleaning-point")

    def hit(self, path, position):
        marker = Sdf.Path(path).HasPrefix(ROOT)
        if not marker and path not in self.surface.paths:
            prim = self.panel.context.get_stage().GetPrimAtPath(path)
            if prim and prim.GetAttribute("cleaning:sourceSurface").Get() in self.surface.paths:
                path = self.action.surface
        if not marker and path not in self.surface.paths:
            self.note.text = "请点击当前工具对应的清扫面"
            return
        if self.adding:
            # Overlay hits are projected back to the underlying work surface.
            self.change("add", position)
        else:
            distances = [np.linalg.norm(item[2][:3]-position) for item in self.route.items()]
            if not distances:
                self.note.text = "请先点选添加"
                return
            if not marker and min(distances) > .024:
                # Translucent overlays may pick the porcelain underneath.
                gap, tile = self.overlay.area.tree.query(position)
                if gap > .008 or not self.overlay.area.plan[tile]:
                    self.note.text = "请点击清扫区域或使用点选添加"
                    return
            self.index = int(np.argmin(distances))
            self.draw()
