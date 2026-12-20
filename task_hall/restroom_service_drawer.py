"""Operate the chassis service drawer while the restroom robot is idle."""
from math import isfinite

import omni.ui as ui
import omni.ui.scene as sc
from pxr import Gf, Sdf, Usd, UsdGeom


CHASSIS = Sdf.Path("/World/Robot/Base/chassis")
ACCESS = CHASSIS.AppendPath("EquipmentCabinet/ServiceAccess")
CAMERA = "CabinetServiceCamera"
TRANSLATE = "xformOp:translate:service"
SLIDE_AXIS = Gf.Vec3d(-1., 0., 0.)
IDLE_STATES = ("ready", "parked", "finished", "error")


class ServiceDrawer:
    """Move the carrier, tanks and extensions together along the chassis rails."""

    @classmethod
    def find(cls, stage):
        prim = stage.GetPrimAtPath(ACCESS.AppendChild("Drawer"))
        if not prim:
            return None
        travel = prim.GetAttribute("service:travel")
        distance = travel.Get() if travel else None
        if distance is None or not isfinite(distance) or distance <= 0.:
            return None
        drawer = cls(stage, prim, distance)
        if not drawer.handle or not drawer.handle_center or not all((*drawer.transforms, *drawer.disconnects)):
            return None
        return drawer

    def __init__(self, stage, prim, travel):
        self.stage = stage
        self.travel = float(travel)
        cabinet = stage.GetPrimAtPath(ACCESS.GetParentPath())
        self.scale = UsdGeom.Xformable(cabinet).GetLocalTransformation().TransformDir(-SLIDE_AXIS).GetLength()
        self.handle = prim.GetChild("Handle")
        self.handle_center = prim.GetChild("HandleTarget")
        carriers = (
            prim,
            stage.GetPrimAtPath(CHASSIS.AppendChild("WaterTank")),
            stage.GetPrimAtPath(CHASSIS.AppendPath("VacuumAssembly/DustBin")),
            stage.GetPrimAtPath(ACCESS.AppendChild("RailExtension")),
        )
        self.transforms = tuple(carrier.GetAttribute(TRANSLATE) if carrier else None
                                for carrier in carriers)
        disconnect_paths = ("VacuumAssembly/IntakeLine", "VacuumAssembly/FilterDuct/FlangedPort")
        self.disconnects = tuple(stage.GetAttributeAtPath(CHASSIS.AppendPath(path).AppendProperty(TRANSLATE))
                                 for path in disconnect_paths)

    @property
    def extension(self):
        return -self.transforms[0].Get()[0] * self.scale

    def set_extension(self, distance):
        if not isfinite(distance):
            return
        distance = min(max(float(distance), 0.), self.travel)
        disconnected = distance > 0.
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()), Sdf.ChangeBlock():
            self.disconnects[0].Set(Gf.Vec3d(0., -.037 if disconnected else 0., 0.))
            self.disconnects[1].Set(Gf.Vec3d(0., .014 if disconnected else 0., 0.))
            for translate, ratio in zip(self.transforms, (1., 1., 1., .5)):
                translate.Set(SLIDE_AXIS * (distance * ratio / self.scale))

    def rail(self):
        cache = UsdGeom.XformCache()
        chassis = cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(CHASSIS))
        point = cache.GetLocalToWorldTransform(self.handle_center).ExtractTranslation()
        return point, chassis.TransformDir(SLIDE_AXIS).GetNormalized()


def rail_coordinate(matrix, mouse, origin, axis):
    """Find the closest point on the rail to the cursor's world ray."""
    near = matrix.Transform(Gf.Vec3d(mouse[0], mouse[1], -1.))
    far = matrix.Transform(Gf.Vec3d(mouse[0], mouse[1], 1.))
    ray = (far - near).GetNormalized()
    alignment = Gf.Dot(axis, ray)
    parameter = 1. - alignment * alignment
    if parameter < .015:
        return None
    delta = near - origin
    return (Gf.Dot(axis, delta) - alignment * Gf.Dot(ray, delta)) / parameter


def drag_projection(inverse_view, mouse, origin, axis):
    """Measure cursor displacement on the drawer rail, in metres."""
    start = rail_coordinate(inverse_view, mouse, origin, axis)
    if start is not None:
        def from_rail(cursor):
            current = rail_coordinate(inverse_view, cursor, origin, axis)
            return None if current is None else current - start

        return from_rail

    # Facing the handle straight on gives the rail almost no screen length.
    # A downward screen drag then draws the handle toward the operator.
    projected = inverse_view.GetInverse().Transform(origin)
    above = inverse_view.Transform(projected + Gf.Vec3d(0., 1., 0.))
    metres_per_ndc = (above - origin).GetLength()
    return lambda cursor: (mouse[1] - cursor[1]) * metres_per_ndc


class HandleDrag(sc.DragGesture):
    def __init__(self, controls):
        super().__init__(mouse_button=0, modifiers=0, check_mouse_moved=True)
        self.controls = controls
        self.cancel()

    def cancel(self):
        self.request = None
        self.drag = None
        self.mouse = None

    def on_began(self, *_):
        self.cancel()
        if not self.controls.editable:
            return
        viewport = self.controls.viewport
        mouse = tuple(self.sender.gesture_payload.mouse)
        pixel, inside = viewport.map_ndc_to_texture_pixel(mouse)
        if not inside:
            return
        drawer = self.controls.drawer
        camera = viewport.camera_path
        inverse_view = viewport.ndc_to_world
        extension = drawer.extension
        center, axis = drawer.rail()
        self.mouse = mouse
        request = self.request = object()

        def picked(path, position, *_):
            if self.request is not request:
                return
            self.request = None
            if (not self.controls.editable or self.controls.drawer is not drawer
                    or viewport.camera_path != camera or not path
                    or Sdf.Path(path) != drawer.handle.GetPath()):
                return
            grab = center
            if position is not None and all(isfinite(value) for value in position):
                grab = Gf.Vec3d(*position)
            project = drag_projection(inverse_view, mouse, grab, axis)
            self.drag = (drawer, camera, extension, project)
            self._apply()

        viewport.request_query(pixel, picked, query_name="restroom-drawer-handle")

    def on_changed(self, *_):
        self.mouse = tuple(self.sender.gesture_payload.mouse)
        self._apply()

    def _apply(self):
        if self.drag is None:
            return
        drawer, camera, extension, project = self.drag
        if (not self.controls.editable or self.controls.drawer is not drawer
                or self.controls.viewport.camera_path != camera):
            self.cancel()
            return
        delta = project(self.mouse)
        if delta is not None:
            self.controls.set_extension(extension + delta, focus_camera=False)

    def on_ended(self, *_):
        self.cancel()


class ServiceControls:
    def __init__(self, panel):
        self.panel = panel
        self.drawer = None
        self.viewport = None
        self.handle_input = None
        self.updating_model = False

    @property
    def editable(self):
        return bool(self.drawer and self.panel.state in IDLE_STATES and self.panel.worker is None)

    @property
    def extended(self):
        return bool(self.drawer and self.drawer.extension > 0.)

    def build(self):
        self.group = ui.VStack(spacing=4, height=64, visible=False)
        with self.group:
            with ui.HStack(height=28, spacing=5):
                ui.Label("后部检修", width=82)
                self.view_button = ui.Button("看车尾", clicked_fn=lambda: self.panel.choose_camera(CAMERA))
                self.travel_button = ui.Button("拉出", clicked_fn=self.toggle)
            with ui.HStack(height=28, spacing=5):
                self.position = ui.Label("0 毫米", width=82)
                self.model = ui.SimpleFloatModel(0.)
                self.slider = ui.FloatSlider(self.model, min=0., max=100., step=1., format="%.0f%%",
                                             tooltip="拖动滑条调整抽屉位置")
        self.model.add_value_changed_fn(self.change)

    def build_viewport_handle(self, viewport):
        self.viewport = viewport
        self.gesture = HandleDrag(self)
        self.handle_input = sc.Screen(gesture=self.gesture, visible=False)

    def bind(self, stage):
        self.cancel_drag()
        self.drawer = ServiceDrawer.find(stage) if stage else None

    def cancel_drag(self):
        if self.handle_input is not None:
            self.gesture.cancel()

    def toggle(self):
        if self.editable:
            self.set_extension(0. if self.extended else self.drawer.travel)

    def change(self, model):
        if self.editable and not self.updating_model:
            self.set_extension(self.drawer.travel * model.as_float / 100.)

    def set_extension(self, distance, *, focus_camera=True):
        if not self.editable or not isfinite(distance):
            return
        distance = min(max(distance, 0.), self.drawer.travel)
        if distance == self.drawer.extension:
            return
        # Catch the mechanical stops even when the mouse ends a fraction short.
        if distance < .001:
            distance = 0.
        elif self.drawer.travel - distance < .001:
            distance = self.drawer.travel
        if distance == self.drawer.extension:
            return
        if self.panel.timeline.is_playing():
            self.panel.timeline.pause()
        if focus_camera:
            self.cancel_drag()
            if self.panel.camera_mode != CAMERA:
                self.panel.choose_camera(CAMERA)
        self.drawer.set_extension(distance)
        self.panel.refresh_controls()

    def close(self):
        self.cancel_drag()
        if self.extended:
            self.drawer.set_extension(0.)

    def refresh(self):
        self.group.visible = self.drawer is not None
        self.view_button.enabled = self.drawer is not None
        self.travel_button.enabled = self.slider.enabled = self.editable
        self.travel_button.text = "推回" if self.extended else "拉出"
        distance = self.drawer.extension if self.drawer else 0.
        self.position.text = f"{distance * 1000:.0f} 毫米"
        percent = 100. * distance / self.drawer.travel if self.drawer else 0.
        if abs(percent - self.model.as_float) > .0001:
            self.updating_model = True
            try:
                self.model.set_value(percent)
            finally:
                self.updating_model = False
        if self.handle_input is not None:
            self.handle_input.visible = self.editable
            if not self.editable:
                self.cancel_drag()
