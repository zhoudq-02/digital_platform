"""Operator view for the cleaning robot. Task execution is owned by TaskPanel."""
from contextlib import contextmanager

import omni.ui as ui
import omni.ui.scene as sc
from omni.kit.mainwindow import get_main_window
from omni.kit.manipulator.camera import ViewportCameraManipulator
from omni.kit.widget.viewport import ViewportWidget
from scan_panel import ScanPanel
from pad_panel import GamepadPanel
from motion_speeds import build_controls as build_speed_controls


def color(hex_rgb):
    """Kit colors use ABGR byte order."""
    rgb = bytes.fromhex(hex_rgb)
    return int.from_bytes(rgb + b"\xff", "little")


BACKGROUND = color("101a23")
SURFACE = color("192934")
EDGE = color("34505e")
TEXT = color("edf4f4")
SOFT = color("b5c8ce")
MINT = color("86e3cf")
STYLE = {
    "ScrollingFrame": {"background_color": SURFACE},
    "Label": {"font_size": 16, "color": TEXT},
    "Label::brand": {"font_size": 25},
    "Label::section": {"font_size": 18},
    "Label::camera": {"font_size": 15, "color": SOFT},
    "Label::secondary": {"font_size": 15, "color": SOFT},
    "Label::accent": {"font_size": 16, "color": MINT},
    "Button": {"background_color": color("2a414f"), "border_radius": 4},
    "Button:hovered": {"background_color": color("385565")},
    "Button:disabled": {"background_color": color("253742")},
    "Button.Label": {"font_size": 16, "color": TEXT},
    "Button.Label:disabled": {"color": SOFT},
    "Button::selected": {"background_color": color("275c59"), "border_color": MINT, "border_width": 1},
    "Button::primary": {"background_color": color("217d72"), "border_radius": 5},
    "Button::primary:hovered": {"background_color": color("278f82")},
    "Button::primary:disabled": {"background_color": color("354852")},
    "ComboBox": {"background_color": color("2a414f"), "color": TEXT, "font_size": 16},
}


@contextmanager
def card(*, height=ui.Fraction(1), width=ui.Fraction(1)):
    with ui.ZStack(height=height, width=width):
        ui.Rectangle(style={"background_color": SURFACE, "border_radius": 7})
        with ui.HStack():
            ui.Spacer(width=16)
            with ui.VStack():
                ui.Spacer(height=12)
                yield
                ui.Spacer(height=12)
            ui.Spacer(width=16)


def show_workspace(window):
    """This launch has its own non-persistent workspace; the editor runs separately."""
    main = get_main_window()
    main.get_main_menu_bar().visible = False
    main.get_status_bar_frame().visible = False
    for other in ui.Workspace.get_windows():
        if other.visible and other.title not in ("DockSpace", window.title):
            other.visible = False
    window.focus()


def fill_window(window):
    width = ui.Workspace.get_main_window_width()
    height = ui.Workspace.get_main_window_height()
    if width > 0 and height > 0 and (window.width != width or window.height != height):
        window.width, window.height = width, height
    if window.position_x or window.position_y:
        window.position_x = window.position_y = 0


def build(panel, title):
    flags = (ui.WINDOW_FLAGS_NO_TITLE_BAR | ui.WINDOW_FLAGS_NO_SCROLLBAR | ui.WINDOW_FLAGS_NO_DOCKING
             | ui.WINDOW_FLAGS_NO_MOVE | ui.WINDOW_FLAGS_NO_RESIZE)
    panel.window = ui.Window(title, flags=flags, raster_policy=ui.RasterPolicy.NEVER)
    fill_window(panel.window)
    panel.window.frame.set_style(STYLE)
    with panel.window.frame, ui.ZStack():
        ui.Rectangle(style={"background_color": BACKGROUND})
        with ui.HStack():
            ui.Spacer(width=18)
            with ui.VStack(spacing=10):
                ui.Spacer(height=2)
                with ui.HStack(height=48, spacing=8):
                    ui.Label(title, name="brand")
                with ui.HStack(spacing=12):
                    with ui.VStack(spacing=10, width=ui.Fraction(2)):
                        with card(height=ui.Fraction(2)):
                            with ui.HStack(height=34):
                                ui.Label("场景视图", name="section")
                                panel.build_lens_controls()
                            ui.Spacer(height=5)
                            with ui.ZStack():
                                panel.scene_view = ViewportWidget(camera_path=str(panel.overview),
                                                                  resolution=(1280, 720))
                                panel.viewport_input = sc.SceneView(
                                    aspect_ratio_policy=sc.AspectRatioPolicy.STRETCH)
                            viewport = panel.scene_view.viewport_api
                            with panel.viewport_input.scene:
                                panel.free_view_manipulator = ViewportCameraManipulator(
                                    viewport, bindings="/exts/omni.kit.viewport.window/bindings/camera")
                                panel.free_view_manipulator.visible = False
                                panel.service.build_viewport_handle(viewport)
                                panel.points.attach(viewport)
                            viewport.add_scene_view(panel.viewport_input)
                        with card():
                            panel.build_cameras(ui.Fraction(1))
                    with card(width=ui.Fraction(1)):
                        with ui.ScrollingFrame(horizontal_scrollbar_policy=ui.ScrollBarPolicy.SCROLLBAR_ALWAYS_OFF):
                            with ui.VStack(spacing=8, height=0):
                                with ui.HStack(height=24):
                                    ui.Label("任务控制", name="secondary")
                                    if panel.realtime:
                                        panel.rate_label = ui.Label("实时倍率 --", name="secondary", width=140)
                                    panel.state_label = ui.Label("", alignment=ui.Alignment.RIGHT_CENTER, name="accent")
                                ui.Label("模拟清洁", name="section", height=32)
                                panel.room.build()
                                panel.points.build()
                                panel.models.build()
                                panel.status = ui.Label("", height=44, word_wrap=True, name="accent")
                                panel.run_button = ui.Button("", name="primary", height=42, clicked_fn=panel.start_selected)
                                panel.reset_button = ui.Button("复位到等候区", height=32, clicked_fn=panel.reset)
                                panel.service.build()
                                panel.gamepad = GamepadPanel(panel)
                                panel.scan_panel = ScanPanel(panel)
                                panel.build_moveit()
                                panel.speed_models = build_speed_controls()
                                ui.Spacer(height=5)
                                ui.Line(height=1, style={"color": EDGE})
                                panel.build_progress()
                                panel.build_observation()
                ui.Spacer(height=3)
            ui.Spacer(width=18)
    show_workspace(panel.window)
