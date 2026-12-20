"""Live RTX camera textures for the task panel, independent of the selected viewport."""
import asyncio
import ctypes
import logging
import numpy as np
from uuid import uuid4

from carb.eventdispatcher import get_eventdispatcher
import omni.hydratexture
from omni.kit.hydra_texture import create_hydra_texture
import omni.ui as ui
from omni.kit.renderer_capture import acquire_renderer_capture_interface
from pxr import UsdGeom

_capsule_pointer = ctypes.PYFUNCTYPE(ctypes.c_void_p, ctypes.py_object, ctypes.c_char_p)(
    ("PyCapsule_GetPointer", ctypes.pythonapi))


class CameraMonitor:
    def __init__(self, frame, path, resolution=(384, 288)):
        self.frame = frame
        self.path = path
        self.default_resolution = self.resolution = resolution
        self.texture = None
        self._observer = None
        self.capture_request = None
        self._provider = ui.ImageProvider()
        with frame, ui.ZStack():
            self.image = ui.ImageWithProvider(
                self._provider, fill_policy=ui.IwpFillPolicy.IWP_PRESERVE_ASPECT_FIT, visible=False)
            self.overlay_provider = ui.ByteImageProvider()
            self.overlay = ui.ImageWithProvider(self.overlay_provider, visible=False,
                fill_policy=ui.IwpFillPolicy.IWP_PRESERVE_ASPECT_FIT)
            self._message = ui.Label("等待场景", alignment=ui.Alignment.CENTER)

    def bind(self, stage):
        self.close()
        if stage is None:
            return
        prim = stage.GetPrimAtPath(self.path)
        if not prim or not prim.IsA(UsdGeom.Camera):
            self._message.text = "未找到相机"
            return
        self.resolution = tuple(prim.GetAttribute("calibration:imageSize").Get() or self.default_resolution)
        self._message.text = "正在加载画面"
        try:
            self.texture = create_hydra_texture(
                "TaskCamera_" + uuid4().hex[:12], *self.resolution,
                usd_camera_path=self.path, is_async=False,
            )
            self._observer = get_eventdispatcher().observe_event(
                observer_name="Task camera " + self.path,
                event_name=omni.hydratexture.GLOBAL_EVENT_DRAWABLE_CHANGED,
                filter=self.texture.get_event_key(),
                on_event=self._on_drawable,
            )
        except RuntimeError:
            self.close()
            self._message.text = "相机画面不可用"
            logging.exception("Could not start camera preview for %s", self.path)

    def _on_drawable(self, event):
        # The renderer owns this GPU texture. Bind it while its frame handle is valid.
        texture = self.texture
        if not texture or texture.camera_path != self.path:
            return
        aovs = texture.get_aov_info(event["result_handle"], "", True)
        if not aovs:
            return
        resource = aovs[0]["texture"]["rp_resource"]
        if resource:
            if self.capture_request is not None:
                request, self.capture_request = self.capture_request, None
                if not request.done():
                    self.read_pixels(resource, request)
            self._provider.set_image_data(resource)
            if not self.image.visible:
                self.image.visible = True
                self._message.visible = False

    async def capture_rgb(self):
        # Read the same LDR render target shown in the wrist tile, even before Play.
        request = asyncio.get_running_loop().create_future()
        self.capture_request = request
        try:
            return await asyncio.wait_for(request, timeout=6)
        finally:
            if self.capture_request is request:
                self.capture_request = None

    def read_pixels(self, resource, request):
        def deliver(rgb):
            if not request.done():
                request.set_result(rgb)

        def captured(buffer, size, width, height, texture_format):
            rgb = None
            if width > 0 and height > 0 and size == width * height * 4:
                pointer = _capsule_pointer(buffer, None)
                if pointer:
                    raw = ctypes.string_at(pointer, size)
                    rgba = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 4)
                    rgb = rgba[:, :, :3]
                    if "B8G8R8A8" in str(texture_format).upper() or "BGRA" in str(texture_format).upper():
                        rgb = rgb[:, :, ::-1]
                    rgb = np.ascontiguousarray(rgb)
            request.get_loop().call_soon_threadsafe(deliver, rgb)

        acquire_renderer_capture_interface().capture_next_frame_rp_resource_callback(captured, resource)

    def show_overlay(self, rgb):
        if rgb is None:
            self.overlay.visible = False
            return
        height, width = rgb.shape[:2]
        rgba = np.empty((height, width, 4), dtype=np.uint8)
        rgba[:, :, :3], rgba[:, :, 3] = rgb, 255
        self.overlay_provider.set_bytes_data(rgba.reshape(-1).tolist(), [width, height])
        self.overlay.visible = True
        self._message.visible = False

    def close(self):
        request, self.capture_request = self.capture_request, None
        if request is not None and not request.done():
            request.set_result(None)
        self.show_overlay(None)
        if self._observer:
            self._observer.reset()
            self._observer = None
        if self.texture:
            self.texture.updates_enabled = False
            self.texture = None
        self.image.visible = False
        self._message.text = "等待场景"
        self._message.visible = True
