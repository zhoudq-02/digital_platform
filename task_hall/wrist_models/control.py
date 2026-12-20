"""Model selection, paired-frame inference, and the operator's wrist view."""
import asyncio
from pathlib import Path
import time

import omni.ui as ui

from .client import ModelClient, OPTIONS
from .prompts import DEFAULT_TEXT_PROMPTS, parse_prompts, uses_text_prompts
from .results import category, overlay


class WristModels:
    def __init__(self, panel):
        self.panel = panel
        self.client = None
        self.active = None
        self.ready = True
        self.revision = 0
        self.confidence = .35
        self.preview_job = None
        self.lock = asyncio.Lock()
        self.last_preview = 0.

    def build(self):
        self.frame = ui.CollapsableFrame("腕部视觉模型", collapsed=False)
        with self.frame, ui.VStack(spacing=4, height=0):
            self.selector = ui.ComboBox(len(OPTIONS) - 1, *(title for title, _ in OPTIONS), height=28)
            self.prompt_row = ui.VStack(height=0, spacing=2, visible=False)
            with self.prompt_row:
                ui.Label("文字类别（英文，逗号分隔）", height=19)
                self.prompt_text = ui.StringField(height=25)
                self.prompt_text.model.set_value(DEFAULT_TEXT_PROMPTS)
            with ui.HStack(height=28, spacing=4):
                ui.Label("置信度", width=55)
                self.threshold = ui.FloatDrag(min=.05, max=1., step=.01, width=60)
                self.threshold.model.set_value(self.confidence)
                self.button = ui.Button("加载模型", clicked_fn=self.apply)
            self.status = ui.Label("当前使用场景规则", height=36, word_wrap=True, name="camera")
        self.selector.model.add_item_changed_fn(lambda *_: self.option_changed())
        self.option_changed()

    def option_changed(self):
        filename = OPTIONS[self.selector.model.get_item_value_model().as_int][1]
        self.prompt_row.visible = bool(filename and uses_text_prompts(filename))
        self.button.text = "加载模型" if filename else "使用场景规则"

    def set_enabled(self, enabled):
        for widget in (self.selector, self.threshold, self.prompt_text, self.button):
            widget.enabled = enabled

    def close(self):
        self.revision += 1
        if self.client is not None:
            self.client.close()
            self.client = None
        self.panel.camera_views["wrist"].show_overlay(None)
        self.active = None
        self.ready = True

    def apply(self):
        if not self.button.enabled or not self.panel.is_hall():
            return
        index = self.selector.model.get_item_value_model().as_int
        title, filename = OPTIONS[index]
        prompts = self.prompt_text.model.as_string
        try:
            if filename and uses_text_prompts(filename):
                prompts = ",".join(parse_prompts(prompts))
            conf = self.threshold.model.as_float
            if not .05 <= conf <= 1:
                raise ValueError("置信度范围为 0.05 到 1")
        except ValueError as exc:
            self.status.text = str(exc)
            return
        self.close()
        self.confidence = conf
        self.active = filename
        self.ready = filename is None
        self.panel.refresh_controls()
        if filename is None:
            self.status.text = "当前使用场景规则"
            return
        self.status.text = "正在加载 " + title
        asyncio.ensure_future(self.load(filename, prompts, self.revision))

    async def load(self, filename, prompts, revision):
        if revision != self.revision:
            return
        try:
            client = ModelClient(filename, prompts)
            self.client = client
            await asyncio.get_running_loop().run_in_executor(None, client.load)
            if revision != self.revision:
                return
            self.status.text = f"{Path(filename).stem} · 已加载，等候腕部图像"
            self.ready = True
        except Exception as error:
            if revision == self.revision:
                self.failed(error)
        if revision == self.revision:
            self.panel.refresh_controls()

    def failed(self, error):
        self.close()
        # Keep task inference disabled until a valid model or rules are explicitly applied.
        self.ready = False
        self.status.text = "识别失败：" + (str(error).strip() or type(error).__name__).splitlines()[0][:180]
        self.panel.refresh_controls()

    def missing_classes(self, required):
        if self.client is None:
            return []
        known = {category(name) for name in self.client.info.get("names", {}).values()}
        return [name for name in required if name not in known]

    async def infer(self, rgb):
        revision = self.revision
        client = self.client
        async with self.lock:
            if revision != self.revision or not self.ready or client is None:
                raise RuntimeError("腕部模型已切换或停止")
            # Cancelling a Kit task does not cancel the blocking socket call in its thread.
            # Retain exclusive access until its response is drained.
            future = asyncio.get_running_loop().run_in_executor(None, client.infer, rgb, self.confidence)
            try:
                data = await asyncio.shield(future)
            except asyncio.CancelledError:
                try:
                    await future
                except Exception:
                    pass
                raise
            if revision != self.revision:
                raise RuntimeError("腕部模型已切换或停止")
            return data

    def tick(self):
        if (not self.ready or self.client is None or self.lock.locked()
                or (self.preview_job and not self.preview_job.done())
                or time.monotonic() - self.last_preview < .16):
            return
        self.last_preview = time.monotonic()
        self.preview_job = asyncio.ensure_future(self.preview(self.revision))

    async def preview(self, revision):
        stage_id = self.panel.context.get_stage_id()
        try:
            try:
                rgb = await self.panel.camera_views["wrist"].capture_rgb()
            except asyncio.TimeoutError:
                if revision == self.revision:
                    self.status.text = "已加载，等待腕部相机画面"
                return
            if rgb is None or revision != self.revision or stage_id != self.panel.context.get_stage_id():
                return
            data = await self.infer(rgb)
            if revision != self.revision or stage_id != self.panel.context.get_stage_id():
                return
            objects = data["detections"]
            self.panel.camera_views["wrist"].show_overlay(overlay(rgb, objects))
            self.status.text = (f"{Path(self.active).stem} · {len(objects)} 个目标 · "
                                f"{data['inference_ms']:.0f} ms")
        except Exception as error:
            if revision == self.revision:
                self.failed(error)
