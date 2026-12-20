"""A local RGB inference worker. Kit and PyTorch use independent interpreters."""
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time

import numpy as np

from .protocol import receive, send

MODEL_DIR = Path(__file__).resolve().parents[2] / "model"
OPTIONS = (
    ("训练模型 · 五类分拣", "Categorization&Picking.pt"),
    ("YOLO26x-seg · 通用分割", "yolo26x-seg.pt"),
    ("SAM 3 · 文字分割", "sam3.pt"),
    ("YOLOE-26x · 文字分割", "yoloe-26x-seg.pt"),
    ("YOLOE-26x · 免提示分割", "yoloe-26x-seg-pf.pt"),
    ("场景规则 · 原有演示", None),
)


class ModelClient:
    def __init__(self, filename, prompts):
        worker = Path(__file__).with_name("worker.py")
        python = Path(os.environ.get("DIGITAL_VISION_PYTHON", Path.home() / "anaconda3/envs/yolo/bin/python"))
        weight = MODEL_DIR / filename
        if not python.is_file() or not weight.is_file():
            raise RuntimeError(f"找不到推理环境或权重：{python}，{weight}")
        env = os.environ.copy()
        # Kit's bundled CPython, C++ and CUDA libraries must not enter the PyTorch process.
        for key in ("PYTHONHOME", "PYTHONPATH", "LD_LIBRARY_PATH", "LD_PRELOAD", "VIRTUAL_ENV"):
            env.pop(key, None)
        env["PATH"] = str(python.parent) + os.pathsep + env.get("PATH", "")
        env["YOLO_AUTOINSTALL"] = "false"
        self.socket, child = socket.socketpair()
        self.log = tempfile.TemporaryFile()
        self.sequence = 0
        self.filename = filename
        self.info = {}
        try:
            self.process = subprocess.Popen(
                [str(python), "-u", str(worker), "--serve", "--fd", str(child.fileno()),
                 "--model", str(weight), "--device", "auto", "--text-prompts", prompts],
                cwd=MODEL_DIR, env=env, pass_fds=(child.fileno(),), stdout=self.log, stderr=self.log)
        except BaseException:
            self.socket.close()
            self.log.close()
            raise
        finally:
            child.close()
        self.socket.settimeout(.3)

    def response(self, deadline):
        try:
            data, payload = receive(self.socket, deadline=deadline)
        except (EOFError, ConnectionError):
            raise RuntimeError("推理进程已退出，请检查显存并重新加载模型") from None
        if data.get("error"):
            raise RuntimeError(data["error"])
        if payload:
            raise RuntimeError("推理进程返回了未知格式")
        return data

    def load(self):
        self.info = self.response(time.monotonic() + 180)
        if self.info.get("kind") != "ready":
            raise RuntimeError("模型加载响应无效")
        return self.info

    def infer(self, rgb, confidence):
        height, width = rgb.shape[:2]
        self.sequence += 1
        deadline = time.monotonic() + (120 if self.filename == "sam3.pt" else 25)
        send(self.socket, {"kind": "infer", "request_id": self.sequence, "image_size": [width, height],
                           "confidence": confidence, "classes": ""}, np.ascontiguousarray(rgb).tobytes(),
             deadline=deadline)
        data = self.response(deadline)
        if (data.get("request_id") != self.sequence or data.get("image_size") != [width, height]
                or data.get("kind") != "result"):
            raise RuntimeError("识别结果与当前腕部图像不匹配")
        return data

    def close(self):
        try:
            self.socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.socket.close()
        if self.process.poll() is None:
            self.process.kill()
        try:
            self.process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass
        self.log.close()
