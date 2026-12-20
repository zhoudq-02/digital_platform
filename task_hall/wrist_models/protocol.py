"""Bounded local IPC for RGB inference only; no robot or camera imports."""
import json
import socket
import struct
import time

# Bounded vocabulary + compressed, cropped instance masks (not raw full-frame masks).
MAX_HEADER = 4 * 1024 * 1024
MAX_RGB = 8 * 1024 * 1024

def _check(deadline, cancelled):
    if cancelled and cancelled(): raise RuntimeError('YOLO 请求已取消')
    if deadline is not None and time.monotonic() >= deadline: raise TimeoutError('YOLO 推理进程响应超时')

def _write(sock, data, deadline, cancelled):
    view = memoryview(data)
    while view:
        _check(deadline, cancelled)
        try: count = sock.send(view)
        except socket.timeout: continue
        if not count: raise EOFError('YOLO 推理进程已断开')
        view = view[count:]

def _read(sock, size, deadline, cancelled):
    result = bytearray()
    while len(result) < size:
        _check(deadline, cancelled)
        try: chunk = sock.recv(size - len(result))
        except socket.timeout: continue
        if not chunk: raise EOFError('YOLO 推理进程已断开')
        result.extend(chunk)
    return bytes(result)

def send(sock, header, payload=b'', *, deadline=None, cancelled=None):
    if len(payload) > MAX_RGB: raise ValueError('RGB 帧超过 IPC 大小限制')
    raw = json.dumps(dict(header, payload_size=len(payload)), ensure_ascii=False, allow_nan=False).encode()
    if len(raw) > MAX_HEADER: raise ValueError('YOLO 消息头过大')
    _write(sock, struct.pack('!I', len(raw)), deadline, cancelled); _write(sock, raw, deadline, cancelled); _write(sock, payload, deadline, cancelled)

def receive(sock, *, deadline=None, cancelled=None):
    size, = struct.unpack('!I', _read(sock, 4, deadline, cancelled))
    if not 0 < size <= MAX_HEADER: raise ValueError('YOLO 消息头大小无效')
    header = json.loads(_read(sock, size, deadline, cancelled))
    if not isinstance(header, dict): raise ValueError('YOLO 消息头格式无效')
    size = header.get('payload_size')
    if type(size) is not int or not 0 <= size <= MAX_RGB: raise ValueError('YOLO 图像大小无效')
    return header, _read(sock, size, deadline, cancelled)
