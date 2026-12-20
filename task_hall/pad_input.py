"""Isolated, read-only SDL2 polling. This process does not import Kit or the robot SDK."""
from contextlib import contextmanager
import ctypes as ct
import json
import time
from typing import NamedTuple


# SDL_GameControllerButton order, independent of the physical button layout.
BUTTONS = ("a", "b", "x", "y", "back", "guide", "start", "l3", "r3",
           "lb", "rb", "up", "down", "left", "right")


class Sample(NamedTuple):
    axes: tuple
    buttons: frozenset
    trigger_values: tuple = (0., 0.)


class SDLPad:
    """Poll the same standardized controller axes as pygame._sdl2.controller."""

    def __init__(self):
        try:
            lib = ct.CDLL("libSDL2-2.0.so.0")
        except OSError as exc:
            raise RuntimeError("没有找到 SDL2 手柄库") from exc
        self.lib = lib
        self.triggers = set()
        ptr, integer = ct.c_void_p, ct.c_int
        for name, result, args in (
            ("InitSubSystem", integer, [ct.c_uint32]),
            ("GetError", ct.c_char_p, []),
            ("NumJoysticks", integer, []),
            ("IsGameController", integer, [integer]),
            ("GameControllerOpen", ptr, [integer]),
            ("GameControllerClose", None, [ptr]),
            ("GameControllerGetAttached", integer, [ptr]),
            ("GameControllerName", ct.c_char_p, [ptr]),
            ("GameControllerUpdate", None, []),
            ("GameControllerGetAxis", ct.c_int16, [ptr, integer]),
            ("GameControllerGetButton", ct.c_uint8, [ptr, integer]),
        ):
            function = getattr(lib, "SDL_" + name)
            function.restype, function.argtypes = result, args

    @contextmanager
    def connected(self):
        lib = self.lib
        subsystem = 0x2000  # SDL_INIT_GAMECONTROLLER
        if lib.SDL_InitSubSystem(subsystem) < 0:
            raise RuntimeError(lib.SDL_GetError().decode(errors="replace"))
        self.device = None
        try:
            lib.SDL_GameControllerUpdate()
            devices = [i for i in range(lib.SDL_NumJoysticks()) if lib.SDL_IsGameController(i)]
            if not devices:
                raise RuntimeError("未识别到手柄，请连接手柄并检查 XInput 模式")
            if len(devices) != 1:
                raise RuntimeError("检测到多个手柄，请只连接要使用的手柄")
            self.device = lib.SDL_GameControllerOpen(devices[0])
            if not self.device:
                raise RuntimeError(lib.SDL_GetError().decode(errors="replace"))
            self.triggers.clear()
            self.name = (lib.SDL_GameControllerName(self.device) or b"SDL2").decode(errors="replace")
            yield self
        finally:
            if self.device:
                lib.SDL_GameControllerClose(self.device)
                self.device = None
            # This process owns one SDL session. On exit the OS releases SDL.
            # SDL 2.0.20 can crash on subsystem shutdown with no input backend.

    def read(self):
        lib, pad = self.lib, self.device
        lib.SDL_GameControllerUpdate()
        if not pad or not lib.SDL_GameControllerGetAttached(pad):
            raise RuntimeError("手柄已断开，重连后请重新开启")
        axes = tuple(max(-1., lib.SDL_GameControllerGetAxis(pad, i) / 32767.) for i in range(4))
        buttons = {key for i, key in enumerate(BUTTONS) if lib.SDL_GameControllerGetButton(pad, i)}
        levels = tuple(max(0., lib.SDL_GameControllerGetAxis(pad, i) / 32768.) for i in (4, 5))
        for name, level in zip(("lt", "rt"), levels):
            if level >= .6:
                self.triggers.add(name)
            elif level <= .3:
                self.triggers.discard(name)
        return Sample(axes, frozenset(buttons | self.triggers), levels)


def stream():
    with SDLPad().connected() as pad:
        print(json.dumps(pad.name), flush=True)
        while True:
            sample = pad.read()
            print(json.dumps([time.monotonic(), sample.axes, sorted(sample.buttons), sample.trigger_values]), flush=True)
            time.sleep(.01)


if __name__ == "__main__":
    try:
        stream()
    except (OSError, RuntimeError) as error:
        print(json.dumps({"error": str(error)}), flush=True)
