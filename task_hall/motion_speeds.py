"""Live motion settings shared by the Kit panel and standalone task scripts."""
import fcntl
import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple

import carb.settings
from pxr import Sdf


class Speed(NamedTuple):
    label: str
    unit: str
    default: float
    minimum: float
    maximum: float
    step: float


# Panel limits use the same specification as the chassis and wheel drives.
_base_asset = Path(__file__).resolve().parents[1] / "mobile_manipulator/assets/ranger_air.usdc"
_base_layer = Sdf.Layer.FindOrOpen(str(_base_asset))
_max_drive_speed = _base_layer.GetAttributeAtPath("/Base/chassis.mobile:maxDriveSpeed").default

SPEEDS = {
    "forward": Speed("前进", "m/s", .32, .10, _max_drive_speed, .01),
    "reverse": Speed("倒车", "m/s", .24, .08, _max_drive_speed, .01),
    "turn": Speed("行驶转向", "rad/s", .95, .35, 1.50, .01),
    "align": Speed("停车对正", "rad/s", .75, .25, 1.20, .01),
    "moveit_v": Speed("关节最大速度", "°/s", 100., 5., 100., 1.),
    "moveit_a": Speed("关节最大加速度", "°/s²", 270., 10., 270., 1.),
    "transfer": Speed("机械臂移位", "倍", 1., .50, 1.30, .05),
    "lift": Speed("机械臂抬升", "倍", 1., .50, 1.30, .05),
    "lower": Speed("机械臂下降", "倍", 1., .50, 1.30, .05),
    "open": Speed("夹爪张开", "倍", 1., .50, 1.50, .05),
    "close": Speed("夹爪闭合", "倍", 1., .50, 1.50, .05),
    "wipe": Speed("清洁作业", "m/s", .072, .035, .120, .001),
}
_settings = carb.settings.get_settings()
_prefix = "/digitalPlatform/motion/"
_config_home = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
_preferences = _config_home / "digital_platform" / "motion_speeds.json"


def read_preferences():
    try:
        raw = json.loads(_preferences.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    # Preserve preferences from the previous 2.04 m/s chassis at the new limit.
    for key in ("forward", "reverse"):
        value = raw.get(key)
        if type(value) in (int, float) and _max_drive_speed < value <= 2.04:
            raw[key] = _max_drive_speed
    return {key: raw[key] for key, spec in SPEEDS.items()
            if type(raw.get(key)) in (int, float) and spec.minimum <= raw[key] <= spec.maximum}


def save_preferences(changes):
    # Both the editor and the operator can be open. Merge their individual slider edits.
    _preferences.parent.mkdir(parents=True, exist_ok=True)
    with _preferences.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        saved = {key: spec.default for key, spec in SPEEDS.items()}
        saved.update(read_preferences())
        saved.update(changes)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=_preferences.parent, delete=False) as temp:
            temp_path = Path(temp.name)
            try:
                json.dump(saved, temp, indent=2, sort_keys=True, allow_nan=False)
                temp.write("\n")
                temp.flush()
                os.replace(temp_path, _preferences)
            finally:
                temp_path.unlink(missing_ok=True)


try:
    _saved = read_preferences()
except OSError as exc:
    logging.warning("Could not load motion speeds from %s: %s", _preferences, exc)
    _saved = {}
for key, spec in SPEEDS.items():
    _settings.set_default_float(_prefix + key, _saved.get(key, spec.default))


def speed(key):
    return _settings.get_as_float(_prefix + key)


def build_controls():
    import omni.ui as ui

    models = {}

    restoring = False

    def persist(changes):
        try:
            save_preferences(changes)
            save_error.visible = False
        except OSError as exc:
            logging.warning("Could not save motion speeds to %s: %s", _preferences, exc)
            save_error.visible = True

    def change(key, model):
        value = round(model.as_float, 3)
        _settings.set_float(_prefix + key, value)
        if not restoring:
            persist({key: value})

    def restore():
        nonlocal restoring
        restoring = True
        try:
            for key, model in models.items():
                model.set_value(SPEEDS[key].default)
        finally:
            restoring = False
        persist({key: spec.default for key, spec in SPEEDS.items()})

    use_moveit = os.environ.get("DIGITAL_MOVJ", "moveit") == "moveit"
    with ui.CollapsableFrame("运动速度", collapsed=True), ui.VStack(spacing=3, height=0):
        for key, spec in SPEEDS.items():
            if key.startswith("moveit_") and not use_moveit:
                continue
            label = "直线移位" if use_moveit and key == "transfer" else spec.label
            with ui.HStack(height=24, spacing=5):
                ui.Label(label, width=110)
                model = ui.SimpleFloatModel(speed(key))
                model.min = spec.minimum
                model.max = spec.maximum
                ui.FloatSlider(model, min=spec.minimum, max=spec.maximum, step=spec.step,
                               format="%.0f" if key.startswith("moveit_") else "%.3f" if key == "wipe" else "%.2f")
                ui.Label(spec.unit, width=40)
                model.add_value_changed_fn(lambda value, k=key: change(k, value))
                models[key] = model
        save_error = ui.Label("速度已生效，未能保存到本机", height=22, visible=False)
        ui.Button("恢复默认速度", clicked_fn=restore, height=26)
    return models
