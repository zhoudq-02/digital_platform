"""Fixture selection for the public restroom. The USD registry supplies the available numbers."""
from dataclasses import dataclass

import omni.ui as ui
from pxr import Sdf


WINGS = {"Men": "男厕", "Women": "女厕"}
FIXTURES = {"Toilet": "马桶", "Squat": "蹲便", "Urinal": "小便器", "Vanity": "洗手台"}


@dataclass(frozen=True)
class Fixture:
    path: str
    wing: str
    kind: str
    number: str
    camera: Sdf.Path | None

    @property
    def label(self):
        return f"{WINGS[self.wing]} {self.number} 号{FIXTURES[self.kind]}"


def fixtures_in(stage):
    result = {}
    if not stage:
        return result
    for wing in WINGS:
        group = stage.GetPrimAtPath(f"/World/CleaningTargets/{wing}")
        if not group:
            continue
        for entry in sorted(group.GetChildren(), key=lambda prim: prim.GetName()):
            name = entry.GetName()
            kind = name.rstrip("0123456789")
            number = name[len(kind):]
            if kind not in FIXTURES or not number:
                continue
            relation = entry.GetRelationship("cleaning:target")
            targets = relation.GetForwardedTargets() if relation else []
            if len(targets) != 1:
                continue
            target = stage.GetPrimAtPath(targets[0])
            if not target or not all(target.GetChild(k) for k in ("Dock", "Approach")):
                continue
            camera = target.GetChild("DetailCamera")
            path = str(entry.GetPath())
            result[path] = Fixture(path, wing, kind, number, camera.GetPath() if camera else None)
    return result


class RestroomControls:
    def __init__(self, changed):
        self.changed = changed
        self.entries = {}
        self.focused = None
        self.selected_paths = []

    def build(self):
        self.group = ui.VStack(spacing=5, height=0, visible=False)
        with self.group:
            with ui.HStack(height=30, spacing=4):
                ui.Label("区域", width=48)
                self.wing_buttons = {
                    key: ui.Button(label, clicked_fn=lambda k=key: self.choose(wing=k))
                    for key, label in WINGS.items()
                }
            with ui.HStack(height=30, spacing=4):
                ui.Label("洁具", width=48)
                self.kind_buttons = {
                    key: ui.Button("清洁" + label, clicked_fn=lambda k=key: self.choose(kind=k))
                    for key, label in FIXTURES.items()
                }
            with ui.HStack(height=28, spacing=4):
                ui.Label("编号", width=48)
                self.number_row = ui.HStack(spacing=4, style={
                    "Button::selected": {"background_color": 0xff738521, "border_color": 0xffcfe386, "border_width": 1},
                    "Button::selected:hovered": {"background_color": 0xff7b8e26},
                    "Button::tab": {"background_color": 0xff4f412a},
                })
                self.number_buttons = {}

    def load(self, stage):
        self.selected_paths.clear()
        self.entries = fixtures_in(stage)
        self.focused = next((f for f in self.entries.values() if f.kind == "Toilet"),
                             next(iter(self.entries.values()), None))
        self.build_numbers()

    def build_numbers(self):
        self.number_row.clear()
        self.number_buttons.clear()
        if self.focused:
            with self.number_row:
                for f in self.entries.values():
                    if (f.wing, f.kind) == (self.focused.wing, self.focused.kind):
                        self.number_buttons[f.number] = ui.Button(
                            f.number, clicked_fn=lambda entry=f: self.toggle(entry))

    def choose(self, *, wing=None, kind=None):
        current = self.focused
        if not current or not self.group.enabled:
            return
        wing = wing or current.wing
        options = [f for f in self.entries.values() if f.wing == wing]
        if not options:
            return
        kind = kind or current.kind
        if not any(f.kind == kind for f in options):
            kind = next(k for k in FIXTURES if any(f.kind == k for f in options))
        matches = [f for f in options if f.kind == kind]
        selected = next((f for f in matches if f.number == current.number), matches[0])
        if selected == current:
            return
        self.focus(selected)
        self.changed(selected)

    def focus(self, fixture):
        previous = self.focused
        self.focused = fixture
        if previous is None or (fixture.wing, fixture.kind) != (previous.wing, previous.kind):
            self.build_numbers()

    def toggle(self, fixture):
        if not self.group.enabled or not self.number_buttons[fixture.number].enabled:
            return
        self.focus(fixture)
        if fixture.path in self.selected_paths:
            self.selected_paths.remove(fixture.path)
        else:
            self.selected_paths.append(fixture.path)
        self.changed(fixture)

    def refresh(self, visible, enabled, finished, selected_paths):
        self.group.visible = visible
        self.group.enabled = enabled
        if not visible or not self.focused:
            return
        fixture = self.focused
        kinds = {f.kind for f in self.entries.values() if f.wing == fixture.wing}
        for key, button in self.wing_buttons.items():
            button.name = "selected" if key == fixture.wing else "tab"
        for key, button in self.kind_buttons.items():
            button.visible = key in kinds
            button.name = "selected" if key == fixture.kind else "tab"
        for entry in self.entries.values():
            if (entry.wing, entry.kind) == (fixture.wing, fixture.kind):
                button = self.number_buttons[entry.number]
                done = entry.path in finished
                button.enabled = enabled and not done
                button.text = entry.number + (" 已清洁" if done else "")
                button.name = "selected" if entry.path in selected_paths and not done else "tab"
