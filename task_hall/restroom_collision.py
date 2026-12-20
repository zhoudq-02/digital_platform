"""Interrupt restroom arm motion on unexpected PhysX contacts."""
from functools import lru_cache

from omni.physx import get_physx_simulation_interface
from pxr import PhysicsSchemaTools, Sdf


_ROBOT = Sdf.Path("/World/Robot")
_ARM = _ROBOT.AppendChild("Arm")
_BASE = _ROBOT.AppendChild("Base")
_RISER = _ROBOT.AppendChild("RestroomArmRiser")
_LIFT_SLEEVE = _ROBOT.AppendChild("RestroomLiftIntermediate")
_CAM_JAWS = _ROBOT.AppendChild("RackCamJaws")
_TOOLS = _ROBOT.AppendChild("DetachableTools")
_FLOOR = Sdf.Path("/World/Interior/Architecture/Structure/FloorSlab")
_WHEEL_CONTACTS = {
    _ROBOT.AppendPath("Base/" + wheel + "/contact")
    for wheel in ("front_left", "front_right", "rear_left", "rear_right")
}
# Keep PhysX contact envelopes from tripping the task before geometry touches.
_PENETRATION = .002
# Rigid proxy for the disposable brush's compliant cleaning face.
_BRUSH_COMPRESSION = .009
# Only the mating cam pad can yield during tool exchange.
_CAM_COMPRESSION = .006


class CollisionGuard:
    def __init__(self, arm, rack):
        self.arm = arm
        self.rack = rack
        self.blocked = None
        self._path = lru_cache(maxsize=256)(PhysicsSchemaTools.intToSdfPath)

    def __enter__(self):
        self.subscription = get_physx_simulation_interface().subscribe_contact_report_events(self._contact)
        self.arm.motion_safety_check = self.check
        return self

    def __exit__(self, *exc):
        self.arm.motion_safety_check = None
        self.subscription = None

    def _internal_pair(self, a, b):
        if a.HasPrefix(_ARM) and b.HasPrefix(_ARM):
            return a, b, "机械臂自碰撞"
        for part, other in ((a, b), (b, a)):
            vehicle = any(other.HasPrefix(path) for path in (_BASE, _RISER, _LIFT_SLEEVE, _CAM_JAWS))
            if part.HasPrefix(_ARM) and vehicle:
                return part, other, "机械臂"
            if part.HasPrefix(_TOOLS) and (vehicle or other.HasPrefix(_ARM) or other.HasPrefix(_TOOLS)):
                return part, other, "清洁工具"
        return None

    def _contact(self, headers, points):
        if self.blocked:
            return
        for contact in headers:
            if not contact.num_contact_data:
                continue
            a, b = self._path(contact.collider0), self._path(contact.collider1)
            a_robot, b_robot = a.HasPrefix(_ROBOT), b.HasPrefix(_ROBOT)
            if not (a_robot or b_robot):
                continue
            actor = ""
            if a_robot and b_robot:
                pair = self._internal_pair(a, b)
                if pair is None:
                    continue
                part, obstacle, actor = pair
            else:
                part, obstacle = (a, b) if a_robot else (b, a)
            if obstacle == _FLOOR and part in _WHEEL_CONTACTS:
                continue
            working_contact = (self.rack.held == "brush" and obstacle in self.rack.surfaces
                               and part == self.rack.face_path)
            tolerance = _BRUSH_COMPRESSION if working_contact else _PENETRATION
            cam_contact = (obstacle.HasPrefix(_CAM_JAWS)
                           and self.rack.allows_cam_contact(part, obstacle))
            start = contact.contact_data_offset
            for point in points[start:start + contact.num_contact_data]:
                if cam_contact and point.separation >= -_CAM_COMPRESSION:
                    continue
                # A firmly loaded contact can block motion without any visible
                # overlap. Ignore unloaded reports from the contact envelope.
                impact = (not working_contact and point.separation < .0005
                          and sum(axis * axis for axis in point.impulse) > .003**2)
                if point.separation < -tolerance or impact:
                    self.blocked = part, obstacle, actor
                    return

    def check(self):
        if self.blocked is None:
            self.rack.update_hose()
            return
        pose = self.arm.robot.get_dof_positions()[0]
        # Drop the outstanding target so the drives do not keep pushing.
        self.arm.targets[0, :] = pose
        self.arm.command(pose[self.arm.arm], pose[self.arm.jaw])
        part, obstacle, actor = self.blocked
        if actor == "机械臂自碰撞":
            link_a, link_b = (str(path.MakeRelativePath(_ARM)).split("/", 1)[0] for path in (part, obstacle))
            raise RuntimeError(f"机械臂自碰撞，{link_a} 与 {link_b} 接触，动作已停止。请复位后重试。")
        prim = self.rack.stage.GetPrimAtPath(obstacle)
        fixture = (prim.GetDisplayName() if prim else "") or str(obstacle).split("/", 5)[-1]
        if actor:
            if obstacle.HasPrefix(_ARM) and fixture == obstacle.name:
                fixture = str(obstacle.MakeRelativePath(_ARM)).split("/", 1)[0]
            raise RuntimeError(f"{actor}碰到机器人部件 {fixture}，动作已停止。请复位后重试。")
        raise RuntimeError(f"清洁因碰撞已停止，碰撞物体为 {fixture}。请复位后重试。")
