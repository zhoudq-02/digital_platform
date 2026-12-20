"""Offline regression checks for the composed assets and steering commands."""

from pathlib import Path
import unittest

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from swerve import wheel_commands

HERE = Path(__file__).resolve().parent
HALL = HERE.parent / "task_hall"
MODULES = ("front_left", "front_right", "rear_left", "rear_right")


class RangerTests(unittest.TestCase):
    def test_wheel_velocities(self):
        stage = Usd.Stage.Open(str(HERE / "assets/ranger_air.usdc"))
        body = stage.GetPrimAtPath("/Base/chassis")
        radius = body.GetAttribute("mobile:wheelRadius").Get()
        limit = body.GetAttribute("mobile:maxDriveSpeed").Get()
        xy = np.array(
            [
                stage.GetPrimAtPath("/Base/" + name).GetAttribute("xformOp:translate").Get()
                for name in MODULES
            ]
        )[:, :2]
        np.testing.assert_allclose(xy, [[0.194, 0.169], [0.194, -0.169], [-0.194, 0.169], [-0.194, -0.169]])
        angles = np.zeros(4)
        for vx, vy, yaw in [(1, 0, 0), (-1, 0, 0), (0, 0.2, 0), (0, 0, 0.6), (1.4, -0.15, 1.0), (0, 0, 0)]:
            args = xy, radius, limit
            angles, _ = wheel_commands(*args, angles, vx, vy, yaw)
            angles, speed = wheel_commands(*args, angles, vx, vy, yaw)
            actual = np.stack([np.cos(angles), np.sin(angles)], axis=1) * (speed * radius)[:, None]
            expected = np.stack([vx - yaw * xy[:, 1], vy + yaw * xy[:, 0]], axis=1)
            expected /= max(1, np.linalg.norm(expected, axis=1).max() / limit)
            np.testing.assert_allclose(actual, expected, atol=1e-7)
            self.assertLessEqual(np.abs(np.degrees(angles)).max(), 100)

    def test_recessed_bay(self):
        from scipy.spatial import ConvexHull

        stage = Usd.Stage.Open(str(HALL / "restroom.usda"))
        robot = stage.GetPrimAtPath("/World/Robot")
        transforms = UsdGeom.XformCache()

        def vertices(path):
            prim = stage.GetPrimAtPath("/World/Robot/Base/chassis/" + path)
            matrix = np.array(transforms.ComputeRelativeTransform(prim, robot)[0])
            return np.asarray(prim.GetAttribute("points").Get()) @ matrix[:3, :3] + matrix[3, :3]

        # Check the actual radiused cross section at shelf height. Overall
        # vehicle width alone cannot catch a rectangular rail piercing a corner.
        shell = vertices("EquipmentCabinet/ContinuousShell")
        mesh = stage.GetPrimAtPath("/World/Robot/Base/chassis/EquipmentCabinet/ContinuousShell")
        indices = np.asarray(mesh.GetAttribute("faceVertexIndices").Get())
        counts = np.asarray(mesh.GetAttribute("faceVertexCounts").Get())
        ends = np.cumsum(counts) - 1
        next_index = np.roll(indices, -1)
        next_index[ends] = indices[ends - counts + 1]
        a, b = shell[indices], shell[next_index]
        cut = (a[:, 2] < 0.565) & (b[:, 2] >= 0.565)
        a, b = a[cut], b[cut]
        ring = a + (b - a) * ((0.565 - a[:, 2:]) / (b[:, 2:] - a[:, 2:]))
        ring = ring[ring[:, 0] < 0, :2]
        for side in (-1, 1):
            self.assertTrue(np.any((ring[:, 1] * side > 0.28) & (abs(ring[:, 0] + 0.1971) < 0.001)))
        planes = ConvexHull(ring).equations
        for part in ("CleaningToolRack/RecessedTray/Pan", "VacuumAssembly/ToolIntakeHose"):
            distances = vertices(part)[:, :2] @ planes[:, :2].T + planes[:, 2]
            self.assertLess(distances.max(), -0.012, part)
        rack = stage.GetPrimAtPath("/World/Robot/Base/chassis/CleaningToolRack")
        for obsolete in ("EndL", "EndR", "Back", "ToolShelf"):
            self.assertFalse(rack.GetChild(obsolete).IsActive())
        self.assertEqual(len(mesh.GetAttribute("normals").Get()), len(shell))

    def test_cleaner_range_heads_and_lift_cover(self):
        for file in (HALL / "restroom.usda", HERE / "ranger_cleaner.usda"):
            stage = Usd.Stage.Open(str(file))
            robot = stage.GetPrimAtPath("/World/Robot")
            chassis = robot.GetChild("Base").GetChild("chassis")
            rig = chassis.GetChild("Perception")
            transforms = UsdGeom.XformCache()
            for name, position, axis in [
                ("Front", [.250, 0, .380], [1, 0, 0]), ("Rear", [-.334, .120, .330], [-1, 0, 0]),
                *[(side+end, [x, sign*.2885, .262], [0, sign, 0])
                  for side, sign in (("Left", 1), ("Right", -1))
                  for end, x in (("Front", .174), ("Rear", -.174))],
            ]:
                head = rig.GetChild(name)
                frame = transforms.ComputeRelativeTransform(head, robot)[0]
                np.testing.assert_allclose(frame.ExtractTranslation(), position, atol=1e-6)
                np.testing.assert_allclose(frame.TransformDir((0, 0, 1)), axis, atol=1e-6)
            cowl = chassis.GetChild("UpperCover").GetChild("Cowl")
            vertices = np.asarray(cowl.GetAttribute("points").Get())
            self.assertGreaterEqual(np.max(abs(vertices[:, :2] - [.05, 0]), axis=1).min(), .08199)
            self.assertTrue(robot.GetChild("RestroomArmRiser").GetChild("Skirt"))
            self.assertFalse(rig.GetChild("RearPost").IsActive())

    def test_assembly(self):
        for path in (
            HERE / "inspection.usda",
            HERE / "ranger_cleaner.usda",
            HALL / "three_zones.usda",
            HALL / "restroom.usda",
        ):
            with self.subTest(path=path):
                stage = Usd.Stage.Open(str(path))
                robot = stage.GetPrimAtPath("/World/Robot")
                base = robot.GetChild("Base")
                wc = path.name in ("restroom.usda", "ranger_cleaner.usda")
                self.assertEqual(
                    base.GetVariantSet("mount").GetVariantSelection(), "recessedLift" if wc else "fixed"
                )
                self.assertEqual(
                    {j.GetName() for j in base.GetChild("joints").GetChildren()},
                    {f"{drive}_{wheel}_joint" for wheel in MODULES for drive in ("steer", "drive")},
                )
                mass = sum(
                    p.GetAttribute("physics:mass").Get()
                    for p in Usd.PrimRange(base)
                    if p.HasAPI(UsdPhysics.MassAPI)
                )
                self.assertAlmostEqual(mass, 53.0 + .61 + (.65 if wc else 0), places=4)
                arm = robot.GetChild("Arm")
                np.testing.assert_allclose(
                    arm.GetAttribute("xformOp:translate:mount").Get(), [0.05, 0.0, 0.496 if wc else 0.246]
                )
                if not wc:
                    continue
                cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render", "proxy"])
                box = cache.ComputeRelativeBound(robot, robot).ComputeAlignedRange()
                size = np.array(box.GetSize())
                self.assertTrue(np.all(size <= [0.65, 0.58, 1.15]), size)
                dock_count = 18 if path.name == "restroom.usda" else 0
                self.assertEqual(sum(p.GetName() == "Dock" for p in stage.Traverse()), dock_count)
                self.assertFalse(robot.GetChild("ParkingBrake").IsActive())
                # The split saddle, both moving jaws and the latch must move together.
                transforms = UsdGeom.XformCache()
                for group in ("ToolLatches", "RackSpringPivots"):
                    for joint in robot.GetChild(group).GetChildren():
                        if group == "ToolLatches" and not joint.GetName().endswith("Rack"):
                            continue
                        anchors = []
                        for i in ("0", "1"):
                            body = joint.GetRelationship("physics:body" + i).GetTargets()[0]
                            frame = transforms.GetLocalToWorldTransform(stage.GetPrimAtPath(body))
                            local = joint.GetAttribute("physics:localPos" + i).Get()
                            anchors.append(frame.Transform(Gf.Vec3d(local)))
                        np.testing.assert_allclose(*anchors, atol=1e-6, err_msg=joint.GetName())


if __name__ == "__main__":
    unittest.main()
