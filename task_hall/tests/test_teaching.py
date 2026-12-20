"""Pure geometry, persistence and closed-loop teaching checks without Kit."""
import asyncio
import math
from pathlib import Path
import runpy
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np


teach = runpy.run_path(str(Path(__file__).resolve().parents[1] / "teaching.py"))


class WaypointTests(unittest.TestCase):
    def test_relative_to_vehicle_and_shortest_turn(self):
        target = teach["jog_base"]([1., 2., math.pi/2], .1, .05, 0.)
        np.testing.assert_allclose(target, [.95, 2.1, math.pi/2])
        delta, angle = teach["base_error"]([1., 2., math.pi/2], target)
        np.testing.assert_allclose(delta, [.1, .05])
        self.assertAlmostEqual(angle, 0.)
        self.assertAlmostEqual(teach["wrap"](math.radians(-358)), math.radians(2.))

    def test_store_per_scene_and_invalid_points(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"restroom.json"
            other = Path(d)/"three_zones.json"
            q = {"base_m_rad": [1, 0, 0], "joints_deg": [0.1]*6, "targets_deg": [0.]*6}
            teach["save_points"](path, [q])
            self.assertEqual(teach["load_points"](path), [q])
            self.assertEqual(teach["load_points"](other), [])
            other.write_bytes(path.read_bytes())
            with self.assertRaises(ValueError):
                teach["load_points"](other)
            with self.assertRaises(ValueError):
                teach["save_points"](path, [dict(q, targets_deg=[math.nan]*6)])
            self.assertEqual(teach["load_points"](path), [q])
            teach["save_points"](path, [dict(q, joints_deg=[1, 2])])
            with self.assertRaises(ValueError):
                teach["load_points"](path)

    def test_check_measured_pose(self):
        q = {"base_m_rad": [0.]*3, "joints_deg": [0.]*6}
        teach["check_reached"](q, dict(q, joints_deg=[.3]*6))
        for wrong in (dict(q, base_m_rad=[.02, 0., 0.]), dict(q, base_m_rad=[0., 0., .2]),
                      dict(q, joints_deg=[2.]*6)):
            with self.assertRaises(RuntimeError):
                teach["check_reached"](q, wrong)


class DriveTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.arm = SimpleNamespace(robot=Mock(), timeline=Mock(), context=Mock(), stage_id=1)
        self.arm.timeline.is_stopped.return_value = False
        self.arm.context.get_stage_id.return_value = 1
        self.arm.robot.get_root_transforms.return_value = [[0., 0., 0., 0., 0., 0., 1.]]
        self.wheels = Mock()

    async def test_blocked_robot_stops(self):
        async def ticks(timeout):
            for i in range(100):
                yield i*.05, .05
        self.arm.steps = ticks
        with self.assertRaisesRegex(RuntimeError, "底盘受阻"):
            await teach["drive"](self.arm, self.wheels, [.1, 0., 0.], lambda key: 1.)
        self.wheels.command.assert_called_with(0., 0.)

    async def test_cancel_brakes_wheels(self):
        async def ticks(timeout):
            yield .1, .1
            raise asyncio.CancelledError
        self.arm.steps = ticks
        with self.assertRaises(asyncio.CancelledError):
            await teach["drive"](self.arm, self.wheels, [0., .1, 0.], lambda key: 1.)
        self.wheels.command.assert_called_with(0., 0.)
