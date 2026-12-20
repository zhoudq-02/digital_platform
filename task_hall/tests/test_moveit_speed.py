"""Exercise transfer timing without a running Kit process or a controller."""
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import AsyncMock, Mock, patch

import numpy as np


class MoveItSpeedTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        # Load only the arm logic. The real speed module requires a Kit stage.
        load = runpy.run_path
        kit = {name: Mock() for name in ("omni", "omni.kit", "omni.kit.app",
                                         "omni.timeline", "omni.usd", "pxr")}
        self.rates = {"moveit_v": 100., "moveit_a": 270., "lower": 1.1}
        with patch.dict(sys.modules, kit), patch.object(
                runpy, "run_path", return_value={"speed": self.rates.__getitem__}):
            cls = load(str(Path(__file__).resolve().parents[1] / "arm_motion.py"))["ArmMotion"]
        self.arm = cls.__new__(cls)
        self.arm.arm = list(range(6))
        self.arm.joint_speed_limits = np.radians([100., 30., 100., 100., 100., 100.])
        self.arm.jaw = 6
        self.arm.targets = np.zeros((1, 7))
        self.arm.robot = Mock()
        self.arm.robot.get_dof_limits.return_value = np.tile([-3., 3.], (1, 7, 1))
        self.arm.moveit_attached = None
        self.arm._play_path = AsyncMock()

    async def timing(self, seconds, planned, phase="transfer"):
        samples = np.zeros((3, 6))
        samples[:, 0] = [0., .01, .02]
        self.arm.moveit = AsyncMock(return_value=(np.array([0., planned/4, planned]), samples.copy()))
        await self.arm._moveit_transfer(-.2, seconds, phase, goal=samples[-1])
        times, path, _, _, jaw_duration, _ = self.arm._play_path.await_args.args
        np.testing.assert_array_equal(path, samples)
        np.testing.assert_allclose(times, [0., times[-1]/4, times[-1]])
        return times[-1], jaw_duration

    async def test_joint_limits_sent_in_radians(self):
        self.rates.update(moveit_v=60., moveit_a=120.)
        self.assertEqual(await self.timing(2.4, .5), (.5, .5))
        args = self.arm.moveit.await_args.kwargs
        np.testing.assert_allclose(np.degrees(args["vmax"]), [60., 30., 60., 60., 60., 60.])
        np.testing.assert_allclose(np.degrees(args["amax"]), [120.] * 6)

    async def test_planner_time_even_with_payload(self):
        self.arm.moveit_attached = "/World/Cup"
        self.assertEqual(await self.timing(3., .5), (.5, .5))
        self.assertEqual(await self.timing(1., 2.1), (2.1, 1.))

    async def test_invalid_limits_do_not_move(self):
        for v, a in ((0., 100.), (60., float("nan")), (105., 90.), (60., 275.)):
            self.rates.update(moveit_v=v, moveit_a=a)
            with self.assertRaises(ValueError):
                await self.timing(2., .5)
            self.arm.moveit.assert_not_awaited()
        self.arm._play_path.assert_not_awaited()

    async def test_other_phases_keep_their_rate(self):
        self.assertEqual(await self.timing(2.2, .5, "lower"), (2., 2.))
