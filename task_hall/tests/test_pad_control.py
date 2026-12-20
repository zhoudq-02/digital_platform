"""Simulator controller invariants. No physical controller or running Kit required."""
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pad_control as pad
from pad_panel import Feed


ZERO = (0., 0., 0., 0.)


def sample(*buttons, axes=ZERO):
    return axes, frozenset(buttons)


class CombinedTests(unittest.TestCase):
    def test_combined_axes_and_dead_zone(self):
        np.testing.assert_allclose(pad.sticks([.14, -.14, .6, 0]), [0, 0, .5, 0])
        v, w = pad.combined(pad.sticks([0, -1, 0, -1]), {"up", "left"})
        np.testing.assert_allclose(v, np.array([0, -1, -1])/np.sqrt(2))
        np.testing.assert_allclose(w, np.array([1, -1, 0])/np.sqrt(2))
        v, w = pad.combined(pad.sticks([1, 0, 1, 0]), set())
        np.testing.assert_allclose([v, w], [[1, 0, 0], [0, 0, 1]])
        with self.assertRaises(ValueError):
            pad.sticks([0, np.nan, 0, 0])

    def test_common_budget_and_tool_frame(self):
        basis = Rotation.from_euler('z', 90, degrees=True)
        v, w = np.zeros(3), np.zeros(3)
        for _ in range(50):
            v2, w2 = pad.ramp_pose(v, w, [1, 0, 0], [0, 0, 1], basis, 100, .215, .03)
            self.assertLessEqual(np.linalg.norm(v2-v), .0060001)
            self.assertLessEqual(np.degrees(np.linalg.norm(w2-w)), 1.20001)
            self.assertLessEqual(np.linalg.norm(v2) + .215*np.linalg.norm(w2), .100001)
            v, w = v2, w2
        self.assertAlmostEqual(v[0], 0.)
        self.assertGreater(v[1], 0.)
        self.assertGreater(w[2], 0.)

    def test_pivot_uses_model_joint_rate_above_and_below_one_radian(self):
        pivot = pad.Pivot.__new__(pad.Pivot)
        pivot.arm = arm = Mock()
        arm.targets = np.zeros((1, 7))
        arm.arm, arm.jaw = list(range(6)), 6
        pivot.radius = .215
        pivot.lower, pivot.upper = -3., 3.
        pivot.moving = True
        # At this pose 0.1 m/s needs nearly 2 rad/s on joint 1.
        pivot.pose = lambda: (np.zeros(3), Rotation.identity(), np.diag([.05, 1, 1, 1, 1, 1]))
        for limit in (.8, 1.5):
            arm.joint_speed_limits = np.full(6, limit)
            pivot.goal, pivot.direction = np.zeros(3), Rotation.identity()
            pivot.v, pivot.w = np.array([.1, 0., 0.]), np.zeros(3)
            pivot.step(np.array([1., 0., 0.]), np.zeros(3), "tool", 100, .05)
            self.assertAlmostEqual(arm.command.call_args.args[0][0], limit * .05)

    def test_y_edge_and_neutral(self):
        gate = pad.Gate()
        for i in range(6):
            gate.update(sample(), i/12)
        self.assertTrue(gate.ready)
        for i in range(6, 12):
            self.assertIsNone(gate.update(sample("y", axes=(0, 0, 0, -1)), i/12))
        self.assertTrue(gate.base)
        self.assertIsNone(gate.update(sample(axes=(0, 0, 0, -1)), 1.))
        for i in range(13, 19):
            gate.update(sample(), i/12)
        self.assertTrue(gate.ready)
        self.assertIsNotNone(gate.update(sample(axes=(0, 0, 0, -1)), 2.))
        self.assertTrue(gate.ready)
        gate.update(sample("y"), 2.06)
        self.assertFalse(gate.base)
        self.assertFalse(gate.ready)
        with self.assertRaises(InterruptedError):
            gate.update(sample("b", "y"), 2.1)

    def test_center_uses_same_radial_dead_zone_as_motion(self):
        gate = pad.Gate()
        for i in range(6):
            gate.update(sample(axes=(0, 0, .15, .15)), i/12)
        self.assertFalse(gate.ready)
        for i in range(6, 12):
            gate.update(sample(axes=(0, 0, .18, 0)), i/12)
        self.assertTrue(gate.ready)

    def test_gripper_is_edge_triggered(self):
        gate = pad.Gate()
        for i in range(6):
            gate.update(sample(), i/12)
        self.assertEqual(gate.update(sample("lt"), .5)[2], -1)
        self.assertEqual(gate.update(sample("lt"), .55)[2], 0)
        self.assertEqual(gate.update(sample("rt", axes=(1, 0, 0, 0)), .6)[2], 0)

    def base_driver(self):
        drive = pad.Driver.__new__(pad.Driver)
        drive.gate = pad.Gate()
        drive.gate.base = drive.gate.ready = True
        drive.wheels, drive.pivot = Mock(blocked=False), Mock()
        drive.speed = lambda key: 1.
        drive.strafe = drive.gripping = False
        drive.drive = np.zeros(3)
        return drive

    def test_base_direction_and_stop(self):
        drive = self.base_driver()
        drive.step(sample(axes=(0, 0, .5, -.8)), 1., .03)
        vx, yaw, vy = drive.wheels.command.call_args.args
        self.assertTrue(vx > 0 and yaw < 0 and vy == 0)
        drive.step(sample(), 1.03, .03)
        drive.wheels.command.assert_called_with(0., 0.)
        drive.strafe = True
        drive.step(sample(axes=(0, 0, -1, 1)), 1.06, .03)
        vx, yaw, vy = drive.wheels.command.call_args.args
        self.assertTrue(vx < 0 and yaw == 0 and vy > 0)
        drive.step(sample("y", axes=(0, 0, 1, 0)), 1.09, .03)
        drive.wheels.command.assert_called_with(0., 0.)
        drive.pivot.step.assert_not_called()

    def test_full_stick_tracks_live_panel_limits(self):
        drive = self.base_driver()
        settings = dict(forward=1.5, reverse=1.2, turn=1.4)
        drive.speed = settings.__getitem__
        for strafe, rx, ry, expected in [
                (False, 0, -1, (1.5, 0, 0)), (False, 0, 1, (-1.2, 0, 0)),
                (False, 1, 0, (0, -1.4, 0)), (True, -1, 0, (0, 0, 1.5))]:
            drive.strafe = strafe
            for i in range(60):
                drive.step(sample(axes=(0, 0, rx, ry)), i*.05, .05)
            np.testing.assert_allclose(drive.wheels.command.call_args.args, expected)
        settings["forward"] = .2
        drive.step(sample(axes=(0, 0, -1, 0)), 3., .05)
        np.testing.assert_allclose(drive.wheels.command.call_args.args, (0, 0, .2))

    def test_slow_frames_with_continuous_input_keep_driving(self):
        drive = self.base_driver()
        pipe = Mock()
        feed = Feed(SimpleNamespace(stdout=pipe, poll=lambda: None))
        for frame in range(3):
            now = 1. + frame * .25
            packets = [[now - i/100, [0, 0, 0, -1], []] for i in reversed(range(25))]
            pipe.read.side_effect = [b"".join((json.dumps(p)+"\n").encode() for p in packets), None]
            with patch('pad_panel.time.monotonic', return_value=now):
                drive.step(feed.read(), now, .05)
            self.assertTrue(drive.gate.ready)
            self.assertAlmostEqual(drive.wheels.command.call_args.args[0], .03*(frame+1))

    def test_fresh_packet_cannot_mask_a_real_sampling_gap(self):
        pipe = Mock()
        feed = Feed(SimpleNamespace(stdout=pipe, poll=lambda: None))
        pipe.read.side_effect = [b'[1.0, [0,0,0,0], []]\n', None,
                                 b'[1.01, [0,0,0,0], []]\n[1.25, [0,0,0,-1], []]\n', None]
        with patch('pad_panel.time.monotonic', side_effect=[1.01, 1.26]):
            feed.read()
            with self.assertRaisesRegex(RuntimeError, "超时"):
                feed.read()

    def test_feed_keeps_short_y_press_and_discards_old_motion(self):
        packets = ["test pad", [1., [1, 0, 0, 0], ["y"]], [1.01, ZERO, []]]
        pipe = io.BytesIO(b"".join((json.dumps(x)+"\n").encode() for x in packets))
        feed = Feed(SimpleNamespace(stdout=pipe, poll=lambda: None))
        with patch('pad_panel.time.monotonic', side_effect=[1.02, 1.03, 1.2]):
            axes, buttons = feed.read()
            self.assertEqual(tuple(axes), ZERO)
            self.assertIn("y", buttons)
            self.assertFalse(feed.read()[1])
            with self.assertRaisesRegex(RuntimeError, "超时"):
                feed.read()

    def test_stall_does_not_replay_expired_pad_or_gripper_actions(self):
        pipe = io.BytesIO(b'[1.0, [0,0,0,0], ["up","rt","b","y"]]\n'
                          b'[1.1, [0,0,0,0], []]\n[1.2, [0,0,0,0], []]\n')
        feed = Feed(SimpleNamespace(stdout=pipe, poll=lambda: None))
        with patch('pad_panel.time.monotonic', return_value=1.21):
            self.assertEqual(feed.read()[1], {"b", "y"})


if __name__ == "__main__":
    unittest.main()
