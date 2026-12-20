"""Check clock pacing without importing Isaac Sim or launching the renderer."""
from pathlib import Path
from types import SimpleNamespace
import runpy
import unittest
from unittest.mock import Mock, patch

module = runpy.run_path(str(Path(__file__).resolve().parents[1] / "realtime.py"))
StepBudget = module["StepBudget"]
Realtime = module["Realtime"]


class Pacing(unittest.TestCase):
    def test_whole_substeps_without_long_term_rounding_loss(self):
        budget = StepBudget(120)
        intervals = [.0168, .020, .0241, .0301, .0437] * 500
        advances = [budget.interval(dt) for dt in intervals]
        self.assertTrue(all(abs(t*120 - round(t*120)) < 1e-9 for t in advances))
        self.assertLessEqual(abs(sum(advances) - sum(intervals)), .5/120 + 1e-9)

    def test_stall_cannot_fast_forward(self):
        budget = StepBudget(120)
        self.assertAlmostEqual(budget.interval(3.), 7/120)
        self.assertAlmostEqual(budget.interval(1/60), 1/60)

    def test_short_jitter_is_recovered_inside_control_limit(self):
        budget = StepBudget(120)
        advances = [budget.interval(dt) for dt in (.075, .025, .025)]
        self.assertAlmostEqual(sum(advances), .125)
        self.assertLessEqual(max(advances), .060)

    def test_meter_uses_physics_time_and_discards_pause(self):
        clock = Realtime.__new__(Realtime)
        clock.previous = None
        clock.runner = Mock()
        clock.physics_time = 0.
        clock.budget = StepBudget(120)
        label = SimpleNamespace(text="")
        with patch.object(module["time"], "perf_counter", side_effect=[0., 1., 100., 101.]):
            clock.update(True, label)
            for _ in range(60):
                clock.physics_step(1/120)
            clock.update(True, label)
            self.assertEqual(label.text, "实时倍率 0.50x")
            clock.update(False, label)
            self.assertEqual(label.text, "实时倍率 --")
            clock.update(True, label)
            clock.runner.set_manual_step_size.assert_called_with(1/60)
            for _ in range(120):
                clock.physics_step(1/120)
            clock.update(True, label)
            self.assertEqual(label.text, "实时倍率 1.00x")
