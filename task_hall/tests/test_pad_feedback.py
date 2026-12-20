"""Exercise simulator input feedback without a physical device or RTX."""
import asyncio
from contextlib import nullcontext
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pad_control import Gate
from pad_input import BUTTONS, SDLPad, Sample
from pad_panel import Feed, GamepadPanel
from pad_view import ORDER, key_names, render

ZERO = (0.,) * 4


def stream(*packets):
    pipe = io.BytesIO(b"".join((json.dumps(x) + "\n").encode() for x in packets))
    return Feed(SimpleNamespace(stdout=pipe, poll=lambda: None))


class FeedbackTests(unittest.TestCase):
    def test_controller_is_polled_once_and_analog_levels_survive(self):
        pad = SDLPad.__new__(SDLPad)
        pad.device, pad.lib, pad.triggers = 1, Mock(), set()
        axes = [32767, -32768, 0, 0, 8192, 24576]
        pad.lib.SDL_GameControllerGetAxis.side_effect = lambda _, i: axes[i]
        pad.lib.SDL_GameControllerGetButton.side_effect = lambda _, i: i in {0, 4, 5, 6, 7, 8, 9, 10}
        sample = pad.read()
        self.assertEqual(sample.axes, (1., -1., 0., 0.))
        self.assertEqual(sample.trigger_values, (.25, .75))
        self.assertEqual(sample.buttons, {'a', 'back', 'guide', 'start', 'l3', 'r3', 'lb', 'rb', 'rt'})
        self.assertEqual(pad.lib.SDL_GameControllerGetAxis.call_count, 6)
        self.assertEqual(pad.lib.SDL_GameControllerGetButton.call_count, len(BUTTONS))
        axes[5] = 16384
        self.assertIn('rt', pad.read().buttons)
        axes[5] = 8192
        self.assertNotIn('rt', pad.read().buttons)

    def test_visual_buttons_do_not_block_center_or_gripper(self):
        visual = ['a', 'x', 'lb', 'rb', 'l3', 'r3', 'back', 'start', 'guide']
        gate = Gate()
        for t, other in ((1., []), (1.4, []), (1.5, ['lt'])):
            feed = stream([t, ZERO, visual + other, [.7 if other else 0., .1]])
            with patch('pad_panel.time.monotonic', return_value=t):
                command = feed.read()
            self.assertEqual(feed.feedback.buttons, set(visual + other))
            self.assertEqual(command[1], set(other))
            result = gate.update(command, t)
        self.assertTrue(gate.ready)
        self.assertEqual(result[-1], -1)

    def test_short_taps_do_not_extend_commands(self):
        feed = stream([1., ZERO, ['up','right','y'], [0.,0.]],
                      [1.01, ZERO, [], [.1,.25]])
        with patch('pad_panel.time.monotonic', side_effect=[1.01,1.04,1.12]):
            self.assertEqual(feed.read()[1], {'up', 'right', 'y'})
            self.assertEqual(feed.read()[1], set())
            self.assertEqual(key_names(feed.feedback.buttons), '↑ + → + Y')
            self.assertEqual(feed.feedback.trigger_values, (.1,.25))
            feed.read()
            self.assertFalse(feed.feedback.buttons)

    def test_all_buttons_visible_and_no_stale_highlights(self):
        neutral = render(ZERO)
        self.assertEqual(neutral.shape, (308,376,4))
        for button in ORDER:
            with self.subTest(button=button):
                self.assertFalse(np.array_equal(neutral, render(ZERO, frozenset({button}))))
        self.assertFalse(np.array_equal(neutral, render((.12,0.,0.,0.))))
        self.assertFalse(np.array_equal(neutral, render(ZERO, triggers=(.15,.30))))
        np.testing.assert_array_equal(render(None, frozenset(ORDER), (1.,1.)), render())


class PreviewTests(unittest.IsolatedAsyncioTestCase):
    async def test_preview_never_starts_motion_and_disconnect_clears_view(self):
        widget = GamepadPanel.__new__(GamepadPanel)
        p = widget.panel = Mock()
        widget.status, widget.key_label, widget.provider = Mock(), Mock(), Mock()
        widget.refresh = Mock()
        widget.displayed = widget.reset_handle = None
        widget.preview_task = asyncio.current_task()
        pad = Mock(feedback=Sample(ZERO, frozenset({'b','a'})))
        pad.read.side_effect = [(ZERO, {'b'}), RuntimeError('手柄已断开')]
        async def tick():
            self.assertEqual(widget.key_label.text, 'A + B')
            widget.show_input(pad.feedback)
            self.assertEqual(widget.provider.set_data_array.call_count, 1)
        p.app.next_update_async = tick
        with patch('pad_panel.reader', return_value=nullcontext(pad)), patch('pad_panel.Driver') as driver:
            await widget.preview()
            driver.assert_not_called()
        p.timeline.play.assert_not_called()
        self.assertEqual(widget.key_label.text, '手柄已断开')
        self.assertIsNone(widget.preview_task)
        array, size = widget.provider.set_data_array.call_args.args
        self.assertEqual(size, [376,308])
        np.testing.assert_array_equal(array, render().ravel())
