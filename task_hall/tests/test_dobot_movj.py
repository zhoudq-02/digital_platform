"""Offline SDK and virtual-controller adapter tests. All feedback is synthetic."""
import asyncio
from pathlib import Path
import runpy
import unittest
from unittest.mock import Mock, patch

import numpy as np

adapter = runpy.run_path(str(Path(__file__).resolve().parents[1] / "dobot_movj.py"))
sdk = adapter["_sdk"]
COMMAND = b"MovJ(joint={0.500000,40.000000,-135.000000,5.000000,75.000000,0.000000},a=21,v=37,cp=0)"
SYNC = b"MovJ(joint={0.000000,40.000000,-135.000000,5.000000,75.000000,0.000000},a=50,v=50,cp=0)"


def joints(j1):
    return np.array([j1, 40., -135., 5., 75., 0.])


def frame(ms, command, j1, **changes):
    values = dict(len=1440, TestValue=0x0123456789ABCDEF, CRRobotType=103, EnableStatus=1,
                  RobotMode=5, TimeStamp=ms, CurrentCommandId=command, QTarget=joints(j1),
                  QActual=joints(j1))
    data = np.zeros(1, dtype=sdk["MyType"])
    for key, value in {**values, **changes}.items():
        data[key] = value
    return data.tobytes()


class Arm:
    async def steps(self, duration):
        while True:
            await asyncio.sleep(0)
            yield 0., .008


class TestMovJ(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.fb, self.reply = asyncio.StreamReader(), asyncio.StreamReader()
        self.state = Mock(spec=asyncio.StreamWriter)
        self.dash = Mock(spec=asyncio.StreamWriter)

        async def connect(host, port):
            self.assertEqual(host, "127.0.0.1")
            return {30004: (self.fb, self.state), 29999: (self.reply, self.dash)}[port]

        for guard in (patch.object(asyncio, "open_connection", connect),
                      patch("socket.socket.connect", side_effect=AssertionError("real socket"))):
            guard.start()
            self.addCleanup(guard.stop)

    async def plan(self):
        return await adapter["plan"](Arm(), joints(0.), joints(.5), velocity=37, acceleration=21)

    async def test_vendor_movj_and_intermediate_targets(self):
        self.assertIs(adapter["_Dashboard"].MovJ, sdk["DobotApiDashboard"].MovJ)
        self.reply.feed_data(b"0,{42}," + COMMAND + b";")
        self.fb.feed_data(frame(100, 41, 0.) + frame(108, 41, 0.) +
                          frame(116, 42, .2, RobotMode=7, QActual=joints(.1)) +
                          frame(124, 42, .5))
        t, q = await self.plan()
        self.dash.write.assert_called_once_with(COMMAND)
        np.testing.assert_allclose(t, [0., .008, .016])
        np.testing.assert_allclose(q, [joints(0.), joints(.2), joints(.5)])
        self.state.write.assert_not_called()
        self.assert_closed()

    async def test_sync_is_excluded_from_replay(self):
        self.reply.feed_data(b"0,{41}," + SYNC + b";0,{42}," + COMMAND + b";")
        self.fb.feed_data(frame(0, 40, -.5) + frame(8, 41, -.25, RobotMode=7) +
                          frame(16, 41, 0.) + frame(24, 42, .3, RobotMode=7) +
                          frame(32, 42, .5))
        t, q = await self.plan()
        self.assertEqual([c.args[0] for c in self.dash.write.call_args_list], [SYNC, COMMAND])
        np.testing.assert_allclose(t, [0., .008, .016])
        np.testing.assert_allclose(q[:, 0], [0., .3, .5])

    async def test_incompatible_or_busy_controller_never_receives_a_command(self):
        for invalid in (dict(CRRobotType=3), dict(RobotMode=7), dict(RunningStatus=1),
                        dict(EnableStatus=0), dict(ErrorStatus=1), dict(CollisionState=1),
                        dict(RunQueuedCmd=1), dict(PauseCmdFlag=1), dict(TestValue=0),
                        dict(len=1400), dict(QTarget=joints(np.nan))):
            with self.subTest(invalid=invalid):
                self.fb.feed_data(frame(0, 41, 0., **invalid))
                with self.assertRaises(RuntimeError):
                    await self.plan()
                self.dash.write.assert_not_called()

    async def test_rejected_command_is_not_retried(self):
        self.reply.feed_data(b"-1,{}," + COMMAND + b";")
        self.fb.feed_data(frame(0, 41, 0.))
        with self.assertRaisesRegex(RuntimeError, "未确认"):
            await self.plan()
        self.dash.write.assert_called_once_with(COMMAND)
        self.assert_closed()

    async def test_unrelated_or_discontinuous_feedback(self):
        for packet, msg in [(frame(8, 43, .2), "队列"), (frame(80, 42, .3), "时间"),
                            (frame(8, 42, 9.), "跳变")]:
            with self.subTest(reason=msg):
                self.reply.feed_data(b"0,{42}," + COMMAND + b";")
                self.fb.feed_data(frame(0, 41, 0.) + packet)
                with self.assertRaisesRegex(RuntimeError, msg):
                    await self.plan()

    async def test_no_endpoint_only_trajectory(self):
        self.reply.feed_data(b"0,{42}," + COMMAND + b";")
        self.fb.feed_data(frame(0, 41, 0.) + frame(8, 42, .5))
        with self.assertRaisesRegex(RuntimeError, "中间"):
            await self.plan()

    async def test_truncated_packet(self):
        self.reply.feed_data(b"0,{42}," + COMMAND + b";")
        self.fb.feed_data(frame(0, 41, 0.) + frame(8, 42, .25, RobotMode=7)[:-1])
        self.fb.feed_eof()
        with self.assertRaisesRegex(RuntimeError, "中断"):
            await self.plan()
        self.dash.write.assert_called_once_with(COMMAND)
        self.assert_closed()

    async def test_cancel_while_waiting_for_reply(self):
        sent = asyncio.Event()
        self.dash.write.side_effect = lambda data: sent.set()
        self.fb.feed_data(frame(0, 41, 0.))
        task = asyncio.create_task(self.plan())
        await asyncio.wait_for(sent.wait(), 1.)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.dash.write.assert_called_once_with(COMMAND)
        self.assert_closed()

    async def test_simulation_stop_is_not_a_network_error(self):
        class Stopped(Arm):
            async def steps(self, duration):
                await asyncio.sleep(0)
                yield 0., .008
                raise InterruptedError("仿真已停止")

        with self.assertRaisesRegex(InterruptedError, "仿真已停止"):
            await adapter["plan"](Stopped(), joints(0.), joints(.5), 37, 21)
        self.dash.write.assert_not_called()

    def assert_closed(self):
        self.state.close.assert_called_once_with()
        self.dash.close.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
