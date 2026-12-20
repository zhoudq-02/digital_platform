"""Water line regression tests, using the USD Python environment."""
import runpy
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
try:
    from pxr import Usd, UsdGeom
except ImportError:
    Usd = None


HALL = Path(__file__).resolve().parents[1]


@unittest.skipUnless(Usd, "requires the USD Python environment")
class WaterHoseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = runpy.run_path(str(HALL / "restroom_spray.py"))
        stage = Usd.Stage.Open(str(HALL / "restroom.usda"))
        curve = UsdGeom.BasisCurves.Get(stage, cls.s["HOSE"])
        cls.home = np.array(curve.GetPointsAttr().Get(), dtype=float)
        cls.guide, _ = cls.s["_port"](stage, cls.s["GUIDE"], cls.s["CHASSIS"])
        cls.end, cls.axis = cls.s["_port"](stage, cls.s["TOOL"] + "/SprayPort", cls.s["CHASSIS"])

    def setUp(self):
        self.router = self.s["WaterLineRoute"](self.home[0], np.array([0,0,1]), self.guide, "tank", "tool", "guide")
        self.query = SimpleNamespace(sweep_sphere_all=lambda *args: None)
        self.reset()

    def reset(self):
        self.router.reset_scene(self.query, lambda *xyz: np.array(xyz), np.zeros(3), self.s["Rotation"].identity())

    def test_updates_leave_topology_in_asset(self):
        # The per-frame writer may only override the points and their bounds.
        stage = Usd.Stage.Open(str(HALL / "restroom.usda"))
        curve = UsdGeom.BasisCurves.Get(stage, self.s["HOSE"])
        session = stage.GetSessionLayer()
        with Usd.EditContext(stage, session):
            for delta in (0., .01, 0.):
                moved = self.home.copy()
                moved[-1, 2] += delta
                self.s["_write_points"](curve, moved.astype(np.float32))
                self.assertEqual(list(curve.GetCurveVertexCountsAttr().Get()), [len(self.home)])
                self.assertEqual(curve.GetVisibilityAttr().Get(), UsdGeom.Tokens.inherited)
        spec = session.GetPrimAtPath(self.s["HOSE"])
        self.assertEqual(set(spec.attributes.keys()), {"points", "extent"})

    def test_continuous_pick_and_return(self):
        points = self.home
        for height in np.r_[np.linspace(0, .30, 61), np.linspace(.30, 0, 61), np.zeros(60)]:
            self.reset()
            end = self.end + [0, 0, height]
            new = self.router.deform(points, self.home, end, self.axis, 1/60)
            self.assertEqual(new.shape, self.home.shape)
            np.testing.assert_allclose(new[:4], self.home[:4])
            np.testing.assert_allclose(new[4], self.guide)
            np.testing.assert_allclose(new[-1], end)
            self.assertLess(np.linalg.norm(new - points, axis=1).max(), .021)
            points = new
        np.testing.assert_allclose(points, self.home, atol=1e-5)

    def test_detour_preserves_corners_and_vertex_count(self):
        route = self.home[[0, 1, 2, 3, 4, 6, 9, 13, 16, 17]]
        # Obstruct intermediate blends to exercise the full detour.
        self.router.clear = lambda span: False
        result = self.router.fit_route(route, self.home)
        self.assertEqual(result.shape, self.home.shape)
        for corner in route:
            self.assertLess(np.linalg.norm(result - corner, axis=1).min(), 1e-8)
        np.testing.assert_array_equal(result[-2:], self.home[-2:])

    def test_local_slide_keeps_both_ends(self):
        def wall(radius, origin, direction, length, report, *args):
            if min(origin[2], origin[2]+length*direction[2]) < 0:
                report(SimpleNamespace(collision="/floor", normal=[0., 0., 1.],
                                       distance=max(0., -origin[2] / direction[2])))
        self.query.sweep_sphere_all = wall
        span = np.array([[0., 0., .05], [.04, 0., -.003], [.08, 0., .05]])
        result = self.router._slide(span)
        self.assertTrue(self.router.clear(result))
        self.assertGreater(result[1, 2], 0.)
        np.testing.assert_array_equal(result[[0, -1]], span[[0, -1]])

    def test_blocked_port_does_not_publish_a_clipping_line(self):
        def obstacle(radius, origin, direction, length, report, *args):
            if np.linalg.norm(origin - self.end) < .001:
                report(SimpleNamespace(collision="/obstacle", distance=0.))
        self.query.sweep_sphere_all = obstacle
        self.assertIsNone(self.router.deform(self.home, self.home, self.end, self.axis, 1/60))
        self.assertEqual(self.router.failure, "terminal")
