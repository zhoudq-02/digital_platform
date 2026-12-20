"""Offline checks for editable coverage intervals, using metres."""
from pathlib import Path
from types import SimpleNamespace
import runpy
import tempfile
import unittest

import numpy as np

points = runpy.run_path(str(Path(__file__).resolve().parents[1] / "cleaning_points.py"))
Route = points["PointRoute"]


def action():
    a = np.array([[0., 0., 0., 0., 0., 1.], [.20, 0., 0., 0., 0., 1.]])
    return SimpleNamespace(strokes=(a, a + [0., .10, 0., 0., 0., 0.]))


class CleaningPoints(unittest.TestCase):
    def test_delete_creates_gap_and_restore(self):
        r = Route(action())
        r.delete(2)
        strokes, marks = r.compile()
        self.assertEqual(len(marks), 11)
        self.assertEqual(len(strokes), 3)
        self.assertAlmostEqual(strokes[0][-1, 0], .06)
        self.assertAlmostEqual(strokes[1][0, 0], .10)
        np.testing.assert_array_equal(strokes[-1], action().strokes[1])
        r.add([.08, 0., 0.])
        self.assertFalse(r.changed)

    def test_new_point_in_control_path_and_coverage(self):
        r = Route(action())
        xyz = [.055, .014, 0.]
        r.add(xyz)
        strokes, marks = Route(action(), r.record()).compile()
        motion = points['sample'](strokes[0], .012, preserve=True)
        for rows in (motion, marks):
            self.assertLess(np.min(np.linalg.norm(rows[:, :3]-xyz, axis=1)), 1e-8)
        r.delete(2)
        self.assertFalse(r.changed)

    def test_removing_neighbor_keeps_extra(self):
        r = Route(action())
        r.add([.06, .01, 0.])
        r.delete(1)
        strokes, marks = Route(action(), r.record()).compile()
        self.assertEqual(len(marks), 12)
        self.assertTrue(any(np.isclose(s[:, 1], .01).any() for s in strokes))

    def test_bad_clicks(self):
        r = Route(action())
        for xyz in ([0., 0., 0.], [.2, 0., .010], [np.nan, 0., 0.]):
            with self.assertRaises(ValueError):
                r.add(xyz)
        self.assertFalse(r.changed)

    def test_visibility_independent_and_persistent(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'dots.json'
            settings = points['PointSettings'](path)
            a = Route(action())
            a.delete(0)
            settings.save(key="A/spray", route=a)
            settings.save(visible=False)
            settings = points['PointSettings'](path)
            self.assertFalse(settings.data['visible'])
            self.assertTrue(Route(action(), settings.data['routes']['A/spray']).changed)
            self.assertNotIn('A/brush', settings.data['routes'])
            settings.save(key='A/spray', route=Route(action()))
            self.assertEqual(settings.data['routes'], {})

    def test_stale_edits_do_not_shift_to_another_location(self):
        a = action()
        saved = Route(a).record()
        a.strokes[0][1, 0] += .010
        with self.assertRaises(ValueError):
            Route(a, saved)


try:
    from pxr import Usd, UsdGeom
except ImportError:
    Usd = None


@unittest.skipIf(Usd is None, "Requires the simulator's USD Python")
class SurfaceEditing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from cleaning_surface import WorkSurface
        from restroom_surfaces import passes_for
        cls.stage = Usd.Stage.Open(str(Path(__file__).resolve().parents[1]/'restroom.usda'))
        cls.entry = cls.stage.GetPrimAtPath('/World/CleaningTargets/Men/Vanity01')
        cls.vac, cls.spray = passes_for(cls.stage, cls.entry, (.2, .023))
        cls.surface = WorkSurface(cls.stage, cls.entry, cls.vac)

    def test_free_point_far_from_defaults_and_reload(self):
        from dataclasses import replace
        # Use a partial route. The full raster now reaches the back edge.
        vacuum = replace(self.vac, strokes=(self.vac.strokes[0][:2],))
        xyz = [1.535, .755, .79]
        for st in vacuum.strokes:
            self.assertGreater(np.min(np.linalg.norm(st[:, :3]-xyz, axis=1)), .12)
        r = Route(vacuum, surface=self.surface)
        r.add(xyz)
        self.assertEqual(len(r.compile()[0]), len(vacuum.strokes)+1)
        r.only = True
        r = Route(vacuum, r.record(), self.surface)
        strokes, marks = r.compile()
        self.assertEqual(len(strokes), 1)
        self.assertEqual(marks.shape, (1, 6))
        np.testing.assert_allclose(marks[0, :3], xyz)
        with self.assertRaises(ValueError):
            r.delete(0)
        r.add([1.14, .74, .79])
        self.assertEqual(len(r.compile()[0]), 1)
        r.add([1.14, 1.37, .79])
        self.assertEqual(len(r.compile()[0]), 2)
        r.delete(2)
        self.assertEqual(len(r.compile()[1]), 2)

    def test_other_fixture_vessel_backsplash_and_off_surface(self):
        for xyz in ([1.06, 1.9, .79], [1.24, 1.02, .79], [1.55, 1.02, .79], [1.08, .7, .66]):
            with self.assertRaises(ValueError):
                self.surface.point(xyz)

    def test_every_surface_has_resolvable_dirt_and_can_be_picked(self):
        from cleaning_surface import WorkSurface
        from restroom_surfaces import passes_for
        cache = UsdGeom.XformCache()
        for wing in self.stage.GetPrimAtPath('/World/CleaningTargets').GetChildren():
            for entry in wing.GetChildren():
                path, = entry.GetRelationship('cleaning:target').GetTargets()
                target = self.stage.GetPrimAtPath(path)
                soil = target.GetChild('Soil')
                self.assertFalse(soil and soil.IsActive())
                for a in passes_for(self.stage, entry, (.2, .023)):
                    surf = WorkSurface(self.stage, entry, a)
                    children = target.GetChild('SurfaceDirt').GetChild(a.tool).GetChildren()
                    self.assertTrue(len(children))
                    for item in children:
                        center = cache.GetLocalToWorldTransform(item).ExtractTranslation()
                        row, source = surf.project(center)
                        self.assertEqual(item.GetAttribute('cleaning:sourceSurface').Get(), source)
                        np.testing.assert_allclose(row[:3], center, atol=.001)
        for mat in self.stage.GetPrimAtPath('/World/CleaningLooks').GetChildren():
            self.assertTrue(mat.GetChild("Mask").GetAttribute("inputs:file").Get().resolvedPath)
