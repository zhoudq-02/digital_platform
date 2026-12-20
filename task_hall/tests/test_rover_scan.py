"""Range guard regressions, independent of the Kit renderer."""
from pathlib import Path
import runpy
import tempfile
import unittest

import numpy as np

scan = runpy.run_path(str(Path(__file__).resolve().parents[1] / "rover_scan.py"))
sweep = scan["sweep"]
body = (.280, .360, .289, 1.15)


class ScanTests(unittest.TestCase):
    def test_unit_beams_and_direct_return(self):
        for side in (False, True):
            beams = scan["beams"](side)
            np.testing.assert_allclose(np.linalg.norm(beams, axis=1), 1.)
            self.assertTrue(np.any(np.all(beams == (0, 0, 1), axis=1)))

    def test_translation_turning_and_exit(self):
        front = np.array([[.30, 0., .35]])
        rear = np.array([[-.38, 0., .35]])
        side = np.array([[0., .31, .25]])
        corner = np.array([[.24, .31, .25]])
        self.assertEqual(sweep(front, body, .3, 0, 0), 0.)
        self.assertEqual(sweep(front, body, -.3, 0, 0), 1.)
        self.assertEqual(sweep(rear, body, -.3, 0, 0), 0.)
        self.assertEqual(sweep(side, body, 0, 0, .25), 0.)
        self.assertEqual(sweep(side, body, .3, 0, 0), 1.)
        self.assertEqual(sweep(corner, body, 0, .65, 0), 0.)
        self.assertEqual(sweep(corner, body, 0, -.65, 0), 1.)
        self.assertEqual(sweep(np.array([[.30, 0, -.02], [.30, 0, 1.9]]), body, .3, 0, 0), 1.)

    def test_approach_and_dynamic_clearance(self):
        stationary = np.array([[.42, 0, .4]])
        factor = sweep(stationary, body, .5, 0, 0)
        self.assertTrue(0 < factor < 1)
        target = np.array([True])
        self.assertEqual(sweep(stationary, body, .05, 0, 0, target, target), 0.)
        close = np.array([[.31, 0, .4]])
        self.assertGreater(sweep(close, body, .05, 0, 0, target), 0.)
        self.assertEqual(sweep(close, body, .05, 0, 0), 0.)

    def test_export_world_cloud(self):
        scanner = scan['Scanner'].__new__(scan['Scanner'])
        scanner.world = np.array([[.1, .2, .3], [-1., 2., .34]])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'out' / 'sample.ply'
            scanner.save(path)
            self.assertIn("element vertex 2", path.read_text())
            np.testing.assert_allclose(np.loadtxt(path, skiprows=8), scanner.world)


if __name__ == "__main__":
    unittest.main()
