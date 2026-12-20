"""Surface coverage in the USD session layer, without launching Isaac Sim."""
from pathlib import Path
import unittest

import numpy as np

try:
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics
except ImportError:
    Usd = None


@unittest.skipUnless(Usd, "requires USD")
class CoverageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from cleaning_area import AreaMap, Overlay
        from cleaning_surface import WorkSurface
        from restroom_surfaces import passes_for
        cls.AreaMap, cls.Overlay = AreaMap, Overlay
        cls.stage = Usd.Stage.Open(str(Path(__file__).resolve().parents[1]/'restroom.usda'))
        entry = cls.stage.GetPrimAtPath('/World/CleaningTargets/Men/Vanity01')
        vacuum, rinse = passes_for(cls.stage, entry, (.200,.023))
        cls.counter = WorkSurface(cls.stage, entry, vacuum)
        cls.basin = WorkSurface(cls.stage, entry, rinse)
        cls.vacuum, cls.rinse = vacuum, rinse
        target, = entry.GetRelationship('cleaning:target').GetTargets()
        dock = cls.stage.GetPrimAtPath(target.AppendChild('Dock'))
        transform = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(dock))
        cls.forward = transform[0,:3]
        cls.origin = transform[3,:3]-.05*cls.forward

    def counter_area(self, strokes):
        return self.AreaMap(self.stage, self.counter, strokes, self.forward, self.origin, (.2,.023))

    def test_single_point_is_full_tilted_mouth(self):
        from restroom_motion import ToolMotion
        row = self.counter.point([1.20,.675,.790])
        area = self.counter_area((row[None],))
        rot = ToolMotion.orientation(row[3:], self.forward, 'vacuum','Vanity', row[:3]-self.origin)
        plane = rot.as_matrix()[:2,:2]
        xy = (area.centers[area.plan,:2]-row[:2]) @ np.linalg.inv(plane).T
        self.assertLessEqual(np.max(abs(xy[:,0])), .100)
        self.assertLessEqual(np.max(abs(xy[:,1])), .0115)
        np.testing.assert_allclose(np.ptp(xy,axis=0), [.200,.023], atol=.004)

    def test_gap_between_strokes_and_measured_pose(self):
        from scipy.spatial.transform import Rotation
        a,b = [self.counter.point([x,.675,.790]) for x in (1.12,1.36)]
        area = self.counter_area((a[None], b[None]))
        mid = (a[:3]+b[:3])*.5
        self.assertFalse((np.abs(area.centers[area.plan,0]-mid[0])<.055).any())
        path = Sdf.Path('/TestCoverage')
        try:
            overlay = self.Overlay(self.stage, path, area, live=True)
            self.assertFalse(area.done.any())
            rot = Rotation.from_euler('z',90,degrees=True)
            overlay.observe(mid,rot,a[3:])
            overlay.update()
            self.assertTrue(area.done.any())
            self.assertFalse((area.plan & area.done).any())
            self.assertFalse(self.stage.GetRootLayer().GetPrimAtPath(path))
            for child, mask in [('Measured',area.done),('Planned',area.plan)]:
                mesh = UsdGeom.Mesh.Get(self.stage,path.AppendChild(child))
                self.assertFalse(mesh.GetPrim().HasAPI(UsdPhysics.CollisionAPI))
                self.assertEqual(len(mesh.GetFaceVertexCountsAttr().Get()),mask.sum())
        finally:
            with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
                self.stage.RemovePrim(path)

    def test_counter_opening_and_basin_are_distinct(self):
        area = self.counter_area(self.vacuum.strokes)
        xy = area.centers[area.plan,:2]-self.counter.basins[self.counter.current]
        self.assertGreater(np.linalg.norm(xy/self.counter.aperture,axis=1).min(),1.)
        basin = self.stage.GetPrimAtPath(self.rinse.surface)
        origin = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(basin))[3,:3]
        inside = self.AreaMap(self.stage,self.basin,self.rinse.strokes,self.forward,origin,(.05,.07))
        xyz = inside.centers[inside.plan]-origin
        self.assertLess(np.linalg.norm(xyz[:,:2]/self.counter.aperture,axis=1).max(),1.)
        self.assertGreater(np.ptp(xyz[:,2]), .06)
        self.assertGreater(np.linalg.norm(xyz[:,:2],axis=1).min(),.022)

    def test_all_flush_rims_and_exposed_counter_area(self):
        from cleaning_area import _tiles
        from cleaning_surface import WorkSurface
        from restroom_surfaces import passes_for
        from scipy.spatial import cKDTree

        for wing in ("Men", "Women"):
            for number in (1, 2, 3):
                with self.subTest(wing=wing, number=number):
                    entry = self.stage.GetPrimAtPath(f"/World/CleaningTargets/{wing}/Vanity{number:02}")
                    action = passes_for(self.stage, entry, (.200, .023))[0]
                    surface = WorkSurface(self.stage, entry, action)
                    target, = entry.GetRelationship("cleaning:target").GetTargets()
                    dock = self.stage.GetPrimAtPath(target.AppendChild("Dock"))
                    pose = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(dock))
                    forward = pose[0, :3]
                    area = self.AreaMap(self.stage, surface, action.strokes, forward,
                                        pose[3, :3] - .05*forward, (.200, .023))
                    # Use the entire counter, independent of the preview's path bounds.
                    if number == 1:
                        bounds = np.array([surface.low, surface.high])
                        vertices, faces, centers, _ = _tiles(surface, self.stage, [bounds])
                        tree = cKDTree(centers)
                        a, b, c, d = vertices[faces].transpose(1, 0, 2)
                        weights = np.linalg.norm(np.cross(c-a, d-b), axis=1) * .5
                    hit = np.zeros(len(centers), dtype=bool)
                    distances, ids = tree.query(area.centers[area.plan])
                    self.assertLess(distances.max(), 1e-6)
                    hit[ids] = True
                    xy = centers[:, :2]
                    origin = surface.basins[surface.current]
                    rim = np.linalg.norm((xy-origin)/(surface.aperture+.030), axis=1) <= 1.
                    self.assertGreater(rim.sum(), 1000)
                    self.assertTrue(hit[rim].all())
                    bay = np.ones(len(centers), dtype=bool)
                    for neighbor in surface.basins.values():
                        bay &= np.linalg.norm(xy-origin, axis=1) <= np.linalg.norm(xy-neighbor, axis=1)
                    self.assertGreater(weights[hit & bay].sum()/weights[bay].sum(), .97)

    def test_whole_bowl_area_and_planned_reach(self):
        from cleaning_surface import WorkSurface
        from restroom_surfaces import passes_for
        # Use the whole tool-specific surface including occluded portions.
        for key, minimum in [('Toilet01', (.34, .74, .95)), ('Squat02', (.61, .96, .99)),
                             ('Urinal01', (.07, .86, .98))]:
            entry = self.stage.GetPrimAtPath('/World/CleaningTargets/Men/'+key)
            target, = entry.GetRelationship('cleaning:target').GetTargets()
            dock = self.stage.GetPrimAtPath(target.AppendChild('Dock'))
            pose = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(dock))
            forward = pose[0, :3]
            origin = pose[3, :3] - .05*forward
            footprints = [(.2, .023), (.048, .048), (.090, .070)]
            for action, size, limit in zip(passes_for(self.stage, entry, footprints[0]), footprints, minimum):
                with self.subTest(key=key, tool=action.tool):
                    surface = WorkSurface(self.stage, entry, action)
                    area = self.AreaMap(self.stage, surface, action.strokes, forward, origin, size)
                    self.assertGreater(area.area_fraction(measured=False), limit)
                    self.assertEqual(area.area_fraction(measured=True), 0.)
                    area.done[:] = area.plan
                    self.assertEqual(area.area_fraction(measured=True), area.area_fraction(measured=False))
                    if action.tool == 'vacuum':
                        short = self.AreaMap(self.stage, surface, (action.strokes[0][:1],), forward, origin, size)
                        np.testing.assert_allclose(area.weights, short.weights)
                        self.assertLess(short.area_fraction(measured=False), limit)

    def test_continuous_path_covers_between_samples(self):
        stroke = np.stack([self.counter.point([x,.675,.790]) for x in (1.12,1.36)])
        area = self.counter_area((stroke,))
        covered = area.centers[area.plan]
        for x in np.linspace(1.12,1.36,25):
            self.assertLess(np.linalg.norm(covered[:,:2]-[x,.675],axis=1).min(),.005)
