"""Run with Isaac Sim's USD Python environment (see moveit_nova5/test.sh)."""
from pathlib import Path
import runpy
import unittest

import numpy as np

try:
    from pxr import Usd, UsdGeom, UsdPhysics
except ImportError:
    Usd = None

HALL = Path(__file__).resolve().parents[1]


@unittest.skipUnless(Usd, "requires the USD Python environment")
class RestroomRoutes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stage = Usd.Stage.Open(str((HALL / 'restroom.usda').resolve()))
        cls.passes = staticmethod(runpy.run_path(str(HALL / 'restroom_surfaces.py'))['passes_for'])
        cls.motion = runpy.run_path(str(HALL / 'restroom_motion.py'))['ToolMotion']
        cls.spray = runpy.run_path(str(HALL / 'restroom_spray.py'))

    def test_bowl_passes_cover_distinct_exterior_and_shared_interior(self):
        from cleaning_surface import WorkSurface
        checked = []
        for wing in self.stage.GetPrimAtPath('/World/CleaningTargets').GetChildren():
            for entry in wing.GetChildren():
                kind = entry.GetName().rstrip('0123456789')
                if kind == 'Vanity':
                    continue
                with self.subTest(entry=entry.GetPath()):
                    actions = self.passes(self.stage, entry, (.200, .023))
                    self.assertEqual([a.tool for a in actions], ['vacuum', 'brush', 'spray'])
                    outer, brush, rinse = [WorkSurface(self.stage, entry, a) for a in actions]
                    np.testing.assert_array_equal(brush.quads, rinse.quads)
                    self.assertFalse(set(map(bytes, outer.quads)) & set(map(bytes, brush.quads)))
                    for action in actions:
                        rows = np.concatenate(action.strokes)
                        self.assertTrue(np.isfinite(rows).all())
                        np.testing.assert_allclose(np.linalg.norm(rows[:, 3:], axis=1), 1., atol=1e-6)
                    vacuum, scrub, spray = actions
                    # The gun must descend into the opening, not stop on the rim.
                    for action in (scrub, spray):
                        self.assertGreater(np.ptp(np.concatenate(action.strokes)[:, 2]), .075)
                    with self.assertRaises(ValueError):
                        outer.point(scrub.strokes[-1][-1, :3])
                    with self.assertRaises(ValueError):
                        brush.point(vacuum.strokes[0][0, :3])
                    if kind in ('Toilet', 'Urinal'):
                        flanks = [s for s in vacuum.strokes if abs(s[0, 4]) > .99]
                        self.assertEqual({int(np.sign(s[0, 4])) for s in flanks}, {-1, 1})
                        for stroke in flanks:
                            self.assertGreater(np.ptp(stroke[:, 2]), .10)
                            _, source = outer.project(stroke[0, :3])
                            self.assertEqual(source, scrub.surface)
                    if kind == 'Urinal':
                        self.assertGreater(len(scrub.strokes), 1)
                    checked.append(kind)
        self.assertCountEqual(checked, ['Toilet', 'Squat', 'Urinal'] * 4)

    def test_vacuum_counter_and_rinse_vessel(self):
        cache = UsdGeom.XformCache()
        for wing in ('Men', 'Women'):
            for n in range(1, 4):
                with self.subTest(wing=wing, n=n):
                    entry = self.stage.GetPrimAtPath(f'/World/CleaningTargets/{wing}/Vanity{n:02}')
                    target = self.stage.GetPrimAtPath(entry.GetRelationship('cleaning:target').GetTargets()[0])
                    fixture, = entry.GetRelationship('cleaning:fixture').GetTargets()
                    counter, = target.GetRelationship('cleaning:surface').GetTargets()
                    vac, rinse = self.passes(self.stage, entry, (.200, .023))
                    self.assertEqual((vac.tool, vac.surface), ('vacuum', str(counter)))
                    self.assertEqual((rinse.tool, rinse.surface), ('spray', str(fixture) + '/Porcelain/Vessel'))
                    vessel = self.stage.GetPrimAtPath(rinse.surface)
                    transform = np.array(cache.GetLocalToWorldTransform(vessel))
                    center, basis = transform[3, :3], transform[:3, :3]
                    top = self.stage.GetPrimAtPath(counter)
                    radii = np.array(top.GetAttribute('cleaning:apertureRadii').Get())
                    self.assertTrue(top.IsA(UsdGeom.Mesh))
                    plate = np.asarray(UsdGeom.Mesh(top).GetPointsAttr().Get())
                    transform = np.asarray(cache.GetLocalToWorldTransform(top))
                    rim_z = ((plate @ transform[:3,:3] + transform[3,:3] - center) @ basis.T)[:,2].max()
                    self.assertAlmostEqual(rim_z, np.asarray(UsdGeom.Mesh(vessel).GetPointsAttr().Get())[:,2].max(), places=5)
                    for stroke in vac.strokes:
                        xyz = (stroke[:, :3] - center) @ basis.T
                        self.assertTrue(np.all(np.sum((xyz[:, :2]/radii)**2, axis=1) > 1.))
                    stroke, = rinse.strokes
                    local = (stroke[:, :3] - center) @ basis.T
                    self.assertTrue(np.all((local[:, 2] > rim_z-.13) & (local[:, 2] < rim_z)))
                    self.assertLess(np.linalg.norm(local[-1, :2]), .05)
                    # Project the four edges of the nominal fan onto the rim
                    # plane. The complete jet should enter the opening.
                    forward = np.asarray(cache.GetLocalToWorldTransform(target.GetChild('Dock')))[0, :3]
                    reach = self.spray['BASIN_JET_RANGE']
                    width = self.spray['BASIN_HALF_WIDTH']
                    for row, point in zip(stroke, local):
                        pose = self.motion.orientation(row[3:], forward, 'spray', 'Vanity', row[:3] - center)
                        nozzle = point + basis @ pose.apply([0., 0., -reach])
                        self.assertGreater(nozzle[2], rim_z)
                        self.assertLess(nozzle[0], .06)
                        for side in (-width, width):
                            for depth in (-.007, .007):
                                end = point + basis @ pose.apply([side, depth, 0.])
                                rim = nozzle + (end-nozzle)*((rim_z-nozzle[2])/(end[2]-nozzle[2]))
                                self.assertLess(np.linalg.norm(rim[:2]/radii), 1.)

    def test_other_fixtures_keep_three_passes(self):
        for wing in self.stage.GetPrimAtPath('/World/CleaningTargets').GetChildren():
            for entry in wing.GetChildren():
                if entry.GetName().startswith('Vanity'):
                    continue
                with self.subTest(target=str(entry.GetPath())):
                    passes = self.passes(self.stage, entry, (.200, .023))
                    self.assertEqual([p.tool for p in passes], ['vacuum', 'brush', 'spray'])
                    self.assertTrue(all(p.length > 0 for p in passes))

    def test_counter_reaches_both_sides_with_the_full_suction_head(self):
        points = runpy.run_path(str(HALL / 'cleaning_points.py'))
        cache = UsdGeom.XformCache()
        for wing in ('Men', 'Women'):
            for k in range(1, 4):
                with self.subTest(wing=wing, number=k):
                    entry = self.stage.GetPrimAtPath(f'/World/CleaningTargets/{wing}/Vanity{k:02}')
                    fixture, = entry.GetRelationship('cleaning:fixture').GetTargets()
                    target, = entry.GetRelationship('cleaning:target').GetTargets()
                    vacuum = self.passes(self.stage, entry, (.200, .023))[0]
                    pose = np.array(cache.GetLocalToWorldTransform(self.stage.GetPrimAtPath(fixture)))
                    route = points['PointRoute'](vacuum)
                    strokes, marks = route.compile()
                    self.assertEqual(len(strokes), 1)
                    # A full loop returns to its first point after one turn.
                    xy = ((strokes[0][:,:3] - pose[3,:3]) @ pose[:3,:3].T)[:,:2]
                    angle = np.unwrap(np.arctan2(xy[:,1], xy[:,0]))
                    i, j = np.where(np.triu(np.linalg.norm(xy[:,None]-xy, axis=-1)<1.e-7, k=4))
                    self.assertTrue(np.isclose(abs(angle[j]-angle[i]), 2*np.pi).any())
                    self.assertGreater(len(marks), 150)
                    for group in route.defaults:
                        self.assertLessEqual(np.linalg.norm(np.diff(group[:, :3], axis=0), axis=1).max(), .03001)
                    # Inspect the path between marks too, including every reversal.
                    path = np.vstack([points['sample'](st, .004, preserve=True) for st in strokes])
                    local = (path[:, :3] - pose[3, :3]) @ pose[:3, :3].T
                    nearest = np.maximum(np.abs(local[:, :2]) - [.0115, .100], 0.)
                    top = self.stage.GetPrimAtPath(vacuum.surface)
                    radii = np.asarray(top.GetAttribute('cleaning:apertureRadii').Get())
                    np.testing.assert_allclose(radii, [.160, .240])
                    # The centre stays on stone, but the lip must overhang
                    # the flush opening so it can pick up debris at the edge.
                    self.assertTrue(np.all(np.linalg.norm(local[:, :2]/radii, axis=1) > 1.))
                    self.assertTrue(np.any(np.linalg.norm(nearest/radii, axis=1) < 1.))
                    for side in (-1, 1):
                        xy = local[side*local[:, 1] > 0, :2]
                        # Corner beside the rim, back beside the mirror and the outer apron.
                        self.assertLess(abs(xy[:, 1]).min(), .280)
                        self.assertGreater(xy[:, 0].max(), .270)
                        self.assertGreater(abs(xy[:, 1]).max(), .445)
                        self.assertLess(xy[:, 0].min(), -.203)
                    dirt = self.stage.GetPrimAtPath(target.AppendPath('SurfaceDirt/vacuum'))
                    for patch in dirt.GetChildren():
                        center = np.asarray(cache.GetLocalToWorldTransform(patch).ExtractTranslation())
                        offset = (path[:, :3] - center) @ pose[:3, :3].T
                        self.assertTrue((abs(offset[:, :2]) <= [.0115, .100]).all(axis=1).any(), str(patch))

    def test_real_openings_and_flush_drain(self):
        from collections import Counter
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default'])
        for wing in ('Men', 'Women'):
            wash = self.stage.GetPrimAtPath('/World/Interior/'+wing+'/Wash')
            top = wash.GetChild('Countertop')
            self.assertTrue(top.HasAPI(UsdPhysics.CollisionAPI))
            self.assertEqual(top.GetAttribute('physics:approximation').Get(), 'none')
            # One closed slab with three through holes has Euler characteristic -4.
            mesh = UsdGeom.Mesh(top)
            p = np.asarray(mesh.GetPointsAttr().Get())
            quads = np.array(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 4)
            edges = Counter(tuple(sorted((i,j))) for quad in quads
                            for i,j in zip(quad, np.roll(quad,1)))
            self.assertEqual(set(edges.values()), {2})
            self.assertEqual(len(p)-len(edges)+len(quads), -4)
            def local_bounds(obj):
                return cache.ComputeRelativeBound(obj, wash).ComputeAlignedRange()
            front = local_bounds(wash.GetChild('CabinetFront'))
            for panel in ('EndPanel0', 'EndPanel2'):
                self.assertAlmostEqual(local_bounds(wash.GetChild(panel)).GetMin()[0],
                                       front.GetMax()[0], places=6)
            for n in (1,2,3):
                fixture = wash.GetChild('Basin%02d'%n)
                self.assertFalse(fixture.GetChild('Mixer').IsActive())
                vessel = fixture.GetChild('Porcelain').GetChild('Vessel')
                drain = fixture.GetChild('Waste').GetChild('Strainer')
                self.assertTrue(vessel.HasAPI(UsdPhysics.CollisionAPI))
                self.assertTrue(drain.HasAPI(UsdPhysics.CollisionAPI))
                height = lambda obj: cache.ComputeWorldBound(obj).ComputeAlignedRange()
                z = height(top).GetMax()[2]
                self.assertAlmostEqual(height(vessel).GetMax()[2], z, places=5)
                self.assertGreater(local_bounds(vessel).GetMin()[0], front.GetMax()[0])
                self.assertLess(height(drain).GetMax()[2], z-.115)
                self.assertGreater(height(drain).GetMin()[2],
                                   height(wash.GetChild('SuspendedBase')).GetMax()[2])

    def test_new_obstacle_between_turns_blocks_the_counter_pass(self):
        entry = self.stage.GetPrimAtPath('/World/CleaningTargets/Men/Vanity02')
        fixture, = entry.GetRelationship('cleaning:fixture').GetTargets()
        path = fixture.AppendChild('TestObstacle')
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()):
            try:
                # This box intersects a long side sweep, clear of both endpoints.
                box = UsdGeom.Cube.Define(self.stage, path)
                box.CreateSizeAttr(.04)
                box.AddTranslateOp().Set((.05, .30, .020))
                UsdPhysics.CollisionAPI.Apply(box.GetPrim())
                with self.assertRaisesRegex(RuntimeError, '障碍物'):
                    self.passes(self.stage, entry, (.200, .023))
            finally:
                self.stage.RemovePrim(path)

    def test_deployed_vacuum_clears_spout_dispenser_and_splashback(self):
        import itertools
        cache = UsdGeom.XformCache()
        box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default'])
        tool = self.stage.GetPrimAtPath('/World/Robot/DetachableTools/Vacuum')
        parts = {}
        for p in Usd.PrimRange(tool):
            if not p.HasAPI(UsdPhysics.CollisionAPI) or p.GetParent().GetChild(p.GetName()+'Extended'):
                continue
            b = box.ComputeRelativeBound(p,tool).ComputeAlignedRange()
            corners = itertools.product(*zip(b.GetMin(), b.GetMax()))
            parts[p.GetName()] = np.array(list(corners)) - [0.,.086,.228]
        self.assertIn('ShaftExtended',parts)
        sample = runpy.run_path(str(HALL / 'cleaning_points.py'))['sample']
        for wing in ('Men','Women'):
            for n in (1,2,3):
                entry = self.stage.GetPrimAtPath(f'/World/CleaningTargets/{wing}/Vanity{n:02}')
                fixture, = entry.GetRelationship('cleaning:fixture').GetTargets()
                tap = self.stage.GetPrimAtPath(fixture.AppendChild('WallMixer'))
                wash = tap.GetParent().GetParent()
                obstacles = [(obj, .025) for obj in tap.GetChildren()]
                obstacles += [(wash.GetChild(name), .005) for name in
                              ('Splashback', 'Soap0', 'Soap1', 'SoapPump0', 'SoapPump1',
                               'PumpLever0', 'PumpLever1')]
                target, = entry.GetRelationship('cleaning:target').GetTargets()
                dock = self.stage.GetPrimAtPath(target.AppendChild('Dock'))
                tf = np.asarray(cache.GetLocalToWorldTransform(dock))
                forward = tf[0,:3]
                origin = tf[3,:3] - .05*forward
                vac = self.passes(self.stage, entry, (.2,.023))[0]
                rows = sample(vac.strokes[0], .008, preserve=True)
                frames = np.array([self.motion.orientation(r[3:],forward,'vacuum','Vanity',
                                     r[:3]-origin).as_matrix().T for r in rows])
                for name, vertices in parts.items():
                    cloud = vertices @ frames + rows[:,None,:3]
                    low, high = cloud.min(1), cloud.max(1)
                    high[:,2] += .045  # include the nozzle height compensation and standoff
                    for obj, clearance in obstacles:
                        self.assertTrue(obj.HasAPI(UsdPhysics.CollisionAPI))
                        b = box.ComputeWorldBound(obj).ComputeAlignedRange()
                        delta = np.maximum(np.maximum(low-b.GetMax(), b.GetMin()-high), 0.)
                        self.assertGreater(np.linalg.norm(delta,axis=1).min(), clearance,
                                           (wing,n,name,obj.GetName()))
