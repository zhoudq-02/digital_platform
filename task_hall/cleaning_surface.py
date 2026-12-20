"""Project picked positions onto the actual USD work surface, in world metres."""
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics


class WorkSurface:
    def __init__(self, stage, entry, action):
        self.path = action.surface
        self.paths = (self.path, action.extra_surface) if action.extra_surface else (self.path,)
        self.tool = action.tool
        self.kind = entry.GetName().rstrip("0123456789")
        cache = UsdGeom.XformCache()
        prim = stage.GetPrimAtPath(self.path)
        opening = prim.GetAttribute("cleaning:apertureRadii").Get()
        self.counter = prim.IsA(UsdGeom.Cube) or opening is not None
        self.aperture = np.array(opening if opening is not None else [.209, .185])
        if self.counter:
            box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
            bounds = box.ComputeWorldBound(prim).ComputeAlignedRange()
            self.low, self.high = np.array(bounds.GetMin()), np.array(bounds.GetMax())
            self.basins = {}
            for other in entry.GetParent().GetChildren():
                if other.GetName().startswith("Vanity"):
                    path, = other.GetRelationship("cleaning:fixture").GetTargets()
                    xf = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))
                    self.basins[other.GetName()] = np.array(xf.ExtractTranslation())[:2]
            self.current = entry.GetName()
            self.obstacles = []
            for obj in Usd.PrimRange(prim.GetParent(), Usd.TraverseInstanceProxies()):
                if not obj.HasAPI(UsdPhysics.CollisionAPI) or obj.GetName() == "Vessel":
                    continue
                if obj.GetAttribute("physics:collisionEnabled").Get() is False:
                    continue
                bounds = box.ComputeWorldBound(obj).ComputeAlignedRange()
                low, high = np.array(bounds.GetMin()), np.array(bounds.GetMax())
                if low[2] < self.high[2]+.12 and high[2] > self.high[2]+.003:
                    self.obstacles.append((low[:2]-.005, high[:2]+.005))
            return
        # Share the same tool-specific faces between picking, preview and
        # measurement. Only the toilet vacuum spans two distinct meshes.
        groups = [self._faces(stage.GetPrimAtPath(path), cache) for path in self.paths]
        self.ends = np.cumsum([len(group) for group in groups])
        self.quads = np.vstack(groups)
        v = np.vstack((self.quads[:, [0, 1, 2]], self.quads[:, [0, 2, 3]]))
        self.a, self.b, self.c = v[:,0], v[:,1]-v[:,0], v[:,2]-v[:,0]
        n = np.cross(self.b, self.c)
        self.norm = n / np.maximum(np.linalg.norm(n,axis=1)[:,None], 1e-15)
        self.u = np.cross(self.c, n)
        self.v = np.cross(n, self.b)
        self.den = np.maximum(np.sum(n*n,axis=1), 1e-20)

    def _faces(self, prim, cache):
        mesh = UsdGeom.Mesh(prim)
        if not mesh:
            raise ValueError("当前洁具缺少清扫曲面")
        xf = np.array(cache.GetLocalToWorldTransform(prim))
        vertices = np.asarray(mesh.GetPointsAttr().Get(), dtype=float) @ xf[:3, :3] + xf[3, :3]
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        starts = (np.cumsum(counts)-counts)[counts == 4]
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())[starts[:, None]+np.arange(4)]
        sides = 48 if self.kind == "Toilet" else 72
        # Ring indices follow each fixture's authored outside-to-inside profile.
        bands = {"OvalSeat": (2, 6), "CeramicBowl": (0, 5),
                 "PanAndFootPlatforms": (1, 8), "WallHungBowl": (1, 10)}
        if self.kind == "Vanity":
            first, last = 9, 18
        elif self.tool == "vacuum":
            first, last = bands[prim.GetName()]
        else:
            first, last = {"Toilet": (6, 10), "Squat": (8, 15), "Urinal": (10, 18)}[self.kind]
        ring = indices.min(axis=1)//sides
        return vertices[indices[(ring >= first) & (ring < last)]]

    def point(self, xyz):
        return self.project(xyz)[0]

    def project(self, xyz):
        """Return the projected pose and the mesh it actually landed on."""
        p = np.asarray(xyz, dtype=float)
        if p.shape != (3,) or not np.isfinite(p).all():
            raise ValueError("清扫点坐标无效")
        if self.counter:
            if (abs(p[2]-self.high[2]) > .008 or np.any(p[:2] < self.low[:2]) or
                    np.any(p[:2] > self.high[:2])):
                raise ValueError("请点击台面上表面")
            nearest = min(self.basins, key=lambda k: np.linalg.norm(self.basins[k]-p[:2]))
            if nearest != self.current:
                raise ValueError("这里属于 " + nearest[-2:] + " 号洗手台，请切换编号")
            if np.linalg.norm((p[:2]-self.basins[nearest])/self.aperture) < 1.:
                raise ValueError("水盆内请切换到喷水工具")
            if any(np.all(p[:2] >= lo) and np.all(p[:2] <= hi) for lo, hi in self.obstacles):
                raise ValueError("请避开龙头、皂液器和挡板")
            return np.array([p[0],p[1],self.high[2],0.,0.,1.]), self.path
        delta = p-self.a
        u = np.sum(delta*self.u, axis=1)/self.den
        v = np.sum(delta*self.v, axis=1)/self.den
        # Permit small differences between the rendered and triangulated surfaces.
        u, v = np.maximum(u,0.), np.maximum(v,0.)
        factor = np.maximum(u+v,1.)
        foot = self.a + (u[:,None]*self.b+v[:,None]*self.c)/factor[:,None]
        distance = np.linalg.norm(p-foot,axis=1)
        i = int(np.argmin(distance))
        normal = self.norm[i]
        if distance[i] > .008 or np.linalg.norm(normal) < .99:
            raise ValueError("请点击当前工具对应的洁具表面")
        if normal[2] < -.15 and self.tool != "vacuum":
            raise ValueError("请选择洁具的工作面，避开背面和外壁")
        # Both triangle batches are in the same order as the original quads.
        source = self.paths[np.searchsorted(self.ends, i % len(self.quads), side="right")]
        return np.r_[foot[i], normal], source

    def connect(self, a, b):
        # If a stroke would cut through air, leave separate approach moves.
        count = max(1, int(np.ceil(np.linalg.norm(b[:3]-a[:3])/.008)))
        if count > 200:
            return None
        rows = [a]
        for xyz in np.linspace(a[:3], b[:3], count+1)[1:-1]:
            try:
                row = self.point(xyz)
            except ValueError:
                return None
            if np.linalg.norm(row[:3]-xyz) > .003 or row[3:] @ rows[-1][3:] < .9:
                return None
            rows.append(row)
        if rows[-1][3:] @ b[3:] < .9:
            return None
        return rows[1:] + [b]
