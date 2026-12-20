"""Surface coverage for the editor and for measured tool poses, in world metres."""
import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
from scipy.spatial import cKDTree

from cleaning_points import sample
from restroom_motion import ToolMotion

LIVE = Sdf.Path('/CleaningAreaLive')
PITCH = .004
PLANNED = (.12, .68, 1.)
SELECTED = (1., .77, .12)
CLEANED = (.13, .96, .44)


def _tiles(surface, stage, strokes):
    """Subdivide only the work side of each mesh. Keep openings and curved rims."""
    if surface.counter:
        mesh = UsdGeom.Mesh.Get(stage, surface.path)
        xf = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(mesh.GetPrim()))
        points = np.asarray(mesh.GetPointsAttr().Get()) @ xf[:3,:3] + xf[3,:3]
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        starts = (np.cumsum(counts)-counts)[counts == 4]
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())[starts[:,None]+np.arange(4)]
        indices = indices[(points[indices,2] > surface.high[2]-.0001).all(axis=1)]
        quads = points[indices]
    else:
        quads = surface.quads
    path = np.concatenate(strokes)[:,:3]
    low, high = path.min(0)-.125, path.max(0)+.125
    quads = quads[((quads.max(1) >= low) & (quads.min(1) <= high)).all(1)]
    edges = np.roll(quads, -1, axis=1)-quads
    normals = np.cross(edges[:,0], -edges[:,3])
    normals /= np.maximum(np.linalg.norm(normals, axis=1)[:,None], 1e-12)
    lengths = np.linalg.norm(edges, axis=2)
    sizes = np.maximum(1, np.ceil(np.maximum(lengths[:,:2], lengths[:,2:])/PITCH)).astype(int)
    vertices, faces, directions = [], [], []
    offset = 0
    for m,n in np.unique(sizes,axis=0):
        take = (sizes == [m,n]).all(1)
        q = quads[take]
        u = np.linspace(0.,1.,m+1)[None,None,:,None]
        v = np.linspace(0.,1.,n+1)[None,:,None,None]
        a,b,c,d = (p[:,None,None,:] for p in q.transpose(1,0,2))
        grid = ((1-u)*a+u*b)*(1-v) + ((1-u)*d+u*c)*v
        ids = np.arange(grid.size//3).reshape(grid.shape[:-1])+offset
        faces.append(ids[:,:-1,:-1].reshape(-1,1)+[0,1,m+2,m+1])
        vertices.append(grid.reshape(-1,3))
        directions.append(np.repeat(normals[take],m*n,axis=0))
        offset += grid.size//3
    vertices = np.vstack(vertices)
    faces = np.vstack(faces).astype(np.int32)
    directions = np.vstack(directions)
    centers = vertices[faces].mean(1)
    keep = ((centers >= low) & (centers <= high)).all(1)
    if surface.tool != "vacuum":
        keep &= directions[:,2] >= -.15
    if surface.counter:
        for lo,hi in surface.obstacles:
            keep &= ~((centers[:,:2] >= lo) & (centers[:,:2] <= hi)).all(1)
    # A slight offset on the working side avoids flicker with the surface.
    offsets = np.zeros_like(vertices)
    for i in range(4):
        offsets[faces[:,i]] = directions
    return (vertices+.0014*offsets).astype('f'), faces[keep], centers[keep], directions[keep]


class AreaMap:
    def __init__(self, stage, surface, strokes, forward, origin, footprint):
        self.surface = surface
        self.forward, self.origin = forward, origin
        self.half = np.asarray(footprint)*.5
        self.radius = np.linalg.norm([*self.half,.030])
        # A short custom stroke must not shrink the denominator. Only the
        # shared vanity counter needs local cropping around its assigned bay.
        bounds = strokes if surface.kind == 'Vanity' else [surface.quads.reshape(-1, 3)]
        self.vertices, self.faces, self.centers, self.normals = _tiles(surface, stage, bounds)
        self.weights = None
        if surface.kind != 'Vanity':
            a, b, c, d = self.vertices[self.faces].transpose(1, 0, 2)
            areas = np.linalg.norm(np.cross(c-a, d-b), axis=1).astype(float) * .5
            self.weights = areas / areas.sum()
        self.tree = cKDTree(self.centers)
        self.plan = np.zeros(len(self.centers), dtype=bool)
        self.done = np.zeros_like(self.plan)
        for stroke in strokes:
            # Breaks between strokes are lifts. Never sweep across them.
            rows = sample(stroke, .005, preserve=True) if len(stroke)>1 else stroke
            for row in rows:
                self.plan[self.at(row)] = True

    def area_fraction(self, *, measured):
        """Area-weighted fraction of the complete tool-specific bowl surface."""
        if self.weights is None:
            return None
        return float(self.weights[self.done if measured else self.plan].sum())

    def at(self, row):
        rotation = None
        if self.surface.tool != 'brush':
            rotation = ToolMotion.orientation(row[3:], self.forward, self.surface.tool,
                                              self.surface.kind, row[:3]-self.origin)
        point = row[:3]
        if self.surface.tool == 'vacuum' and not self.surface.counter:
            # The measured working point includes the air gap. On steep
            # porcelain this shifts the projected edge of the nozzle.
            point = point + ToolMotion.vacuum_gap(self.surface.kind, row[3:]) * row[3:]
        return self.hits(point, rotation, row[3:])

    def hits(self, point, rotation, normal):
        ids = np.asarray(self.tree.query_ball_point(point, self.radius), dtype=int)
        ids = ids[self.normals[ids] @ normal > .35]
        delta = self.centers[ids]-point
        if self.surface.tool == 'brush':
            return ids[np.linalg.norm(delta, axis=1) <= self.half[0]]
        frame = rotation.as_matrix()
        if self.surface.counter:
            # Project the tilted suction lip onto the horizontal counter.
            plane = frame[:2,:2]
            if abs(np.linalg.det(plane)) < .01:
                return ids[:0]
            xy = delta[:,:2] @ np.linalg.inv(plane).T
            inside = (np.abs(xy) <= self.half).all(1) & (abs(delta[:,2]) <= .030)
        else:
            local = delta @ frame
            inside = (np.abs(local) <= [*self.half,.030]).all(1)
        return ids[inside]


class Region:
    """One translucent, non-physical mesh. Only its visible face list changes."""
    def __init__(self, stage, path, area, color, opacity):
        self.area = area
        self.mesh = mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreateSubdivisionSchemeAttr('none')
        mesh.CreateDoubleSidedAttr(True)
        mesh.GetPrim().CreateAttribute('primvars:doNotCastShadows', Sdf.ValueTypeNames.Bool).Set(True)
        vertices = area.vertices
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices))
        mesh.CreateExtentAttr([Gf.Vec3f(*p.tolist()) for p in (vertices.min(0), vertices.max(0))])
        mat = UsdShade.Material.Define(stage, path.AppendChild('Tint'))
        shader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild('Surface'))
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color)*.16)
        shader.CreateInput('opacity',Sdf.ValueTypeNames.Float).Set(opacity)
        shader.CreateInput('ior', Sdf.ValueTypeNames.Float).Set(1.)
        shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.12)
        mat.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput('surface', Sdf.ValueTypeNames.Token))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

    def show(self, mask):
        faces = self.area.faces[mask]
        self.mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.full(len(faces),4,np.int32)))
        self.mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(faces.ravel()))
        self.mesh.GetVisibilityAttr().Set('inherited' if len(faces) else 'invisible')


class Overlay:
    def __init__(self, stage, path, area, *, live=False):
        self.stage, self.area = stage, area
        self.dirty = True
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            UsdGeom.Xform.Define(stage, path)
            self.plan = Region(stage, path.AppendChild('Planned'), area, PLANNED, .24)
            self.highlight = Region(stage, path.AppendChild('Measured' if live else 'Selected'),
                                    area, CLEANED if live else SELECTED, .25 if live else .45)
        if live:
            self.update()

    def observe(self, point, rotation, normal):
        ids = self.area.hits(point, rotation, normal)
        if not self.area.done[ids].all():
            self.area.done[ids] = True
            self.dirty = True

    def update(self, selected=None):
        if not self.dirty and selected is None:
            return
        mask = self.area.done
        if selected is not None:
            mask = np.zeros_like(mask)
            mask[self.area.at(selected)] = True
        with Usd.EditContext(self.stage, self.stage.GetSessionLayer()), Sdf.ChangeBlock():
            self.plan.show(self.area.plan & ~mask)
            self.highlight.show(mask)
        self.dirty = False
