"""Build the recessed washbasins and pierced shared counters (USD, metres)."""
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

HERE = Path(__file__).resolve().parent
SIDES = 72
ANGLES = np.arange(SIDES) * (2*np.pi/SIDES)
UNIT = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))
OPENING = np.array([.160, .240])
TOP = .790
BOTTOM = .742


def mesh(stage, path, vertices, faces, smooth=False):
    shape = UsdGeom.Mesh.Define(stage, path)
    shape.CreateXformOpOrderAttr().Set([])
    points = np.array(vertices, dtype=np.float32)
    shape.CreatePointsAttr().Set(points)
    shape.CreateFaceVertexCountsAttr().Set([len(face) for face in faces])
    shape.CreateFaceVertexIndicesAttr().Set([v for face in faces for v in face])
    shape.CreateExtentAttr().Set([Gf.Vec3f(*p.tolist()) for p in (points.min(0), points.max(0))])
    shape.CreateSubdivisionSchemeAttr().Set('none')
    if smooth:
        normals = np.zeros_like(points)
        for face in faces:
            a, b, c = points[face[:3]]
            normal = np.cross(b-a, c-a)
            normals[face] += normal / max(np.linalg.norm(normal), 1e-10)
        normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-10)
        shape.CreateNormalsAttr().Set(normals)
        shape.SetNormalsInterpolation('vertex')
    UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(shape.GetPrim()).CreateApproximationAttr('none')
    return shape


def countertop(stage, wash, centers):
    # The three bays share the same seam vertices. Keep the perimeter
    # walls only where a top edge has no neighbour.
    points, faces, ids, boundary = [], [], {}, {}
    def vertex(xy):
        key = tuple(np.round(xy, 8))
        if key not in ids:
            ids[key] = len(points)
            points.extend([(*xy, TOP), (*xy, BOTTOM)])
        return ids[key]
    coords = sorted(centers, key=lambda p: p[1])
    limits = [coords[0][1] - (.510 if coords[0][1] > 0 else .470),
              *( .5*(a[1]+b[1]) for a,b in zip(coords, coords[1:])),
              coords[-1][1] + (.470 if coords[-1][1] > 0 else .510)]
    for origin, low, high in zip(coords, limits, limits[1:]):
        outer = []
        corners = np.array([[1.62,high],[1.02,high],[1.02,low],[1.62,low]])
        for j in range(SIDES):
            k, fraction = divmod((j-9) % SIDES, 18)
            outer.append(vertex(corners[k] + (corners[(k+1)%4]-corners[k])*(fraction/18.)))
        hole = [vertex(p) for p in origin[:2]+UNIT*OPENING]
        for j in range(SIDES):
            top = [hole[j-1],outer[j-1],outer[j],hole[j]]
            faces.extend((top,[v+1 for v in top[::-1]]))
            for a,b in ((outer[j-1],outer[j]),(hole[j],hole[j-1])):
                if (b,a) in boundary:
                    del boundary[b,a]
                else:
                    boundary[a,b] = True
    faces.extend([a,a+1,b+1,b] for a,b in boundary)
    shape = mesh(stage, wash.AppendChild('Countertop'), points, faces)
    shape.GetPrim().CreateAttribute('cleaning:apertureRadii', Sdf.ValueTypeNames.Double2).Set(Gf.Vec2d(*OPENING))


def bowl(stage, path, z):
    # Outer to inner profile. Row 9 is the mouth. Keep 72 vertices per
    # row for the spray sampler and the operator's surface picker.
    profile = [(24,24,-137),(60,82,-133),(90,127,-118),(108,159,-100),
               (121,179,-80),(130,191,-54),(134,198,-44),(135,199,-16),
               (135,199,-3),(136,200,0),(133,197,-1),(130,194,-5),
               (128,192,-14),(123,185,-36),(112,168,-65),(97,144,-89),
               (75,111,-109),(48,67,-120),(23,23,-124)]
    # Widen both skins together, preserving the drain flange and wall thickness.
    delta = OPENING - .001*np.array(profile[9][:2])
    points = []
    for a,b,h in profile:
        radii = .001*np.array([a,b]) + delta*np.clip((a-24)/84., 0., 1.)
        points.extend((x,y,h*.001+TOP-z) for x,y in UNIT*radii)
    faces = []
    for i in range(len(profile)-1):
        for j in range(SIDES):
            a, b = i*SIDES+j, i*SIDES+(j+1)%SIDES
            faces.append([a,b,b+SIDES,a+SIDES])
    faces.extend([[j+18*SIDES,(j+1)%SIDES+18*SIDES,(j+1)%SIDES,j] for j in range(SIDES)])
    mesh(stage, path.AppendPath('Porcelain/Vessel'), points, faces, smooth=True)
    waste = UsdGeom.Xform.Define(stage, path.AppendChild('Waste')).GetPrim()
    UsdGeom.XformCommonAPI(waste).SetTranslate(Gf.Vec3d(0,0,TOP-z-.150))
    UsdPhysics.CollisionAPI.Apply(waste.GetChild('Trim'))
    UsdPhysics.CollisionAPI.Apply(waste.GetChild('Strainer'))


def build():
    stage = Usd.Stage.Open(str(HERE/'restroom.usda'))
    output = HERE/'assets/restroom_inset_vanities.usdc'
    if output.exists():
        stage.MuteLayer(str(output))
    layer = Sdf.Layer.CreateAnonymous()
    stage.GetSessionLayer().subLayerPaths = [layer.identifier]
    stage.SetEditTarget(layer)
    def block(path, center, size, material):
        cube = UsdGeom.Cube.Define(stage, path)
        cube.CreateSizeAttr(1.)
        xf = UsdGeom.XformCommonAPI(cube)
        xf.SetTranslate(Gf.Vec3d(*center))
        xf.SetScale(Gf.Vec3f(*size))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(UsdShade.Material.Get(stage,material))

    for wing, sign in (('Men',1),('Women',-1)):
        wash = Sdf.Path('/World/Interior/'+wing+'/Wash')
        def prim(name):
            return stage.GetPrimAtPath(wash.AppendChild(name))
        def resize(name, z, height=None):
            obj = prim(name)
            value = obj.GetAttribute('xformOp:translate')
            value.Set(Gf.Vec3d(*value.Get()[:2], z))
            if height is not None:
                scale = obj.GetAttribute('xformOp:scale')
                scale.Set(Gf.Vec3f(*scale.Get()[:2],height))
        # Retain the wood fascia but hollow out the top for the ceramic and drains.
        cabinet = prim('SuspendedBase')
        front, back = 1.24 - OPENING[0] - .015, 1.585
        cabinet.GetAttribute('xformOp:translate').Set(Gf.Vec3d((front+back)/2,sign*2.04,.498))
        cabinet.GetAttribute('xformOp:scale').Set(Gf.Vec3f(back-front,3.048,.264))
        wood = '/World/Interior/Finishes/Oak'
        block(wash.AppendChild('CabinetFront'), (front+.005, sign*2.04,.686), (.010,3.048,.112),wood)
        for k in (-1,1):
            block(wash.AppendChild('EndPanel'+str(k+1)), ((front+.010+back)/2,sign*2.04+k*1.517,.686),
                  (back-front-.010,.014,.112),wood)
        # The spouts emerge below the mirror. Both mirrors and the light bar
        # keep their original top edge and horizontal alignment.
        resize('MirrorFrame',1.570,.970)
        resize('MirrorGlass',1.570,.944)
        for k in (0,1):
            resize('MirrorJoint'+str(k),1.570,.944)
        resize('MirrorLightHousing0',1.070)
        resize('MirrorLight0',1.070)
        block(wash.AppendChild('Splashback'), (1.559,sign*2.04,.923),(.034,3.06,.266),
              '/World/Interior/Finishes/Stone')
        origins = []
        for k in range(1,4):
            fixture = prim('Basin%02d'%k)
            origin = np.array(fixture.GetAttribute('xformOp:translate').Get())
            origins.append(origin)
            base = fixture.GetPath()
            bowl(stage,base,origin[2])
            stage.OverridePrim(base.AppendChild('Mixer')).SetActive(False)
            metal = '/World/Interior/Finishes/Champagne'
            dark = base.AppendPath('Looks/DrainDark')
            tap = base.AppendChild('WallMixer')
            UsdGeom.Xform.Define(stage,tap)
            block(tap.AppendChild('Plate'),(.297,0,.217),(.012,.085,.084),metal)
            block(tap.AppendChild('Spout'),(.206,0,.220),(.170,.042,.025),metal)
            block(tap.AppendChild('Outlet'),(.135,0,.202),(.028,.038,.011),metal)
            block(tap.AppendChild('Aerator'),(.135,0,.1955),(.020,.030,.002),dark)
            block(tap.AppendChild('Sensor'),(.290,0,.192),(.002,.024,.009),dark)
        # Leave room for a full pass between each opening and the soap.
        for k,(left,right) in enumerate(zip(origins,origins[1:])):
            mid = (left[1]+right[1])/2
            for name in ('Soap','SoapPump','PumpLever'):
                obj = prim(name+str(k))
                position = obj.GetAttribute('xformOp:translate')
                x, _, z = position.Get()
                position.Set(Gf.Vec3d(x, mid, z-.010))
            prim('Soap'+str(k)).GetAttribute('xformOp:scale').Set(Gf.Vec3f(.068,.060,.160))
        countertop(stage,wash,origins)
    assert layer.Export(str(output))
    print(output)


if __name__ == '__main__':
    build()
