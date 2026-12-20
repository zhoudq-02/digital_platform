"""Rebuild the removable dirt layer with the simulator's USD Python."""
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

from cleaning_points import sample
from cleaning_surface import WorkSurface
from restroom_surfaces import passes_for

HERE = Path(__file__).resolve().parent
LOOKS = {
    # linear color, roughness, opacity multiplier
    'DirtDust01': ((.23, .16, .095), .88, .88),
    'Smudges01': ((.34, .25, .155), .54, .93),
    'LiquidStains02': ((.42, .26, .115), .38, 1.48),
    'WaterDroplets01': ((.48, .64, .70), .09, .82),
}


def material(stage, name):
    color, roughness, scale = LOOKS[name]
    path = '/World/CleaningLooks/' + name
    mat = UsdShade.Material.Define(stage, path)
    types = Sdf.ValueTypeNames

    def shader(child, identifier):
        node = UsdShade.Shader.Define(stage, path+'/'+child)
        node.CreateIdAttr(identifier)
        return node

    reader = shader('UV', 'UsdPrimvarReader_float2')
    reader.CreateInput('varname', types.String).Set('st')
    tex = shader('Mask', 'UsdUVTexture')
    tex.CreateInput('file', types.Asset).Set(Sdf.AssetPath('./cleaning_textures/'+name+'.png'))
    tex.CreateInput('sourceColorSpace', types.Token).Set('raw')
    tex.CreateInput('scale', types.Float4).Set(Gf.Vec4f(scale))
    tex.CreateInput('st', types.Float2).ConnectToSource(reader.CreateOutput('result', types.Float2))
    surf = shader('Surface', 'UsdPreviewSurface')
    surf.CreateInput('diffuseColor', types.Color3f).Set(Gf.Vec3f(*color))
    surf.CreateInput('roughness', types.Float).Set(roughness)
    surf.CreateInput('opacity', types.Float).ConnectToSource(tex.CreateOutput('r', types.Float))
    surf.CreateInput('opacityThreshold', types.Float).Set(.29 if name == 'DirtDust01' else .15)
    mat.CreateSurfaceOutput().ConnectToSource(surf.CreateOutput('surface', types.Token))
    return mat


def patch(stage, path, surface, row, source, inverse, mat, radius, rng):
    center, normal = row[:3], row[3:]
    x = np.eye(3)[np.argmin(abs(normal))]
    x = np.cross(normal, x)
    x /= np.linalg.norm(x)
    axes = np.array([x, np.cross(normal, x)])
    angle = rng.uniform(0., np.pi*2)
    u, v = np.cos(angle), np.sin(angle)
    axes = np.array([[u, v], [-v, u]]) @ axes
    axes[1] *= rng.uniform(.54, .94)
    sides = 16
    theta = np.arange(sides) * (np.pi*2/sides)
    boundary = np.column_stack((np.cos(theta), np.sin(theta))) * rng.uniform(.72, 1., (sides, 1))
    points, indices, uv = [], [], []
    offset = rng.uniform(.35, .65, 2)
    rings = [[0]*sides]
    points.append(normal*.00065)
    uv.append(offset)
    for fraction in (.34, .68, 1.):
        ring = []
        for xy in boundary*fraction:
            p = center + xy @ axes * radius
            try:
                face = surface.point(p)
            except ValueError:
                ring.append(None)
                continue
            if np.linalg.norm(face[:3]-p) > .0035 or face[3:] @ normal < .78:
                ring.append(None)
                continue
            ring.append(len(points))
            points.append(face[:3]-center + face[3:]*.00065)
            uv.append(offset + xy*(.23 if surface.counter else .14))
        prev = rings[-1]
        for j in range(sides):
            for tri in ((prev[j-1], ring[j-1], ring[j]), (prev[j-1], ring[j], prev[j])):
                if None not in tri and len(set(tri)) == 3:
                    indices.extend(tri)
        rings.append(ring)
    if len(indices) < 36:
        return False
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.AddTranslateOp().Set(Gf.Vec3d(*(center @ inverse[:3, :3]+inverse[3, :3])))
    mesh.CreatePointsAttr((np.asarray(points) @ inverse[:3, :3]).astype('f'))
    mesh.CreateFaceVertexCountsAttr([3]*(len(indices)//3))
    mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr('none')
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateVisibilityAttr('inherited')
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray,
                                           'vertex').Set(np.array(uv, dtype='f'))
    mesh.GetPrim().CreateAttribute('cleaning:sourceSurface', Sdf.ValueTypeNames.String).Set(source)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
    return True


def build():
    rng = np.random.default_rng(1247)
    output = HERE/'assets/restroom_surface_dirt.usdc'
    stage = Usd.Stage.Open(str(HERE/'restroom.usda'))
    # Ignore a previous build when regenerating.
    if output.exists():
        stage.MuteLayer(str(output))
    layer = Sdf.Layer.CreateAnonymous()
    stage.GetSessionLayer().subLayerPaths = [layer.identifier]
    stage.SetEditTarget(layer)
    looks = {key: material(stage, key) for key in LOOKS}
    cache = UsdGeom.XformCache()
    count = 0
    for wing in stage.GetPrimAtPath('/World/CleaningTargets').GetChildren():
        for entry in wing.GetChildren():
            target_path, = entry.GetRelationship('cleaning:target').GetTargets()
            target = stage.GetPrimAtPath(target_path)
            if target.GetChild('Soil'):
                stage.OverridePrim(target_path.AppendChild('Soil')).SetActive(False)
            inverse = np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(target)))
            occupied = []
            for action in passes_for(stage, entry, (.2, .023)):
                surface = WorkSurface(stage, entry, action)
                group = target_path.AppendPath('SurfaceDirt/'+action.tool)
                UsdGeom.Xform.Define(stage, group)
                names = {'vacuum': ('DirtDust01', 'Smudges01'), 'brush': ('LiquidStains02', 'Smudges01'),
                         'spray': ('WaterDroplets01', 'LiquidStains02')}[action.tool]
                samples = np.concatenate([sample(stroke, .042) for stroke in action.strokes])
                n = 0
                for mark in rng.permutation(samples):
                    try:
                        row, source = surface.project(mark[:3])
                    except ValueError:
                        continue
                    radius = rng.uniform(.033, .072) if surface.counter else rng.uniform(.012, .029)
                    if any(np.linalg.norm(row[:3]-pos) < radius+r for pos, r in occupied):
                        continue
                    if patch(stage, group.AppendChild('Patch%02d'%n), surface, row, source, inverse,
                             looks[names[n % 2]], radius, rng):
                        occupied.append((row[:3], radius))
                        n += 1
                    if n >= (7 if surface.counter else 4):
                        break
                if not n:
                    raise ValueError(group)
                count += n
    if not layer.Export(str(output)):
        raise IOError(output)
    print(count, 'patches', output)


if __name__ == '__main__':
    build()
