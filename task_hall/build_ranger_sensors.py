"""Build the fixed-base sensor layer and the cleaning vehicle's sealed upper deck.

Run with Isaac's USD Python. Dimensions in this builder are millimetres.
"""
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
from build_ranger_bay import BASE, CAB, geometry, collision

HERE = Path(__file__).resolve().parent
SUITE = BASE + "/Perception"
CAP = BASE + "/UpperCover"
SKIRT = "/World/Robot/RestroomArmRiser/Skirt"
SILVER, DARK, SEAL = "SatinSilver", "DeckGraphite", "Gasket"


def finish(prim, material, physical=False):
    if isinstance(material, str):
        mat = UsdShade.Material.Get(prim.GetStage(), CAB + "/Materials/" + material)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)
    else:
        UsdGeom.Gprim(prim).CreateDisplayColorAttr([Gf.Vec3f(*material)])
    if physical:
        collision(prim)


def frame(stage, path, xyz):
    obj = UsdGeom.Xform.Define(stage, path)
    obj.AddTranslateOp().Set(Gf.Vec3d(*xyz) * .001)
    return obj


def box(stage, path, xyz, size, mat, physical=False):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1)
    cube.AddTranslateOp().Set(Gf.Vec3d(*xyz) * .001)
    cube.AddScaleOp().Set(Gf.Vec3f(*size) * .001)
    finish(cube.GetPrim(), mat, physical)


def sensors(stage, cleaner):
    frame(stage, SUITE, (0, 0, -20.5))
    black, rim, lens = (.024, .033, .042), (.03, .66, .65), (.012, .047, .064)
    grey = (.34, .38, .42)
    front = (250, 0, 380)
    rear = (-334, 120, 330) if cleaner else (-263, 120, 293)
    for name, xyz, angle in [('Front', front, 90), ('Rear', rear, -90)]:
        path = SUITE + "/" + name
        node = frame(stage, path, xyz)
        node.AddRotateYOp().Set(angle)
        node.GetPrim().CreateAttribute('sensor:model', Sdf.ValueTypeNames.String).Set('Hesai JT128')

        def barrel(part, radius, low, high, mat, solid=False):
            c = UsdGeom.Cylinder.Define(stage, path + "/" + part)
            c.CreateRadiusAttr(radius * .001)
            c.CreateHeightAttr((high - low) * .001)
            c.AddTranslateOp().Set(Gf.Vec3d(0, 0, (high + low) * .0005))
            finish(c.GetPrim(), mat, solid)

        # The forward saddle reaches back to the sloped skin above the RGB camera.
        barrel('Housing', 35, -88 if cleaner and angle > 0 else -49, -6, black, True)
        if cleaner and angle > 0:
            # Taper the pedestal into the curved nose above the front camera.
            profile = [(-85, 47), (-60, 46), (-35, 43), (-19, 38), (-10, 35)]
            theta = np.arange(48)*np.pi/24
            vertices = [(r*np.cos(a), r*np.sin(a), z) for z, r in profile for a in theta]
            faces = []
            for row in range(len(profile)-1):
                for i in range(48):
                    a, b = row*48+i, row*48+(i+1)%48
                    faces.append((a,b,b+48,a+48))
            pedestal = UsdGeom.Mesh.Define(stage, path + '/Fairing').GetPrim()
            geometry(pedestal, np.array(vertices)*.001, faces)
            finish(pedestal, SILVER)
        barrel('Bezel', 36, -9, -3, grey)
        barrel('Seal', 33, -3, 0, black)
        barrel('Trim', 30, -.8, .8, rim)
        dome = UsdGeom.Sphere.Define(stage, path + "/Window")
        dome.CreateRadiusAttr(.0238)
        finish(dome.GetPrim(), lens, True)
    if cleaner:
        for name in ('FrontPost', 'RearPost'):
            stage.OverridePrim(SUITE + '/' + name).SetActive(False)
    else:
        box(stage, SUITE + '/FrontPost', (211, 0, 333), (18, 30, 28), black, True)
        box(stage, SUITE + '/RearPost', (-230, 120, 249), (20, 35, 26), black, True)
    for side, sign in [('Left', 1), ('Right', -1)]:
        for end, x in [('Front', 174), ('Rear', -174)]:
            path = SUITE + "/" + side + end
            node = frame(stage, path, (x, sign * (288.5 if cleaner else 250), 262 if cleaner else 202))
            node.AddRotateXOp().Set(-90 * sign)
            node.GetPrim().CreateAttribute('sensor:model', Sdf.ValueTypeNames.String).Set('ToF')
            box(stage, path + "/Inset", (0, 0, -3), (38, 20, 6), black, True)
            for i in (-1, 1):
                eye = UsdGeom.Cylinder.Define(stage, path + ("/Tx" if i > 0 else "/Rx"))
                eye.CreateRadiusAttr(.005)
                eye.CreateHeightAttr(.0002)
                eye.AddTranslateOp().Set(Gf.Vec3d(.008 * i, 0, 0))
                finish(eye.GetPrim(), rim if i > 0 else grey)
    frame(stage, SUITE + '/IMU', (0, 0, 115))
    # Lumped payload estimates, relative to the bare chassis COM. Keep its
    # principal-axis approximation and add the parallel-axis contributions.
    loads = [(.265, front), (.265, rear), (.08, (0, 0, 240))]
    if cleaner:
        loads.append((.65, (32, 0, 495)))
    masses = np.array([43.] + [m for m, _ in loads])
    xyz = np.array([(0, 0, 115)] + [p for _, p in loads]) * .001
    com = np.average(xyz, axis=0, weights=masses)
    delta = (xyz - com)**2
    inertia = [.98, 1.24, 1.90] + masses @ (delta.sum(axis=1, keepdims=True) - delta)
    body = stage.GetPrimAtPath(BASE)
    body.GetAttribute("physics:mass").Set(float(masses.sum()))
    body.GetAttribute("physics:centerOfMass").Set(Gf.Vec3f(*(com - [0, 0, .0205])))
    body.GetAttribute("physics:diagonalInertia").Set(Gf.Vec3f(*inertia))


def cover(stage):
    frame(stage, CAP, (0, 0, -20.5))
    frame(stage, SKIRT, (0, 0, 0))
    # Open-bottom telescoping skirt. The 156 mm flange clears the 164 mm
    # well, with a second recessed lip behind the 2 mm running gap.
    for i, (x, y) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1))):
        for path, center, half, z, thick, height, mat in [
            (SKIRT + '/Slide', 0, 76, -101, 4, 178, DARK),
            (CAP + '/Lip', 50, 81, 425, 4, 16, SEAL),
            (CAP + '/Trim', 50, 85, 432, 4, 3, SILVER),
        ]:
            span = 2 * half + (thick if x else -thick)
            size = (thick, span, height) if x else (span, thick, height)
            box(stage, path + str(i), (center + x*half, y*half, z), size, mat)

    def plate(name, verts, faces, mat, solid=True):
        mesh = UsdGeom.Mesh.Define(stage, CAP + "/" + name)
        vertices = np.array(verts)
        geometry(mesh.GetPrim(), vertices * .001, faces)
        mesh.CreateDoubleSidedAttr(True)
        if solid:
            # Average the adjacent panel normals along the curved well.
            normals = np.zeros_like(vertices, dtype=float)
            for face in faces:
                poly = vertices[list(face)]
                normal = np.cross(poly, np.roll(poly, -1, axis=0)).sum(axis=0)
                normals[list(face)] += normal
            normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-10)
            mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.astype(np.float32)))
            mesh.SetNormalsInterpolation("vertex")
        finish(mesh.GetPrim(), mat)
        # Separate thin convex panels. A single convex hull would close the lift opening.
        if solid:
            for i, face in enumerate(faces):
                top = vertices[list(face)]
                if len(np.unique(top, axis=0)) < 3:
                    continue
                hull = UsdGeom.Mesh.Define(stage, CAP + "/Physics/" + name + str(i))
                n = len(face)
                sides = [(j, (j+1)%n, (j+1)%n+n, j+n) for j in range(n)]
                geometry(hull.GetPrim(), np.vstack((top, top - [0, 0, 5])) * .001,
                         [range(n), range(2*n-1, n-1, -1), *sides])
                hull.CreatePurposeAttr('guide')
                collision(hull.GetPrim())

    # Trace the actual curved rear cutout then close the two forward cheeks
    # down to the original 430.5 mm nose. Split at each square corner.
    deck = stage.GetPrimAtPath(CAB + '/LiftWellDeck')
    robot = stage.GetPrimAtPath('/World/Robot')
    t = np.asarray(UsdGeom.XformCache().ComputeRelativeTransform(deck, robot)[0])
    v = 1000 * (np.asarray(deck.GetAttribute('points').Get()) @ t[:3, :3] + t[3, :3])
    arc = v[(v[:, 2] > 565) & (abs(v[:, 1]) < 154) & (v[:, 0] > -100)]
    arc = sorted(arc, key=lambda p: -p[1])
    outline = np.array([(155, 0, 430.5), (155, 189.42, 430.5), (159, 198.44, 430.5),
                        (126, 161.54, 569.5), *arc, (126, -161.54, 569.5),
                        (159, -198.44, 430.5), (155, -189.42, 430.5)])
    ring = []
    for a, b in zip(outline, np.roll(outline, -1, axis=0)):
        ring.append(a)
        for k in (-1, 1):
            u, w = a[0]-50-k*a[1], b[0]-50-k*b[1]
            if u*w < 0:
                ring.append(a + (b-a)*u/(u-w))
    rays = np.array(ring)[:, :2] - [50, 0]
    inner = rays * (82 / abs(rays).max(axis=1, keepdims=True)) + [50, 0]
    count = len(ring)
    panels = [(i, (i+1)%count, (i+1)%count+count, i+count) for i in range(count)]
    plate("Cowl", np.vstack((ring, np.c_[inner, np.full(count, 430.5)])), panels, DARK)
    for side, sign in [('Left', 1), ('Right', -1)]:
        edges = [(159, 198.44, 430.5), (205, 211.56, 449.12), (249, 223.86, 488.22),
                 (268, 233, 537), (272, 233, 569.5), (126, 157, 569.5), (126, 162, 569.5)]
        plate(side + 'Sweep', np.array(edges) * [1, sign, 1],
              [(0, 1, 6), (1, 2, 6), (2, 3, 6), (3, 4, 5), (3, 5, 6)], SILVER)

    # Overlap the tray from below along the rear radius and the two sides.
    # Leave both hose ports in the forward return unobstructed.
    x, y = np.cos(np.linspace(0, np.pi/2, 14)), np.sin(np.linspace(0, np.pi/2, 14))
    for side, sign in [('Left', 1), ('Right', -1)]:
        band = [(-348, 0), *zip(-277-71*x, 210+70*y), (-91, 280), (-91, 255),
                *zip(-277-48*x[::-1], 210+45*y[::-1]), (-325, 0)]
        faces = [(i, i+1, len(band)-2-i, len(band)-1-i) for i in range(len(band)//2-1)]
        plate(side + 'TraySeal', [(a, sign*b, 559) for a, b in band], faces, SEAL, False)


def build():
    for cleaner, path, name in [(False, HERE.parent / "mobile_manipulator/inspection.usda", "ranger_sensors"),
                                (True, HERE / "restroom.usda", "ranger_cover")]:
        stage = Usd.Stage.Open(str(path))
        # Both stages inherit the fixed rig through ranger_robot.usda.
        for asset in [HERE.parent / "mobile_manipulator/assets/ranger_sensors.usdc",
                      HERE / "assets/ranger_cover.usdc"]:
            stage.MuteLayer(str(asset))
        stage.SetEditTarget(stage.GetSessionLayer())
        sensors(stage, cleaner)
        if cleaner:
            cover(stage)
        layer = stage.GetSessionLayer()
        if not cleaner:
            base = Sdf.Layer.CreateAnonymous()
            Sdf.CopySpec(layer, '/World/Robot', base, '/MobileManipulator')
            layer = base
        layer.Export(str(path.parent / "assets" / (name + ".usdc")))


if __name__ == '__main__':
    build()
