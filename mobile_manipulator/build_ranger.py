"""Build the compact 4WS engineering model in metres using OpenUSD (no Kit required).

The mounting datum and +X forward convention are shared with the task hall.
Only wheelbase, track, overall envelope, mass and speed are catalogue values.
"""

from pathlib import Path
from math import cos, sin, pi, degrees
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

HERE = Path(__file__).resolve().parent
Z = 0.0205
R = 0.078
METAL = (0.46, 0.53, 0.56)
SILVER = (0.68, 0.73, 0.76)
BLACK = (0.022, 0.028, 0.034)
GRAPHITE = (0.060, 0.075, 0.086)
TREAD = (0.034, 0.042, 0.049)
TEAL = (0.022, 0.52, 0.52)
stage = Usd.Stage.CreateInMemory()
UsdGeom.SetStageMetersPerUnit(stage, 1)
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdPhysics.SetStageKilogramsPerUnit(stage, 1)
base = UsdGeom.Xform.Define(stage, "/Base").GetPrim()
stage.SetDefaultPrim(base)
base.SetDisplayName("RANGER AIR · 4WS engineering model")


def attr(p, name, value, kind="Float", custom=False):
    p.CreateAttribute(name, getattr(Sdf.ValueTypeNames, kind), custom=custom).Set(value)


def at(p, pos, rot=None):
    xf = UsdGeom.Xformable(p)
    xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
    if rot is not None:
        xf.AddRotateXYZOp().Set(Gf.Vec3f(*rot))
    return p


def rigid(name, pos, mass, com, inertia):
    p = at(UsdGeom.Xform.Define(stage, "/Base/" + name).GetPrim(), pos)
    UsdPhysics.RigidBodyAPI.Apply(p)
    m = UsdPhysics.MassAPI.Apply(p)
    m.CreateMassAttr(mass)
    m.CreateCenterOfMassAttr(Gf.Vec3f(*com))
    m.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))
    m.CreatePrincipalAxesAttr(Gf.Quatf(1))
    return p


def shape(obj, color, collide=False):
    p = obj.GetPrim()
    if color is None:
        obj.CreateVisibilityAttr("invisible")
    else:
        obj.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    if collide:
        UsdPhysics.CollisionAPI.Apply(p)
    return p


def box(root, name, xyz, size, color, collision=False, rot=None):
    obj = UsdGeom.Cube.Define(stage, root.GetPath().AppendChild(name))
    obj.CreateSizeAttr(1)
    at(shape(obj, color, collision), xyz, rot)
    obj.AddScaleOp().Set(Gf.Vec3f(*size))


def cyl(root, name, xyz, radius, length, color, axis="Z", collision=False):
    obj = UsdGeom.Cylinder.Define(stage, root.GetPath().AppendChild(name))
    obj.CreateAxisAttr(axis)
    obj.CreateHeightAttr(length)
    obj.CreateRadiusAttr(radius)
    at(shape(obj, color, collision), xyz)


def case(root, name, z, length, width, height, corner, color, recessed=False):
    # Radiused, bevelled perimeter with a flat top. The physics proxy is separate.
    obj = UsdGeom.Mesh.Define(stage, root.GetPath().AppendChild(name))
    pts = []
    for dz, cut in [
        (-height / 2, 0.003),
        (-height / 2 + 0.003, 0),
        (height / 2 - 0.003, 0),
        (height / 2, 0.003),
    ]:
        for i, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
            for j in range(9):
                a = (i + j / 8) * pi / 2
                pts.append(
                    (
                        sx * (length / 2 - corner) + (corner - cut) * cos(a),
                        sy * (width / 2 - corner) + (corner - cut) * sin(a),
                        z + dz,
                    )
                )
    n = len(pts) // 4
    faces = []
    if recessed:
        # An annular deck with an actual opening. The internal battery and spine
        # proxies are split in the lift variant, never shared with the fixed deck.
        for dz in (-height / 2, height / 2):
            for i in range(n):
                a = (i + 0.5) * 2 * pi / n
                pts.append((0.05 + 0.084 * cos(a), 0.084 * sin(a), z + dz))
        for i in range(n):
            j = (i + 1) % n
            faces.extend(
                (
                    [j, i, 4 * n + i, 4 * n + j],
                    [3 * n + i, 3 * n + j, 5 * n + j, 5 * n + i],
                    [4 * n + j, 4 * n + i, 5 * n + i, 5 * n + j],
                )
            )
    else:
        faces = [list(reversed(range(n))), list(range(3 * n, 4 * n))]
    for k in range(3):
        for i in range(n):
            u = k * n + i
            v = k * n + (i + 1) % n
            faces.append([u, v, v + n, u + n])
    obj.CreatePointsAttr(pts)
    obj.CreateFaceVertexCountsAttr([len(f) for f in faces])
    obj.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    obj.CreateSubdivisionSchemeAttr("none")
    shape(obj, color)


def joint(name, a, b, pivot, axis):
    j = UsdPhysics.RevoluteJoint.Define(stage, "/Base/joints/" + name + "_joint")
    j.CreateBody0Rel().SetTargets([a.GetPath()])
    j.CreateBody1Rel().SetTargets([b.GetPath()])
    j.CreateAxisAttr(axis)
    j.CreateLocalPos0Attr(Gf.Vec3f(*pivot))
    j.CreateLocalPos1Attr(Gf.Vec3f(0))
    j.CreateLocalRot0Attr(Gf.Quatf(1))
    j.CreateLocalRot1Attr(Gf.Quatf(1))
    turn = axis == "Z"
    if turn:
        j.CreateLowerLimitAttr(-100)
        j.CreateUpperLimitAttr(100)
    d = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular")
    d.CreateTypeAttr("force")
    d.CreateStiffnessAttr(48 if turn else 0)
    d.CreateDampingAttr(1.8 if turn else 6)
    d.CreateMaxForceAttr(20 if turn else 12)
    d.CreateTargetVelocityAttr(0)
    d.CreateTargetPositionAttr(0)
    j.GetPrim().AddAppliedSchema("PhysxJointAPI")
    attr(j.GetPrim(), "physxJoint:maxJointVelocity", 320 if turn else degrees(1.5 / R))


body = rigid("chassis", (0, 0, Z), 43, (0, 0, 0.115 - Z), (0.98, 1.24, 1.90))
for name, v in dict(
    wheelbase=0.388,
    wheelSeparation=0.338,
    wheelRadius=R,
    maxDriveSpeed=1.5,
    ratedPayload=80,
    curbMass=53,
    armOffset=0.05,
).items():
    attr(body, "mobile:" + name, v, "Double", True)
attr(body, "mobile:driveMode", "swerve", "Token", True)
attr(body, "mobile:model", "RANGER AIR / simulated", "String", True)
attr(
    body,
    "mobile:source",
    "https://www.agilex.ai/products/ranger-air-embodied-ai-humanoid-mobile-platform",
    "String",
    True,
)
v = at(UsdGeom.Xform.Define(stage, "/Base/chassis/Platform").GetPrim(), (0, 0, -Z))


def split_plate(tag, x_min, x_max, half_width, z, height, color):
    # Support either side of the 168 mm lift pocket.
    for label, x0, x1, y0, y1 in (
        ("Rear", x_min, -0.034, -half_width, half_width),
        ("Front", 0.134, x_max, -half_width, half_width),
        ("Left", -0.034, 0.134, 0.084, half_width),
        ("Right", -0.034, 0.134, -half_width, -0.084),
    ):
        if x1 > x0 and y1 > y0:
            box(v, tag + label, ((x0 + x1) / 2, (y0 + y1) / 2, z), (x1 - x0, y1 - y0, height), color, True)


mount = base.GetVariantSets().AddVariantSet("mount")
for option in ("fixed", "recessedLift"):
    mount.AddVariant(option)
    mount.SetVariantSelection(option)
    with mount.GetVariantEditContext():
        recessed = option == "recessedLift"
        if recessed:
            split_plate("Deck", -0.271, 0.271, 0.245, 0.202, 0.064, None)
            split_plate("Battery", -0.106, 0.106, 0.215, 0.112, 0.134, GRAPHITE)
            split_plate("Spine", -0.257, 0.257, 0.083, 0.120, 0.096, BLACK)
            split_plate("LiftBridge", -0.062, 0.162, 0.179, 0.2435, 0.013, METAL)
        else:
            case(v, "BatteryTray", 0.112, 0.211, 0.430, 0.134, 0.034, GRAPHITE)
            case(v, "Spine", 0.120, 0.514, 0.166, 0.096, 0.025, BLACK)
            box(v, "DeckCollision", (0, 0, 0.202), (0.542, 0.49, 0.064), None, True)
            box(v, "BatteryCollision", (0, 0, 0.107), (0.206, 0.42, 0.124), None, True)
            box(v, "SpineCollision", (0, 0, 0.12), (0.51, 0.162, 0.098), None, True)
            for side, label in ((1, "Left"), (-1, "Right")):
                box(v, label + "Tie", (0.05, side * 0.12, 0.241), (0.15, 0.12, 0.008), METAL, True)
        case(v, "Bumper", 0.188, 0.552, 0.500, 0.036, 0.056, BLACK, recessed)
        case(v, "Waist", 0.208, 0.542, 0.490, 0.010, 0.052, TEAL, recessed)
        case(v, "UpperShell", 0.221, 0.548, 0.496, 0.023, 0.055, SILVER, recessed)
        case(v, "MountingSurface", 0.233, 0.505, 0.442, 0.008, 0.025, GRAPHITE, recessed)
mount.SetVariantSelection("fixed")
for side in (-1, 1):
    tag = "Left" if side > 0 else "Right"
    box(v, tag + "Rail", (0, side * 0.193, 0.2435), (0.456, 0.029, 0.013), METAL, True)
    box(v, tag + "Slot", (0, side * 0.193, 0.2501), (0.440, 0.007, 0.0006), BLACK)
    for i in range(7):
        box(
            v,
            tag + "Vent" + str(i),
            ((i - 3) * 0.021, side * 0.215, 0.108),
            (0.010, 0.003, 0.055),
            BLACK,
            rot=(0, 22, 0),
        )
    for i in range(5):
        cyl(v, tag + "Bolt" + str(i), ((i - 2) * 0.094, side * 0.232, 0.233), 0.004, 0.002, GRAPHITE)
    box(v, tag + "Light", (0.275, side * 0.145, 0.189), (0.002, 0.072, 0.009), (0.58, 0.93, 1))
    box(v, tag + "Tail", (-0.275, side * 0.145, 0.189), (0.002, 0.066, 0.01), (0.77, 0.035, 0.02))
cyl(v, "ScannerFoot", (0.244, 0, 0.155), 0.025, 0.03, GRAPHITE)
cyl(v, "Scanner", (0.244, 0, 0.12), 0.031, 0.047, BLACK, collision=True)
cyl(v, "ScannerRing", (0.244, 0, 0.129), 0.0315, 0.004, TEAL)
# Separate contact geometry keeps the rolling radius constant through steering.
mat = UsdShade.Material.Define(stage, "/Base/TireRubber")
api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
api.CreateStaticFrictionAttr(0.96)
api.CreateDynamicFrictionAttr(0.86)
api.CreateRestitutionAttr(0)
for front in (True, False):
    for left in (True, False):
        side = 1 if left else -1
        name = ("front_" if front else "rear_") + ("left" if left else "right")
        x = 0.194 if front else -0.194
        y = 0.169 * side
        carrier = rigid("steer_" + name, (x, y, R), 0.6, (0, 0, 0.05), (0.0018, 0.0018, 0.0011))
        wheel = rigid(name, (x, y, R), 1.9, (0, 0, 0), (0.0036, 0.0063, 0.0036))
        joint("steer_" + name, body, carrier, (x, y, R - Z), "Z")
        joint("drive_" + name, carrier, wheel, (0, 0, 0), "Y")
        cyl(carrier, "Turntable", (0, 0, 0.087), 0.043, 0.014, GRAPHITE)
        box(carrier, "Fork", (0, -side * 0.032, 0.041), (0.04, 0.012, 0.094), METAL)
        box(carrier, "Bridge", (0, -side * 0.016, 0.084), (0.041, 0.045, 0.009), METAL)
        cyl(wheel, "Tire", (0, 0, 0), 0.076, 0.046, BLACK, "Y")
        for i in range(32):
            a = i * pi / 16
            box(
                wheel,
                "Tread%02d" % i,
                (0.077 * sin(a), 0, 0.077 * cos(a)),
                (0.010, 0.043, 0.002),
                TREAD,
                rot=(0, degrees(a), 0),
            )
        for sign in (-1, 1):
            suffix = "A" if sign > 0 else "B"
            cyl(wheel, "Rim" + suffix, (0, sign * 0.023, 0), 0.052, 0.003, METAL, "Y")
            cyl(wheel, "Inset" + suffix, (0, sign * 0.025, 0), 0.044, 0.003, GRAPHITE, "Y")
            cyl(wheel, "Cap" + suffix, (0, sign * 0.027, 0), 0.021, 0.003, SILVER, "Y")
        for i in range(6):
            a = i * pi / 3
            cyl(
                wheel,
                "Lug" + str(i),
                (0.032 * sin(a), side * 0.027, 0.032 * cos(a)),
                0.0033,
                0.003,
                METAL,
                "Y",
            )
        tire = UsdGeom.Sphere.Define(stage, wheel.GetPath().AppendChild("contact"))
        tire.CreateRadiusAttr(R)
        p = shape(tire, None, True)
        UsdShade.MaterialBindingAPI.Apply(p).Bind(mat, materialPurpose="physics")
stage.GetRootLayer().Export(str(HERE / "assets/ranger_air.usdc"))
