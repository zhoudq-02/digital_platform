"""Simulator version of the NOVA5 workbench's XInput front view.

The controller artwork follows robotic_arm/utils/gamepad_view.py. Keep it
local so the simulator can launch without the workstation or its robot SDK.
"""
from functools import lru_cache
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FIELD = '#0b1724'
MUTED = '#94a9bc'
LIGHT = '#e2ebf3'
MINT = '#64efce'
BLUE = '#79baff'
SIZE = (376, 252)
RESAMPLE = getattr(Image, "Resampling", Image)
FONT = "DejaVuSans-Bold.ttf"
METRIC = "DejaVuSansMono-Bold.ttf"
FACE = {'y': (295, 66, '#ffd268'), 'b': (325, 96, '#ff808e'),
        'a': (295, 126, '#74eda0'), 'x': (265, 96, '#74b7ff')}
DIRECTIONS = {'up': (0, -1, '↑'), 'down': (0, 1, '↓'),
              'left': (-1, 0, '←'), 'right': (1, 0, '→')}
ORDER = ('lt','lb','rt','rb','back','guide','start','l3','r3',*DIRECTIONS,'a','b','x','y')


def _points(values):
    return tuple(round(2 * x) for x in values)


def _circle(d, x, y, radius, fill, edge=None, width=1):
    d.ellipse(_points((x-radius, y-radius, x+radius, y+radius)),
              fill=fill, outline=edge, width=round(2*width))


def _pill(d, x, y, w, h, fill, edge=None):
    d.rounded_rectangle(_points((x-w/2, y-h/2, x+w/2, y+h/2)), radius=h,
                        fill=fill, outline=edge, width=2)


@lru_cache(maxsize=12)
def _font(path, size):
    return ImageFont.truetype(path, size * 2)


def _label(d, x, y, text, path, size, color):
    font = _font(path, size)
    x0, y0, x1, y1 = font.getbbox(text)
    d.text((round(x*2-(x0+x1)/2), round(y*2-(y0+y1)/2)), text, font=font, fill=color)


def _outline():
    # Cubic curves along the left grip, mirrored about the centre button.
    half = [(188, 50)]
    for a,b,c in [((140,50),(106,40),(76,45)), ((44,49),(30,76),(21,111)),
                  ((11,148),(0,212),(17,233)), ((34,253),(59,236),(77,214)),
                  ((99,187),(100,180),(132,184)), ((154,187),(173,188),(188,188))]:
        p = half[-1]
        for i in range(1, 21):
            t = i / 20
            u = 1 - t
            half.append(tuple(u**3*v + 3*u*u*t*w + 3*u*t*t*z + t**3*q
                              for v,w,z,q in zip(p,a,b,c)))
    return half + [(376-x,y) for x,y in reversed(half)]


@lru_cache(maxsize=1)
def _shell():
    image = Image.new('RGB', _points(SIZE), FIELD)
    d = ImageDraw.Draw(image)
    outline = _outline()
    for dy, color in ((6,'#040c15'), (3,'#192836'), (0,'#7890a9')):
        d.polygon([_points((x,y+dy)) for x,y in outline], fill=color)
    mask = Image.new('L', image.size)
    ImageDraw.Draw(mask).polygon([_points((188+(x-188)*.986, 140+(y-140)*.975))
                                for x,y in outline], fill=255)
    shading = Image.new('RGB', (1,4))
    shading.putdata([(92,115,138),(53,73,94),(41,57,75),(22,34,50)])
    image.paste(shading.resize(image.size, RESAMPLE.BILINEAR), mask=mask)
    for x,y,r in ((81,96,38),(235,153,35),(141,153,34),(295,96,44)):
        _circle(d,x,y+1,r,'#1b2a39','#62798e')
        _circle(d,x,y,r-2,'#0a1420','#192b3c',2)
        _circle(d,x,y,r-6,'#192b3d')
    # Understated moulding lines following the curves of the handles.
    for x in (47,329):
        for i in range(6):
            sign = 1 if x < 188 else -1
            d.line([_points((x-20*sign,157+9*i)), _points((x+(16-3*i)*sign,172+9*i))],
                   fill='#35495b', width=3)
    return image


def _switches(d, keys, font):
    for side, x in (('l',83), ('r',293)):
        for suffix,y,w in (('t',16,58), ('b',39,88)):
            key = side + suffix
            active = key in keys
            _pill(d,x,y,w,20,MINT if active else '#24394e','#ecfffa' if active else '#60809b')
            _label(d,x,y,key.upper(),font,13,FIELD if active else LIGHT)
    for key,(x,y,color) in FACE.items():
        active = key in keys
        _circle(d,x,y+1,15,'#050e19')
        _circle(d,x,y,13,color if active else '#172432','#ffffff' if active else color,2 if active else 1)
        _label(d,x,y,key.upper(),font,16,FIELD if active else color)
    for key,(dx,dy,_) in DIRECTIONS.items():
        # Separate segments allow diagonal presses to light both arms.
        def point(r, offset):
            return _points((141+dx*r-dy*offset,153+dy*r+dx*offset))
        d.polygon([point(r,s) for r,s in ((2,0),(10,-9),(26,-9),(26,9),(10,9))],
                  fill=MINT if key in keys else '#42596f')
        d.polygon([point(22,0),point(15,-5),point(15,5)],fill=FIELD if key in keys else '#c3d6e5')
    for key,x,sign in (('back',148,-1),('start',228,1)):
        _label(d,x,68,key.upper(),font,9,'#c3d6e5')
        _pill(d,x,86,28,18,MINT if key in keys else '#132233','#91a6b8')
        d.polygon([_points((x+5*sign,86)),_points((x-3*sign,81)),_points((x-3*sign,91))],
                  fill=FIELD if key in keys else LIGHT)
    active = 'guide' in keys
    _circle(d,188,86,18,'#0a1420','#647e96')
    _circle(d,188,86,14,MINT if active else '#334c60','#dfeffa' if active else '#8299ac')
    ink = FIELD if active else '#c5d9e8'
    d.arc(_points((181,79,195,93)), -55,235,fill=ink,width=4)
    d.line([_points((188,77)),_points((188,85))],fill=ink,width=4)


@lru_cache(maxsize=6)
def _body(keys):
    image = _shell().copy()
    _switches(ImageDraw.Draw(image), keys, FONT)
    return image.resize(SIZE, RESAMPLE.LANCZOS)


@lru_cache(maxsize=12)
def _cap(key, pressed, color):
    image = Image.new('RGBA',(88,88))
    d = ImageDraw.Draw(image)
    _circle(d,22,24,20,'#07101b')
    _circle(d,22,22,19,'#263b50',color if pressed else '#8da8ba',2)
    _circle(d,22,22,15,color if pressed else '#111f2f','#486075')
    _label(d,22,22,key,FONT,12,FIELD if pressed else LIGHT)
    return image.resize((44,44),RESAMPLE.LANCZOS)


def key_names(keys):
    return " + ".join(DIRECTIONS[key][2] if key in DIRECTIONS else key.upper()
                      for key in ORDER if key in keys)


def _stick(frame, draw, center, axes, name, pressed, color):
    x, y = center
    dx, dy = axes
    magnitude = math.hypot(dx, dy)
    travel = 14 / max(1., magnitude)
    if magnitude > .04:
        angle = math.degrees(math.atan2(dy, dx))
        draw.arc((x-32, y-32, x+32, y+32), angle-32, angle+32, fill=color, width=3)
    cap = _cap(name, pressed, color)
    frame.paste(cap, (round(x + dx*travel)-22, round(y + dy*travel)-22), cap)


def render(axes=None, keys=frozenset(), triggers=(0., 0.)):
    """Return an RGBA frame. Show raw SDL deflection, even inside the dead zone."""
    connected = axes is not None
    if not connected:
        axes, keys, triggers = (0.,)*4, frozenset(), (0., 0.)
    frame = Image.new("RGB", (376, 308), FIELD)
    frame.paste(_body(keys - {"l3", "r3"}))
    draw = ImageDraw.Draw(frame)
    number = _font(METRIC, 7)
    for i, (center, key, color) in enumerate((((81, 96), "l3", MINT), ((235, 153), "r3", BLUE))):
        stick = axes[2*i:2*i+2]
        _stick(frame, draw, center, stick, key.upper(), key in keys, color)
        ink = color if connected else MUTED
        # Stick vector and unfiltered X/Y. Positive SDL Y points down.
        x, y = 34 + 188*i, 279
        draw.ellipse((x-22, y-22, x+22, y+22), fill="#132537", outline="#48627a")
        draw.line((x-19, y, x+19, y), fill="#38516a")
        draw.line((x, y-19, x, y+19), fill="#38516a")
        scale = 18 / max(1., math.hypot(*stick))
        u, v = x + round(stick[0]*scale), y + round(stick[1]*scale)
        draw.line((x, y, u, v), fill=ink, width=2)
        draw.ellipse((u-3,v-3,u+3,v+3), fill=ink)
        for j, value in enumerate(stick):
            text = f"{value:+.2f}" if connected else "  —"
            draw.text((x+33, y-11+22*j), "LR"[i]+"XY"[j]+"  "+text, font=number,
                      anchor="lm", fill=ink)
        # Show partial travel independently of the digital trigger threshold.
        x, y = 110, 203+25*i
        label = ("lt", "rt")[i]
        level = triggers[i]
        tint = MINT if label in keys else BLUE
        draw.text((x, y), label.upper(), font=number, anchor="lm", fill=LIGHT)
        draw.rounded_rectangle((x+27, y-4, x+109, y+4), 4, fill="#263f55")
        if level > 0:
            draw.rounded_rectangle((x+27, y-4, x+27+max(1, round(82*level)), y+4), 4, fill=tint)
        draw.text((x+156, y), f"{level:.0%}" if connected else "—", font=number,
                  anchor="rm", fill=LIGHT if connected else MUTED)
    return np.asarray(frame.convert("RGBA"))
