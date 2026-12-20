"""Draw the exact inferred wrist frame and associate masks with the sorting table."""
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .masks import decode_mask

ALIASES = {
    "bottle": "bottle", "plastic bottle": "bottle", "water bottle": "bottle",
    "milk carton": "carton of milk", "carton of milk": "carton of milk",
    "cardboard box": "cardboard shipping box", "shipping box": "cardboard shipping box",
    "cardboard shipping box": "cardboard shipping box",
    "bag of chips": "potato chip bag", "chip bag": "potato chip bag", "potato chip bag": "potato chip bag",
    "tissue": "crumpled tissue paper", "paper ball": "crumpled tissue paper",
    "crumpled tissue": "crumpled tissue paper", "crumpled tissue paper": "crumpled tissue paper",
}
PALETTE = [(69, 211, 163), (74, 177, 246), (240, 167, 83), (244, 112, 113), (190, 145, 244)]


def category(name):
    return ALIASES.get(" ".join(name.lower().replace("_", " ").replace("-", " ").split()))


@lru_cache(maxsize=1)
def font():
    return ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 13, index=2)


def overlay(rgb, detections):
    canvas = np.array(rgb, dtype=np.uint8, copy=True)
    h, w = canvas.shape[:2]
    labels = []
    for obj in detections:
        color = PALETTE[int(obj["class_id"]) % len(PALETTE)]
        seg = obj.get("segmentation", {})
        if "data" in seg:
            mask, (x, y) = decode_mask(seg, (w, h), surface=True)
            tile = canvas[y:y + mask.shape[0], x:x + mask.shape[1]]
            selected = mask.astype(bool)
            tile[selected] = .55 * tile[selected] + .45 * np.asarray(color)
        labels.append((obj, color))
    image = Image.fromarray(canvas)
    draw = ImageDraw.Draw(image)
    for obj, color in labels:
        x, y, r, b = obj["box"]
        draw.rectangle((x, y, r, b), outline=color, width=2)
        label = f"{obj['name']} {obj['confidence']:.0%}"
        tx = max(0, min(x, w - int(draw.textlength(label, font=font())) - 4))
        ty = max(0, y - 17)
        draw.rectangle((tx, ty, tx + draw.textlength(label, font=font()) + 4, ty + 17), fill=color)
        draw.text((tx + 2, ty), label, font=font(), fill=(20, 25, 28))
        seg = obj.get("segmentation", {})
        if seg.get("valid"):
            cx, cy = seg["centroid_px"]
            dx, dy = np.asarray(seg["minor_axis_px"]) * 10
            draw.line((cx - dx, cy - dy, cx + dx, cy + dy), fill=(16, 16, 16), width=4)
            draw.line((cx - dx, cy - dy, cx + dx, cy + dy), fill=(255, 255, 255), width=2)
            draw.ellipse((cx - 2, cy - 2, cx + 2, cy + 2), fill=color)
    return np.asarray(image)


def sorting_centers(detections, depth_shape, samples, world_from_station, model_sizes):
    """Localize only supported instances with valid masks and matching tabletop depth."""
    ys, xs, xyz, inside, top = samples
    h, w = depth_shape
    measured = {}
    ambiguous = set()
    for obj in detections:
        label = category(obj["name"])
        seg = obj.get("segmentation", {})
        if not label or label in ambiguous or not seg.get("valid"):
            continue
        mask, (x, y) = decode_mask(seg, (w, h))
        mh, mw = mask.shape
        if min(x, y) < 2 or x + mw >= w - 1 or y + mh >= h - 1:
            continue
        subset = np.flatnonzero(inside & (xs >= x) & (xs < x + mw) & (ys >= y) & (ys < y + mh))
        pts = xyz[subset[mask[ys[subset]-y, xs[subset]-x].astype(bool)], :3]
        # Reject distant/background masks and masks spanning several workpieces.
        if len(pts) < max(50, .60 * seg["area_px"]):
            continue
        lo, hi = np.quantile(pts[:, :2], [.02, .98], axis=0)
        if min(hi - lo) < .018 or max(hi - lo) > .105:
            continue
        height = np.quantile(pts[:, 2], .96) - top
        # A model can call a paper ball a bottle. Size gates only reject unsafe
        # picks; predictions in the live overlay always retain their original label.
        dims = np.r_[np.sort(hi - lo), height]
        expected = model_sizes[label]
        if np.any(dims < expected * (.72, .75, .84)) or np.any(dims > expected * 1.17):
            continue
        if label in measured:
            ambiguous.add(label)
            del measured[label]
            continue
        center = np.r_[(lo + hi) / 2, top + height / 2, 1.]
        measured[label] = (center @ world_from_station)[:3]
    return measured
