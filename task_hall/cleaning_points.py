"""Editable coverage samples and the corresponding portions of a cleaning path (metres)."""
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def arc_length(stroke):
    return np.r_[0., np.cumsum(np.linalg.norm(np.diff(stroke[:, :3], axis=0), axis=1))]


def at(stroke, arc, distances):
    rows = np.column_stack([np.interp(distances, arc, col) for col in stroke.T])
    rows[:, 3:] /= np.linalg.norm(rows[:, 3:], axis=1)[:, None]
    return rows


def sample(stroke, spacing, *, preserve=False):
    stroke = stroke[np.r_[True, np.diff(arc_length(stroke)) > .0001]]
    arc = arc_length(stroke)
    if arc[-1] < .003:
        raise RuntimeError("清洁轨迹缺少有效行程")
    distances = np.linspace(0., arc[-1], int(np.ceil(arc[-1] / spacing)) + 1)
    if preserve:
        distances = np.union1d(distances, arc)
    return at(stroke, arc, distances)


class PointRoute:
    """Each default mark owns the interval halfway to each neighbour on its own stroke."""
    def __init__(self, action, saved=None, surface=None):
        self.action = action
        self.arcs = [arc_length(s) for s in action.strokes]
        spacing = getattr(action, "mark_spacing", .042)
        self.defaults = [sample(s, spacing) for s in action.strokes]
        self.distances = [np.linspace(0., a[-1], len(m)) for a, m in zip(self.arcs, self.defaults)]
        key = hashlib.sha256()
        for s in action.strokes:
            key.update(len(s).to_bytes(4, 'little'))
            key.update(np.rint(s * 10000).astype('<i4').tobytes())
        self.signature = key.hexdigest()
        self.removed = set()
        self.added = []
        self.surface = surface
        self.manual = []
        self.only = bool(saved and saved.get('only', False))
        if saved:
            if saved['geometry'] != self.signature:
                raise ValueError("洁具路线已改变，请恢复默认后重新编辑")
            for xyz in saved['added']:
                self.insert(xyz)
            for xyz in saved.get('manual', []):
                self.add(xyz)
            for i, j in saved['removed']:
                if not (0 <= i < len(self.defaults) and 0 <= j < len(self.defaults[i])):
                    raise ValueError("清扫点编号无效")
                self.removed.add((i, j))

    @property
    def changed(self):
        return bool(self.only or self.manual or self.added or self.removed)

    def record(self):
        return dict(geometry=self.signature, removed=sorted(self.removed), only=self.only,
                    manual=[row[:3].tolist() for row in self.manual],
                    added=[row[:3].tolist() for _, _, row in self.added])

    def items(self):
        # (stroke, distance, row, default index or negative custom index)
        result = [(i, d, m, j) for i, marks in enumerate(self.defaults)
                  for j, (d, m) in enumerate(zip(self.distances[i], marks)) if (i, j) not in self.removed]
        result.extend((i, d, row, -1-k) for k, (i, d, row) in enumerate(self.added))
        ordered = [] if self.only else sorted(result, key=lambda x: x[:2])
        ordered.extend((-1, k, row, -k-1) for k, row in enumerate(self.manual))
        return ordered

    def delete(self, index):
        items = self.items()
        i, _, _, j = items[index]
        if i == -1:
            if self.only and len(self.manual) == 1:
                raise ValueError("仅自定义点至少保留一点。可先添加新点或恢复默认。")
            self.manual.pop(-j-1)
        elif j < 0:
            self.added.pop(-1-j)
        else:
            if sum(map(len, self.defaults)) - len(self.removed) <= 1:
                raise ValueError("每种工具至少保留一个原始清扫点")
            self.removed.add((i, j))

    def project(self, xyz):
        xyz = np.asarray(xyz, dtype=float)
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            raise ValueError("清扫点坐标无效")
        best = None
        for i, (stroke, arc) in enumerate(zip(self.action.strokes, self.arcs)):
            p = stroke[:, :3]
            v = np.diff(p, axis=0)
            t = np.clip(np.sum((xyz-p[:-1])*v, axis=1) / np.maximum(np.diff(arc)**2, 1e-15), 0., 1.)
            errors = np.linalg.norm(p[:-1] + v*t[:, None] - xyz, axis=1)
            j = int(np.argmin(errors))
            if best is None or errors[j] < best[0]:
                best = errors[j], i, arc[j] + t[j]*(arc[j+1]-arc[j])
        error, i, d = best
        row = at(self.action.strokes[i], self.arcs[i], [d])[0]
        if abs((xyz-row[:3]) @ row[3:]) > .006:
            raise ValueError("请点击当前清扫面")
        row[:3] = xyz
        return i, d, row

    def add(self, xyz, index=None):
        """New clicks follow the picked surface, independent of automatic strokes."""
        if self.surface is None:
            return self.insert(xyz)
        row = self.surface.point(xyz)
        if any(np.linalg.norm(r[:3]-row[:3]) < .003 for r in self.manual):
            raise ValueError("此处已有自定义点")
        self.manual.insert(len(self.manual) if index is None else index, row)
        return row

    def insert(self, xyz):
        i, d, row = self.project(xyz)
        j = int(np.argmin(abs(self.distances[i]-d)))
        restore = (i, j) in self.removed
        if np.linalg.norm(row[:3] - self.defaults[i][j, :3]) < .006:
            if not restore:
                raise ValueError("这里已有清扫点")
            self.removed.remove((i, j))
            return self.defaults[i][j]
        if any(k == i and abs(s-d) < .006 for k, s, _ in self.added):
            raise ValueError("这里已有补充点")
        self.added.append((i, d, row))
        return row

    def compile(self):
        if not self.manual and not self.only:
            return self.automatic()
        if self.only and not self.manual:
            raise ValueError("仅自定义模式下请先添加清扫点")
        strokes = [] if self.only else list(self.automatic()[0])
        run = []
        for row in self.manual:
            link = self.surface.connect(run[-1], row) if run else None
            if link is None:
                if run:
                    strokes.append(np.asarray(run))
                run = [row]
            else:
                run.extend(link)
        if run:
            strokes.append(np.asarray(run))
        return tuple(strokes), np.array([row for _, _, row, _ in self.items()])

    def automatic(self):
        """Split at skipped cells. Do not interpolate across an excluded gap."""
        if not self.changed:
            return self.action.strokes, np.concatenate(self.defaults)
        strokes = []
        for i, (stroke, arc, marks) in enumerate(zip(self.action.strokes, self.arcs, self.distances)):
            # Extra points own their own interval. Removing a neighbour must
            # never discard an independently added point.
            cells = {d: (i, j) not in self.removed for j, d in enumerate(marks)}
            for k, d, _ in self.added:
                if k == i:
                    cells[d] = True
            sites = np.array(sorted(cells))
            keep = [cells[d] for d in sites]
            bounds = np.r_[0., .5*(sites[:-1] + sites[1:]), arc[-1]]
            edges = np.flatnonzero(np.diff(np.r_[False, keep, False]))
            for left, right in zip(edges[::2], edges[1::2]):
                a, b = bounds[left], bounds[right]
                distances = np.r_[a, arc[(arc > a) & (arc < b)], b]
                part = at(stroke, arc, distances)
                for k, d, row in self.added:
                    if k == i and a <= d <= b:
                        # Insert the actual picked position between its two neighbours.
                        j = int(np.searchsorted(distances, d))
                        distances = np.insert(distances, j, d)
                        part = np.insert(part, j, row, axis=0)
                sample(part, .012)  # reject unusable fragments before moving
                strokes.append(part)
        if not strokes:
            raise ValueError("没有可执行的清扫点")
        return tuple(strokes), np.array([row for i, _, row, _ in self.items() if i >= 0])


class PointSettings:
    def __init__(self, path=None):
        root = Path(os.environ.get('XDG_CONFIG_HOME') or Path.home()/'.config')
        self.path = path or root/'digital_platform'/'cleaning_points.json'
        self.data = dict(visible=True, routes={})
        if self.path.exists():
            doc = json.loads(self.path.read_text(encoding='utf-8'))
            if not isinstance(doc, dict) or not isinstance(doc.get('routes'), dict):
                raise ValueError("清扫点文件格式有误")
            self.data.update(doc)

    def save(self, *, visible=None, key=None, route=None):
        data = dict(visible=self.data['visible'] if visible is None else visible, routes=self.data['routes'].copy())
        if key:
            if route and route.changed:
                data['routes'][key] = route.record()
            else:
                data['routes'].pop(key, None)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile('w', dir=self.path.parent, delete=False, encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        Path(f.name).replace(self.path)
        self.data = data
