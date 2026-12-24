"""Visible bind-space attributes on an existing lens-calibrated render plate.

Use a streaming z-buffer rather than retaining a candidate array for every
overlapping triangle in a film-size image. Numba is optional at import time.
"""

from functools import lru_cache
from pathlib import Path
from json import loads
import math
import numpy as np


def _write(zbuf, image, tag, pos, tri, signals, id_):
    h, w = zbuf.shape
    for j in range(len(tri)):
        a, b, c = tri[j]
        ax, ay, az = pos[a]
        bx, by, bz = pos[b]
        cx, cy, cz = pos[c]
        if min(az, bz, cz) <= 0:
            continue
        x0 = max(0, math.ceil(min(ax, bx, cx)))
        x1 = min(w - 1, math.floor(max(ax, bx, cx)))
        y0 = max(0, math.ceil(min(ay, by, cy)))
        y1 = min(h - 1, math.floor(max(ay, by, cy)))
        if x0 > x1 or y0 > y1:
            continue
        dx, dy = bx - ax, by - ay
        ex, ey = cx - ax, cy - ay
        det = dx * ey - dy * ex
        if abs(det) < 1.0e-9:
            continue
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                u = ((x - ax) * ey - (y - ay) * ex) / det
                v = ((y - ay) * dx - (x - ax) * dy) / det
                if min(u, v, 1.0 - u - v) < -1.0e-6:
                    continue
                ka, kb, kc = (1.0 - u - v) / az, u / bz, v / cz
                z = 1.0 / (ka + kb + kc)
                if z >= zbuf[y, x]:
                    continue
                zbuf[y, x] = z
                tag[y, x] = id_
                for k in range(image.shape[2]):
                    image[y, x, k] = z * (
                        ka * signals[a, k] + kb * signals[b, k] + kc * signals[c, k]
                    )


@lru_cache(1)
def _raster(fast):
    if fast:
        try:
            from numba import njit
        except ImportError:
            pass
        else:
            return njit(_write)
    return _write


def project(points, clip, shape, crop=None):
    """Convert homogeneous clip to integer sample centers and positive depth."""
    h, w = shape
    mat = np.asarray(clip)[[0, 1, 3]]
    intrinsic = np.array(
        [[w / 2, 0, (w - 1) / 2], [0, -h / 2, (h - 1) / 2], [0, 0, 1.0]]
    )
    if crop is not None:
        intrinsic = np.linalg.solve(np.vstack([crop, [0.0, 0.0, 1.0]]), intrinsic)
    cam = np.float32(intrinsic @ mat)
    out = points @ cam[:, :3].T + cam[:, 3]
    out[:, :2] /= np.maximum(out[:, 2:3], 1.0e-8)
    return out


class Exposure:
    """Bind-space information from surface_negatives.record at one exposure."""

    def __init__(self, directory, roles, attributes, *, fast=True):
        self.folder = Path(directory)
        self.shots = loads((self.folder / "camera.json").read_text(encoding="utf8"))
        self.roles = roles
        self.prepare = attributes
        self.buffer = {}
        self.write = _raster(fast)

    def source(self, index, rec):
        if index not in self.buffer:
            with np.load(self.folder / (index + ".npz")) as data:
                rest = data["rest"]
                tris = data["triangles"]
                signals = self.prepare(rec, rest, data["normal"], tris)
            if signals.shape[0] != rest.shape[0] or signals.ndim != 2:
                raise ValueError("Attribute array must have one row per vertex")
            self.buffer[index] = rest, tris, np.ascontiguousarray(signals, np.float32)
        return self.buffer[index]

    def render(self, time, crop=None):
        row = self.shots[str(time)]
        shape = tuple(row["shape"])
        depth = np.full(shape, np.inf, "f")
        tag = np.zeros(shape, np.int32)
        active = None
        for index, rec in row["items"].items():
            rest, tris, fields = self.source(index, rec)
            if active is None:
                active = np.zeros((*shape, fields.shape[1]), "f")
            elif active.shape[2] != fields.shape[1]:
                raise ValueError("Channel mismatch")
            pose = np.load(self.folder / rec["motion"]) if rec["motion"] else rest
            if pose.shape != rest.shape:
                raise ValueError("Topology mismatch")
            if not np.all(np.isfinite(pose)):
                raise ValueError("Non-finite mesh")
            pos = project(pose, rec["clip"], shape, crop)
            self.write(depth, active, tag, pos, tris, fields, self.roles[rec["role"]])
        return tag, active, depth
