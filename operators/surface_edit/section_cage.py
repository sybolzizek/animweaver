"""Y-up periodic section cages. All coordinates in the caller's local XYZ frame."""

import numpy as np
from scipy.ndimage import map_coordinates
from .joint import solve_joint


class SectionCage:
    def __init__(self, levels, centers, radii):
        y = np.asarray(levels, float)
        r = np.asarray(radii, float)
        if (
            y.ndim != 1
            or len(y) < 3
            or np.any(np.diff(y) <= 0)
            or r.ndim != 2
            or r.shape[0] != len(y)
            or r.shape[1] < 6
            or np.any(r <= 0)
        ):
            raise ValueError("increasing levels and positive ring radii required")
        c = np.broadcast_to(np.asarray(centers, float), (len(y), 2)).copy()
        if not all(np.isfinite(v).all() for v in (y, c, r)):
            raise ValueError("nonfinite cage")
        self.levels = y.copy()
        self.centers = c
        self.shape = r.shape
        h, w = r.shape
        a = 2 * np.pi * np.arange(w) / w
        self.vertices = np.stack(
            [
                c[:, 0, None] + r * np.sin(a),
                np.broadcast_to(y[:, None], r.shape),
                c[:, 1, None] + r * np.cos(a),
            ],
            axis=-1,
        ).reshape(-1, 3)
        i = np.arange((h - 1) * w)
        j = i // w * w + (i + 1) % w
        self.triangles = np.vstack([np.c_[i, j, i + w], np.c_[j, j + w, i + w]])

    @classmethod
    def from_mesh(cls, points, faces, levels, centers, *, count=32):
        """Outermost positive ray hits on exact triangle slices. Supply a segmented star-shaped shell."""
        p = np.asarray(points, float)
        f = np.asarray(faces)
        if (
            p.ndim != 2
            or p.shape[1] != 3
            or f.ndim != 2
            or f.shape[1] != 3
            or f.dtype.kind not in "iu"
            or np.any(f < 0)
            or np.any(f >= len(p))
            or not np.isfinite(p).all()
        ):
            raise ValueError("invalid mesh")
        c = np.broadcast_to(centers, (len(levels), 2))
        y = p[f, 1]
        lo = y.min(1)
        hi = y.max(1)
        radii = []

        def cross(a, b):
            return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

        for h, center in zip(levels, c):
            tri = f[(lo <= h) & (hi > h)]
            if not len(tri):
                raise ValueError("empty slice")
            a = tri.ravel()
            b = np.roll(tri, -1, axis=1).ravel()
            k = (p[a, 1] > h) != (p[b, 1] > h)
            a, b = p[a[k]], p[b[k]]
            t = (h - a[:, 1]) / (b[:, 1] - a[:, 1])
            ends = (a[:, [0, 2]] + t[:, None] * (b - a)[:, [0, 2]] - center).reshape(
                -1, 2, 2
            )
            start = ends[:, 0]
            v = ends[:, 1] - start
            row = []
            for theta in np.arange(count) * 2 * np.pi / count:
                ray = np.array([np.sin(theta), np.cos(theta)])
                den = cross(ray, v)
                with np.errstate(divide="ignore", invalid="ignore"):
                    u = cross(start, ray) / den
                    dist = cross(start, v) / den
                valid = (u >= -1e-8) & (u <= 1 + 1e-8) & (dist > 0) & np.isfinite(dist)
                if not valid.any():
                    raise ValueError("open section or center outside shell")
                row.append(dist[valid].max())
            radii.append(row)
        return cls(levels, c, radii)

    def solve(self, **kwargs):
        return solve_joint(self.vertices, self.triangles, **kwargs)

    def transfer(self, points, positions, *, mask=None):
        """Interpolate XYZ displacement periodically, keeping high-resolution rest detail."""
        p = np.asarray(points, float)
        q = np.asarray(positions, float)
        if (
            p.ndim != 2
            or p.shape[1] != 3
            or q.shape != self.vertices.shape
            or not np.isfinite(p).all()
            or not np.isfinite(q).all()
        ):
            raise ValueError("invalid positions")
        m = np.ones(len(p)) if mask is None else np.asarray(mask, float)
        if (
            m.shape != (len(p),)
            or not np.isfinite(m).all()
            or np.any((m < 0) | (m > 1))
        ):
            raise ValueError("invalid mask")
        h, w = self.shape
        i = np.interp(p[:, 1], self.levels, np.arange(h))
        x, z = [np.interp(p[:, 1], self.levels, v) for v in self.centers.T]
        j = np.arctan2(p[:, 0] - x, p[:, 2] - z) * w / (2 * np.pi) % w
        delta = (q - self.vertices).reshape(h, w, 3)
        values = []
        for field in delta.transpose(2, 0, 1):
            padded = np.pad(field, ((0, 0), (w, w)), mode="wrap")
            values.append(map_coordinates(padded, [i, j + w], order=3, mode="mirror"))
        return p + m[:, None] * np.column_stack(values)
