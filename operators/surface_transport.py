"""Transport scalar amounts on triangle meshes. No Blender dependency."""

import numpy as np


class Surface:
    def __init__(self, points, triangles):
        p = np.asarray(points, float)
        f = np.asarray(triangles)
        if (
            p.ndim != 2
            or p.shape[1] != 3
            or not np.isfinite(p).all()
            or f.ndim != 2
            or f.shape[1] != 3
            or f.dtype.kind not in "iu"
            or not len(f)
            or f.min() < 0
            or f.max() >= len(p)
        ):
            raise ValueError("expected finite points and triangle indices")
        a, b, c = p[f].transpose(1, 0, 2)
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
        self.area = np.bincount(f.ravel(), np.repeat(area / 3, 3), minlength=len(p))
        if np.any(area <= 0) or np.any(self.area <= 0):
            raise ValueError("degenerate or unreferenced geometry")
        edges = np.stack((f, np.roll(f, -1, axis=1)), axis=-1).reshape(-1, 2)
        pairs, idx = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True)
        self.i, self.j = pairs.T
        self.length = np.linalg.norm(p[self.i] - p[self.j], axis=1)
        self.weight = np.bincount(idx.ravel(), np.repeat(area, 3)) / (self.length**2)
        self.points = p.copy()

    def field(self, x, signed=False):
        a = np.broadcast_to(np.asarray(x, float), self.area.shape)
        if not np.isfinite(a).all() or (not signed and (a < 0).any()):
            raise ValueError("invalid scalar field")
        return a

    def diffuse(self, amount, steps, *, permeability=1, rate=0.85):
        """Conservative exchange driven by density difference. Steps depend on mesh resolution."""
        if not 0 <= rate <= 1 or steps < 0:
            raise ValueError("invalid diffusion")
        m = self.field(amount).copy()
        k = self.field(permeability)
        i, j = self.i, self.j
        w = self.weight * np.minimum(k[i], k[j])

        def sums(a, x):
            return np.bincount(a, x, minlength=len(m))

        limit = ((sums(i, w) + sums(j, w)) / self.area).max()
        if not limit:
            return m
        w *= rate / limit
        for _ in range(steps):
            density = m / self.area
            flux = w * (density[i] - density[j])
            m += sums(j, flux) - sums(i, flux)
        return np.maximum(0, m)

    def runoff(
        self,
        amount,
        *,
        height=None,
        gravity=(0, 0, -1),
        retention=1,
        permeability=1,
        power=5,
    ):
        """Single downhill pass. Retention is absorption per world unit. Sinks retain residual separately."""
        h = self.field(
            -self.points @ np.asarray(gravity, float) if height is None else height,
            True,
        )
        if not np.isfinite(power) or power <= 0:
            raise ValueError("invalid slope exponent")
        k = self.field(permeability)
        absorb = self.field(retention)
        m = self.field(amount).copy()
        i, j = self.i, self.j
        up = h[i] > h[j]
        a, b = np.where(up, i, j), np.where(up, j, i)
        slope = (h[a] - h[b]) / self.length
        w = np.minimum(k[a], k[b]) * slope**power
        total = np.bincount(a, w, minlength=len(h))
        ids = np.flatnonzero(w > 0)
        ids = ids[np.argsort(a[ids])]
        offsets = np.r_[0, np.cumsum(np.bincount(a[ids], minlength=len(h)))]
        fraction = w[ids] / total[a[ids]]
        loss = fraction * (-np.expm1(-self.length[ids] * absorb[a[ids]]))
        dest = b[ids]
        passed = fraction - loss
        deposit = np.zeros_like(m)
        for u in np.argsort(h)[::-1]:
            if not m[u] or not total[u]:
                continue
            for e in range(offsets[u], offsets[u + 1]):
                m[dest[e]] += m[u] * passed[e]
                deposit[u] += m[u] * loss[e]
        return dict(throughput=m, deposit=deposit, pooled=np.where(total == 0, m, 0))
