"""Sample registered triangle surfaces across unrelated mesh topologies, in one frame."""

import numpy as np
from mathutils.bvhtree import BVHTree


class SurfaceSampler:
    """Use a prealignment in the caller's units. No anatomical match is inferred."""

    def __init__(self, vertices, faces):
        self.p = np.asarray(vertices, float)
        self.f = np.asarray(faces)
        if (
            self.p.ndim != 2
            or self.p.shape[1] != 3
            or not np.isfinite(self.p).all()
            or self.f.ndim != 2
            or self.f.shape[1] != 3
            or self.f.dtype.kind not in "iu"
            or not len(self.f)
            or self.f.min() < 0
            or self.f.max() >= len(self.p)
        ):
            raise ValueError("expected indexed triangle surface")
        a, b, c = self.p[self.f].transpose(1, 0, 2)
        normals = np.cross(b - a, c - a)
        if np.any(np.linalg.norm(normals, axis=1) == 0):
            raise ValueError("degenerate faces")
        self.n = np.zeros_like(self.p)
        for ids in self.f.T:
            np.add.at(self.n, ids, normals)
        self.n /= np.maximum(np.linalg.norm(self.n, axis=1, keepdims=True), 1e-15)
        self.tree = BVHTree.FromPolygons(
            self.p.tolist(), self.f.tolist(), all_triangles=True
        )

    def bind(self, anchors, *, max_distance=np.inf):
        q = np.asarray(anchors, float)
        if (
            q.ndim != 2
            or q.shape[1] != 3
            or not len(q)
            or not np.isfinite(q).all()
            or not max_distance > 0
        ):
            raise ValueError("invalid anchors or distance limit")
        hits = [self.tree.find_nearest(v) for v in q.tolist()]
        if any(h[0] is None or h[3] > max_distance for h in hits):
            raise ValueError("anchor outside registration tolerance")
        indices = self.f[[h[2] for h in hits]]
        a, b, c = self.p[indices].transpose(1, 0, 2)
        d = np.array([h[0][:] for h in hits]) - a
        u, v = b - a, c - a
        n = np.cross(u, v)

        def area(x, y):
            return (n * np.cross(x, y)).sum(1) / (n * n).sum(1)

        s, t = area(d, v), area(u, d)
        bary = np.clip(np.c_[1 - s - t, s, t], 0, 1)
        bary /= bary.sum(1, keepdims=True)
        return indices, bary

    def sample(self, binding, values):
        idx, w = binding
        a = np.asarray(values)
        if len(a) != len(self.p):
            raise ValueError("expected one value per source vertex")
        return np.einsum("ij,ij...->i...", w, a[idx])

    def transport(self, target, paths, *, fade=None, max_distance=np.inf):
        """Carry roots with homologous triangles and rotate by the smooth normal change.

        Preserve signed root offsets. With fade=None each path moves rigidly.
        A positive fade fraction decays the correction to zero along arc length.
        This operation does not solve collisions along the free ends.
        """
        x = np.asarray(paths, float)
        if (
            x.ndim != 3
            or x.shape[1] < 2
            or x.shape[2] != 3
            or not np.isfinite(x).all()
            or (fade is not None and not 0 < fade <= 1)
            or self.p.shape != target.p.shape
            or not np.array_equal(self.f, target.f)
        ):
            raise ValueError("expected valid paths and corresponding surfaces")
        binding = self.bind(x[:, 0], max_distance=max_distance)

        def axis(normals):
            n = self.sample(binding, normals)
            size = np.linalg.norm(n, axis=1, keepdims=True)
            if (size < 1e-8).any():
                raise ValueError("undefined root normal")
            return n / size

        a, b = axis(self.n), axis(target.n)
        cross = np.cross(a, b)[:, None, :]
        denom = 1 + (a * b).sum(1)
        if (denom < 1e-7).any():
            raise ValueError("antiparallel root normals")
        rel = x - self.sample(binding, self.p)[:, None, :]
        first = np.cross(cross, rel)
        delta = self.sample(binding, target.p - self.p)[:, None, :]
        move = delta + first + np.cross(cross, first) / denom[:, None, None]
        if fade is not None:
            arc = np.cumsum(np.linalg.norm(np.diff(x, axis=1), axis=2), axis=1)
            t = np.clip(arc / np.maximum(arc[:, -1:] * fade, 1e-15), 0, 1)
            move[:, 1:] *= (1 - t * t * (3 - 2 * t))[:, :, None]
        return x + move

    def rebind(self, paths, *, fade=1.0, clearance=0.0, max_distance=np.inf):
        """Attach full paths or fade the correction to zero over a root fraction."""
        x = np.asarray(paths, float)
        if (
            x.ndim != 3
            or x.shape[1] < 2
            or x.shape[2] != 3
            or not np.isfinite(x).all()
            or not 0 < fade <= 1
            or not np.isfinite(clearance)
        ):
            raise ValueError("invalid path or fade")
        binding = self.bind(x[:, 0], max_distance=max_distance)
        normal = self.sample(binding, self.n)
        norm = np.linalg.norm(normal, axis=1, keepdims=True)
        if np.any(norm < 1e-8):
            raise ValueError("undefined surface normal")
        normal /= norm
        root = self.sample(binding, self.p) + clearance * normal
        delta = root - x[:, 0]
        w = np.ones(x.shape[1])
        if fade < 1.0:
            t = np.minimum(1, np.linspace(0, 1, x.shape[1]) / fade)
            w = 1 - t * t * (3 - 2 * t)
        return x + delta[:, None, :] * w[None, :, None], normal

    def project_guides(self, pixels, camera, lift=0.0, *, distance=1.0):
        """Lift screen-space strand paths onto the first visible triangle.

        camera is an orthographic 3x4 matrix with a unit homogeneous row.
        Rays follow cross(image-right, image-down) toward the subject. Lift is
        measured along interpolated surface normals in mesh units.
        """
        xy = np.asarray(pixels, float)
        M = np.asarray(camera, float)
        if (
            xy.ndim != 3
            or xy.shape[2] != 2
            or not xy.size
            or M.shape != (3, 4)
            or not np.isfinite(xy).all()
            or not np.isfinite(M).all()
            or not np.array_equal(M[2], [0.0, 0.0, 0.0, 1.0])
            or not np.isfinite(distance)
            or distance <= 0
        ):
            raise ValueError("expected finite guide paths and an orthographic camera")
        offset = np.broadcast_to(np.asarray(lift, float), xy.shape[:2])
        if not np.isfinite(offset).all():
            raise ValueError("invalid guide lift")
        B = M[:2, :3]
        ray = np.cross(*B)
        if np.linalg.norm(ray) < 1e-12:
            raise ValueError("degenerate camera")
        ray /= np.linalg.norm(ray)
        plane = (xy.reshape(-1, 2) - M[:2, 3]) @ np.linalg.pinv(B).T
        origins = plane + ray * (np.min(self.p @ ray) - distance)
        hits = [self.tree.ray_cast(o, ray.tolist())[0] for o in origins.tolist()]
        if any(h is None for h in hits):
            raise ValueError("guide outside visible surface")
        points = np.array([h[:] for h in hits])
        normals = self.sample(self.bind(points), self.n)
        normals /= np.maximum(1e-14, np.linalg.norm(normals, axis=1, keepdims=True))
        return (points + offset.reshape(-1, 1) * normals).reshape((*xy.shape[:2], 3))
