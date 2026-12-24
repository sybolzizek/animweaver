"""Recover the fabric frequency band lost in denoising from a registered mesh.

Use the garment as the last mesh(es) in fiber_gate.record, in the same order
as capture(). Coordinates are metric and move with the cloth. No screen noise.
"""

from functools import lru_cache
import numpy as np


def capture(objects, path):
    """Save the bind chart, triangle order and material assignments once."""
    import bpy
    from .dressed_detail import array

    graph = bpy.context.evaluated_depsgraph_get()
    parts = []
    names = []
    triangles = []
    start = 0
    for obj in objects:
        ev = obj.evaluated_get(graph)
        me = ev.data
        xyz = array(me.vertices, "co")
        me.calc_loop_triangles()
        tri = array(me.loop_triangles, "vertices", 3, "i")
        slot = array(me.loop_triangles, "material_index", 1, "i").ravel()
        labels = np.array([m.name for m in me.materials])
        names.append(labels[slot])
        parts.append(xyz * abs(ev.matrix_world.to_3x3().determinant()) ** (1.0 / 3.0))
        triangles.append(tri + start)
        start += len(xyz)
    materials, slots = np.unique(np.concatenate(names), return_inverse=True)
    np.savez(
        path,
        p=np.vstack(parts).astype("f"),
        tri=np.vstack(triangles),
        materials=materials,
        slot=slots.astype("i"),
    )


@lru_cache(maxsize=4)
def _grain(seed):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(512, 512)).astype("f")


def _fabric(p, footprint, rib):
    import cv2 as cv

    x, y, z = (1000 * p).T
    x, z = x + 0.21 * y, z - 0.36 * y

    def noise(pitch, seed):
        def gather(a):
            return np.pad((a / pitch).astype("f"), (0, (-len(a)) % 512)).reshape(
                -1, 512
            )

        return cv.remap(
            _grain(seed),
            gather(x),
            gather(z),
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_WRAP,
        ).ravel()[: len(x)]

    # A twill and a narrower cross grain. Attenuate frequencies below the
    # current pixel footprint, including fast changes of camera distance.
    a = 2 * np.pi * (x + 0.18 * z) / 3.14
    b = 2 * np.pi * (z - 0.12 * x) / 2.36
    weave = np.cos(a) * (0.72 + rib * 0.82) + np.cos(b) * 0.53 + 0.54 * np.sin(a + b)
    return (
        0.079 * weave * np.exp(-0.88 * footprint**2)
        + 0.122 * noise(1.14, 4) * np.exp(-0.49 * footprint**2)
        + 0.061 * noise(4.76, 74)
        + 0.039 * noise(10.53, 114)
    )


class SurfaceResponse:
    """Callable for signals(hit=...). The chart must match the depth topology."""

    def __init__(self, chart, faces, *, cloth, webbing):
        self.p, self.f = chart["p"], chart["tri"]
        self.start = len(faces) - len(self.f)
        if self.start < 0 or not len(self.f):
            raise ValueError("Cloth surface order differs from the depth buffer")
        live = faces[self.start :] - faces[self.start :].min() + self.f.min()
        changed = np.flatnonzero(np.any(live != self.f, axis=1))
        # Blender may choose the opposite diagonal after deforming a quad.
        # Permit only a diagonal exchange on the exact same material and rim.
        slot = chart["slot"]
        if len(changed) % 2:
            raise ValueError("Unpaired tessellation change")

        def border(pair):
            edges = np.sort(
                np.vstack([pair[:, [0, 1]], pair[:, [1, 2]], pair[:, [2, 0]]]), axis=1
            )
            key, count = np.unique(edges, axis=0, return_counts=True)
            return key[count == 1]

        for a, b in changed.reshape(-1, 2):
            rim = border(self.f[a : b + 1])
            if (
                b != a + 1
                or slot[a] != slot[b]
                or len(rim) != 4
                or not np.array_equal(rim, border(live[a : b + 1]))
            ):
                raise ValueError("Cloth surface order differs from the depth buffer")
        self.f = live
        materials = chart["materials"]
        self.cloth = np.isin(materials, cloth)[chart["slot"]]
        self.rib = np.isin(materials, webbing)[chart["slot"]]
        self.change = None

    def __call__(self, uv, index, weight, depth, camera):
        self.change = np.zeros(depth.shape, "f")
        i = np.flatnonzero(index >= self.start)
        i = i[self.cloth[index[i] - self.start]]
        if not len(i):
            return
        x, y = uv[i].T
        k = index[i] - self.start
        v = (self.p[self.f[k]] * weight[i, :, None]).sum(1).astype("f")
        dist = depth[y, x] * 1000.0 / abs(camera[0])
        self.change[y, x] = np.clip(_fabric(v, dist, self.rib[k]), -0.34, 0.38)

    def apply(self, image, signal, gain=1.0):
        if self.change is None:
            raise ValueError("Resolve a projected gate first")
        x = np.asarray(image, "f")
        light = np.clip(x.mean(2), 0, 82)
        response = (
            gain
            * self.change
            * np.exp(-signal[:, :, 0] * 19.0)
            * (light + 0.34 * np.sqrt(light))
        )
        return x + response[:, :, None]
