"""Fit signed normal displacement at local adaptive resolution and bake in UV space."""

from pathlib import Path
import sys
import json
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import cg
from scipy.ndimage import distance_transform_edt
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from operators.surface_edit.surface_frequency import split_residual
from operators.surface_edit.quality import inspect_surface
from operators.surface_edit.relief import estimate_relief
from operators.portrait_run.surface_pass import sample_views


def integrate(p, f, field):
    # Solve edge slopes in mm from normal disagreement, and use depth only
    # for the spatial band between the large-scale fit and pore shading.
    a, b, c = p[f].transpose(1, 0, 2)
    n = np.zeros_like(p)
    fn = np.cross(b - a, c - a)
    for idx in f.T:
        np.add.at(n, idx, fn)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    ref = field.normal
    dot = np.sum(ref * n, axis=1)
    w = np.clip(field.weight, 0, 1) * np.clip((abs(dot) - 0.48) / 0.32, 0, 1)
    x, y, z = p.T
    w *= (
        np.clip((y + 87) / 20, 0, 1)
        * np.clip((78 - y) / 20, 0, 1)
        * np.clip((z + 12) / 32, 0, 1)
    )
    if np.count_nonzero(w) < 80:
        raise ValueError("Too little joint surface evidence")
    ref = ref * np.sign(dot[:, None])
    edges = np.unique(
        np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0
    )
    i, j = edges.T
    B = sp.csr_matrix(
        (np.tile([-1.0, 1.0], len(i)), (np.arange(len(i)).repeat(2), edges.ravel())),
        shape=(len(i), len(p)),
    )
    tangent = p[j] - p[i]
    slope = -np.sum(tangent * (ref[i] + ref[j]) * 0.5, axis=1)
    length = np.linalg.norm(tangent, axis=1)
    gain = np.sqrt(w[i] * w[j]) / np.maximum(length, 0.65)
    data = np.c_[field.offset * w, w, np.zeros(len(w))]

    def smooth(scale):
        band = split_residual(p, f, data, scale=scale, rtol=1.0e-4)["coarse"]
        return band[:, 0] / np.maximum(band[:, 1], 0.1)

    target = np.clip(smooth(1.05) - smooth(5.2), -0.65, 0.65)
    reg = 0.18 / np.maximum(length, 0.65)
    A = B.T @ sp.diags(gain + reg) @ B + sp.diags(0.09 + 0.22 * (1 - w))
    rhs = B.T @ (gain * np.clip(slope, -0.4, 0.4)) + 0.13 * w * target
    dx, status = cg(A.tocsr(), rhs, rtol=1e-6, maxiter=400)
    if status != 0:
        raise ValueError("Normal integration failed")
    dx = 0.52 * np.tanh(dx / 0.52)
    dx *= np.clip((z + 12) / 28, 0, 1)
    longest = np.maximum.reduce(
        [((u - v) ** 2).sum(axis=1) for u, v in ((a, b), (b, c), (c, a))]
    )
    sliver = np.linalg.norm(fn, axis=1) < 0.012 * longest
    dx[np.unique(f[sliver])] = 0
    for _ in range(10):
        report = inspect_surface(
            p, p + n * dx[:, None], f, strict=False, min_normal_dot=0.53
        )
        if report["within_bounds"]:
            break
        bad = np.unique(
            np.r_[
                np.asarray(report["bad_triangles"], int).ravel(),
                np.asarray(report["bad_edges"], int).ravel(),
            ]
        )
        dx[bad] = 0
    inspect_surface(p, p + n * dx[:, None], f, min_normal_dot=0.53)
    return dx


def main(d):
    cfg = json.loads((d / "input.json").read_text(encoding="utf8"))
    lab = Path(cfg["lab"])
    sys.path[:0] = [str(lab), str(lab.parent / ".freeform-deps")]
    import atlas

    z = np.load(d / "domain.npz")
    v = np.load(d / "views.npz")
    p, f, uv = z["p"], z["f"], z["uv"]
    a, b, c = p[f].transpose(1, 0, 2)
    good = np.linalg.norm(np.cross(a - b, c - b), axis=1) > 1e-6
    f = f[good]
    labels = []

    def read_views(name):
        if name in v:
            return v[name]
        return [v[f"{name}_{i}"] for i in range(len(v["cams"]))]

    for mask in read_views("skin"):
        q = np.zeros((*mask.shape, 13), "f")
        q[:, :, 1] = mask
        labels.append(q)
    views, _, counts = sample_views(p, f, v["cams"], read_views("rgb"), parsed=labels)
    evidence = estimate_relief(
        p, f, views, tolerance=4.5, max_offset=3.4, normal_angle=30, soft_offset=True
    )
    dx = integrate(p, f, evidence)
    size = 2048
    owner, bc = atlas.raster(uv[good] * [size, -size] + [-0.5, size - 0.5], size, size)
    valid = owner >= 0
    height = np.zeros((size, size), "f")
    height[valid] = (dx[f[owner[valid]]] * bc[valid]).sum(1)
    # Extend across the texel footprint at seams, never flood unused atlas space.
    distance, near = distance_transform_edt(~valid, return_indices=True)
    height = np.where(distance < 4, height[tuple(near)], 0)
    Image.fromarray(
        np.rint(32768 + height * 50000).clip(0, 65535).astype("uint16")
    ).save(d / "Relief.png")
    stats = dict(
        initial=int(z["initial"]),
        split_edges=z["splits"].tolist(),
        samples=len(p),
        removed_degenerates=int((~good).sum()),
        supported=int(evidence.report["supported"]),
        views=counts,
        moved=int((abs(dx) > 0.01).sum()),
        offset_mm_p50_p95_max=np.percentile(
            abs(dx[evidence.weight > 0]), [50, 95, 100]
        ).tolist(),
    )
    (d / "relief.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
    print(stats, flush=True)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        main(Path(arg))
