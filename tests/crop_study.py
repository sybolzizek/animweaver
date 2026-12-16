"""One-shot study. Run from reference-materials with portrait-kit Python."""

from pathlib import Path
import sys
import numpy as np

base = Path(__file__).resolve().parents[1]
lab = base.parents[1] / "experiments/flame-lab"
sys.path[:0] = [str(base), str(lab)]
from operators.distribution import scatter, branch, directions, trace
from operators.freeform import unit
from groom import Scalp

a = np.load(lab / "atlas-B/mesh.npz")
v, f = a["neutral"], a["faces"]
sc = Scalp(v)
x, y, z = v[f].mean(1).T
low = np.interp(
    abs(np.arctan2(x, z + 53)),
    [0, 0.65, 1.0, 1.24, 1.5, 1.83, 2.3, 3.15],
    [81, 75, 58, 18, 32, 24, -16, -42],
)
mask = (
    (f.max(1) < 3931) & (y > low) & ~((abs(x) > 68) & (y < 35) & (z > -82) & (z < -18))
)
roots, ids, bary = scatter(v, f, 1250, mask, 42)
x, y, z = roots.T
rng = np.random.default_rng(61)
s = lambda a: np.clip(a, 0, 1)
front = s((z + 85) / 32) * s((y - 62) / 31) * s((77 - abs(x)) / 23)
side = np.tanh((x - 13) / 6)
phase = rng.uniform(0, 6.28, len(x))
arc = directions(
    np.array([[0], [0.17], [0.38], [0.65], [1]]),
    [[0, 1, 0.38], [0, 0.57, 1], [0, -0.18, 1], [0, -1, 0.27], [0, -1, -0.39]],
    0.108,
)
length = (1 - front) * (22 + s((y - 18) / 103) * 65) + front * (110 - 0.79 * z)
length *= rng.uniform(0.91, 1.14, len(x))


def field(p, t):
    normal = unit((p - sc.center) / sc.scale**2)
    goal = np.stack(
        [
            -0.003 * x + 0.13 * np.sin(phase),
            -np.ones_like(x),
            -0.72 + 0.22 * np.cos(phase),
        ],
        1,
    )
    down = (
        unit(goal - normal * (goal * normal).sum(1, keepdims=True))
        + 0.53 * np.cos(np.pi * t) * normal
    )
    curl = arc((t * (1 + 0.003 * z) + 0.035 * np.sin(phase))[:, None])
    curl[:, 0] += (
        0.34 * side * np.cos(3.7 * t) + 0.17 * side + 0.21 * np.sin(phase + t * 6)
    )
    curl[:, 2] += 0.12 * np.sin(phase + 8 * t)
    return down * (1 - front[:, None]) + curl * front[:, None]


def clear(p, t):
    r = unit((p - sc.center) / sc.scale)
    floor = sc.place(r, np.full(len(r), min(t * 25, 3)))
    return p + r * np.maximum(0, ((floor - p) * r).sum(1, keepdims=True))


g = trace(roots, field, length, 32, clear)
t = np.linspace(0, 1, 33)
sub, parent = branch(g, 4, 4.3, 21, 0.1, 0.47, 0.56, 1 - 0.62 * t)
p, idx = branch(sub, 22, 1.9, 3, 0.12, 0.42, 0.37, 1 - 0.64 * t)
out = lab.parent / "freeform-03"
out.mkdir()
np.savez(
    out / "groom.npz",
    Crop=p,
    CropGuides=g,
    CropRadii=np.broadcast_to(0.052 * (1 - 0.96 * t**4), p.shape[:2]).astype("f"),
    sub=sub,
    parent=parent,
    idx=idx,
    ids=ids,
    bary=bary,
)
