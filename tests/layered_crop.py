"""One-shot study. Run from reference-materials with portrait-kit Python."""

from pathlib import Path
import sys
import numpy as np

base = Path(__file__).resolve().parents[1]
lab = base.parents[1] / "experiments/flame-lab"
sys.path[:0] = [str(base), str(lab)]
from operators.distribution import multiscale, branch, constrain, interact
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
rng = np.random.default_rng(414)
t = np.linspace(0, 1, 33)


def sat(x):
    return np.clip(x, 0, 1)


def shell(p):
    r = unit((p - sc.center) / sc.scale)
    n = unit(r / sc.scale)
    return ((p - sc.place(r, np.zeros(len(p)))) * n).sum(1), n


layers = [
    (2350, mask * (1 + 1.4 * (abs(x) > 48))),
    (1000, mask),
    (280, mask * (y > 70)),
]
data = {}
for level, (roots, ids, bary) in enumerate(multiscale(v, f, layers, 43)):
    name = ["Under", "Body", "Veil"][level]
    n = len(roots)
    x, y, z = roots.T[:, :, None]
    r = unit((roots - sc.center) / sc.scale)[:, None, :]
    phase = rng.uniform(0, 6.28, (n, 1))
    sep = np.tanh((x - 12 + 4 * np.sin(z * 0.056)) / 8)
    front = sat((z + 94) / 52) * sat((y - 60) / 39) * sat((76 - abs(x)) / 25)
    if level == 0:
        front *= 0.28
    travel = (0.25 + 0.66 * sat((y - 20) / 106)) * rng.uniform(0.8, 1.16, (n, 1))
    goal = np.stack(
        [
            0.35 * np.sign(x) + 0.16 * np.sin(phase),
            -np.ones_like(x),
            -0.59 + 0.12 * np.sin(phase),
        ],
        2,
    )
    tangent = unit(goal - r * (goal * r).sum(2, keepdims=True))
    angle = (travel * t)[..., None]
    down = np.cos(angle) * r + np.sin(angle) * tangent
    u = t**1.15
    sweep = (
        0.28 * sep * np.sin(np.pi * t)
        + 0.19 * sep * t
        + 0.11 * np.sin(phase + 4 * t) * t
    )
    endx = np.clip(x / 84 + sweep, -0.93, 0.93)
    endy = (
        0.035
        + 0.12 * np.sin(0.135 * x)
        + rng.uniform(-0.13, 0.16, (n, 1))
        + 0.13 * (1 - abs(sep))
        + 0.16 * (abs(x) / 75) ** 2
    )
    target = np.stack([endx, endy + 0 * t, np.sqrt(1 - endx**2)], 2)
    fringe = unit(r * (1 - u[:, None]) + target * u[:, None])
    flow = unit(down * (1 - front[..., None]) + fringe * front[..., None])
    lift = (
        [5, 18, 23][level]
        * rng.uniform(0.72, 1.19, (n, 1))
        * (0.45 + 0.55 * sat(y / 100))
    )
    h = lift * (np.sin(np.pi * t) ** 0.85 + 0.28 * t) + front * level * 4 * t
    g = sc.place(flow, h)
    g[:, 0] = roots
    g = interact(g, 2.6, 7, cohesion=0.16, iterations=3, mobility=sat(t * 6))
    g = constrain(g, shell, np.minimum(t * 20, 1.6), [7, 25, 32][level])
    sub, parent = branch(
        g,
        [2, 4, 3][level],
        [3.1, 4.6, 3][level],
        21 + level,
        0.12,
        0.36,
        0.62,
        1 - 0.45 * t,
    )
    p, idx = branch(
        sub, [13, 18, 8][level], 1.65, 71 + level, 0.16, 0.36, 0.3, 1 - 0.55 * t
    )
    rad = rng.uniform(0.036, 0.052, (len(p), 1)) * (1 - 0.975 * t**3.3)
    data.update(
        {
            name: p,
            name + "Guides": g,
            name + "Radii": rad.astype("f"),
            name + "Parent": parent,
            name + "Index": idx,
            name + "Faces": ids,
            name + "Weights": bary,
            name + "Sub": sub,
        }
    )
out = lab.parent / "freeform-04"
out.mkdir()
np.savez(out / "groom.npz", **data)
