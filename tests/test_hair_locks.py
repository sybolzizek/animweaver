"""Regression checks for guide-centred lock bundles (pure NumPy)."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from operators.hair_locks import lock_bundle, lock_width, resample_guide


def arc(paths):
    return np.linalg.norm(np.diff(paths, axis=1), axis=2).sum(1)


def expect_error(fn):
    try:
        fn()
    except (ValueError, TypeError):
        return
    raise AssertionError("expected an error")


# ---- resample_guide ------------------------------------------------------
g = np.array([[0.0, 0.0, 1.0], [0.2, 0.05, 0.7], [0.25, 0.1, 0.2], [0.0, 0.0, -0.4]])
r = resample_guide(g, 40)
assert r.shape == (40, 3) and np.isfinite(r).all()
assert np.allclose(r[0], g[0]) and np.allclose(r[-1], g[-1])
seg = np.linalg.norm(np.diff(r, axis=0), axis=1)
assert seg.max() - seg.min() < 1e-4, seg
expect_error(lambda: resample_guide(g, 1))
expect_error(lambda: resample_guide(g[:1], 10))
expect_error(lambda: resample_guide(np.zeros((4, 2)), 10))
expect_error(lambda: resample_guide(np.zeros((4, 3)), 10))  # all points coincide

# ---- lock_width ----------------------------------------------------------
w = lock_width(33, 0.04)
assert w.shape == (33,)
assert abs(w[0] - 0.04 * 0.72) < 1e-9
assert abs(w[-1] - 0.04 * 0.14) < 1e-9
assert abs(w.max() - 0.04) < 1e-6
expect_error(lambda: lock_width(1, 0.04))
expect_error(lambda: lock_width(10, -1))
expect_error(lambda: lock_width(10, 0.04, root=1.5))

# ---- lock_bundle ---------------------------------------------------------
straight = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.5], [0.0, 0.0, -1.0]])
a = lock_bundle(straight, 240, 0.03, samples=36, clusters=4, seed=7, waves=())
assert a["paths"].shape == (240, 36, 3) and np.isfinite(a["paths"]).all()
assert a["radii"].shape == (240, 36)
assert np.all(a["radii"][:, 0] > a["radii"][:, -1])
assert a["guide"].shape == (36, 3)
assert np.allclose(a["guide"][0], straight[0])
assert np.allclose(a["guide"][-1], straight[-1])
assert np.abs(a["paths"][:, 0, 2] - 1.0).max() < 0.15
# A bundle must remain wider than a thin lock but narrower than an arbitrary cloud.
b = lock_bundle(straight, 240, 0.03, samples=36, clusters=4, seed=7, waves=())
assert np.array_equal(a["paths"], b["paths"])

c = lock_bundle(straight, 240, 0.06, samples=36, clusters=4, seed=7, waves=())
assert np.abs(c["paths"][:, 18] - c["paths"][:, 18].mean(0)).mean() > np.abs(
    a["paths"][:, 18] - a["paths"][:, 18].mean(0)
).mean()

# tip_spread only shortens; root stays at the guide start
short = lock_bundle(straight, 240, 0.03, samples=36, clusters=4, seed=7, tip_spread=0.25)
assert arc(short["paths"]).mean() < arc(a["paths"]).mean()
assert np.allclose(short["paths"][:, 0], a["paths"][:, 0])

# Rebind callback is applied before waves and must not move the roots again.
def rebind(paths):
    out = paths.copy()
    out[:, 0, 2] = 2.0
    return out


r = lock_bundle(
    straight,
    80,
    0.03,
    samples=32,
    clusters=3,
    seed=3,
    rebind=rebind,
    wave_start=0.35,
    waves=((0.8, 0.04, 0.2),),
)
assert np.allclose(r["paths"][:, 0, 2], 2.0)
no_wave = lock_bundle(
    straight, 80, 0.03, samples=32, clusters=3, seed=3, rebind=rebind, waves=()
)
assert np.abs(r["paths"][:, 24:] - no_wave["paths"][:, 24:]).max() > 1e-4

# Bad scales should fail loudly rather than create a malformed layer.
expect_error(lambda: lock_bundle(straight, 0, 0.03))
expect_error(lambda: lock_bundle(straight, 10, -0.01))
expect_error(lambda: lock_bundle(straight, 10, 0.03, flyaway=1.2))
expect_error(lambda: lock_bundle(straight, 10, 0.03, tip_spread=1.0))
expect_error(lambda: lock_bundle(straight, 10, 0.03, samples=1))

print("hair_locks: ok")
