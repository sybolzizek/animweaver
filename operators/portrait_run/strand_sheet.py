"""Interpolated ribbons of native strands between ordered, homologous guides."""

import numpy as np
from operators.fiber import curl_layers


def crown_envelope(paths, scalp, up, *, retain=0.46, transition=0.04):
    """Attenuate excess volume along camera up. Anchor each follicle exactly."""
    u = np.asarray(up, float)
    if (
        not 0 < retain <= 1
        or transition <= 0
        or not np.all(np.isfinite(u))
        or np.linalg.norm(u) < 1e-9
    ):
        raise ValueError("Invalid crown envelope")
    u = u / np.linalg.norm(u)
    excess = np.maximum(0, paths @ u - np.max(scalp @ u) + transition)
    delta = (1 - retain) * excess**2 / (excess + transition)
    return paths - (delta - delta[:, :1])[:, :, None] * u


def ribbon(
    guides, count, steps, rng, *, spread=0.02, loose=0.025, cutoff=(0.93, 1.0), packs=40
):
    """Input coordinates in local Blender units. Return paths and per-point radii."""
    guides = np.asarray(guides, float)
    if (
        guides.ndim != 3
        or guides.shape[2] != 3
        or min(guides.shape[:2]) < 2
        or not np.isfinite(guides).all()
    ):
        raise ValueError("Provide at least two matching guide paths")
    if not 0 < cutoff[0] <= cutoff[1] <= 1 or steps < 5 or count < 1 or packs < 1:
        raise ValueError("Invalid sampling")
    # Shared lateral drift inside a bundle, dispersed width at the roots.
    s = (rng.permutation(count) + rng.random(count)) / count
    band = np.minimum((s * packs).astype(int), packs - 1)
    t = np.linspace(0.0, 1.0, steps)

    def cubic(a, b, c, d, u):
        return b + 0.5 * u * (
            c - a + u * (2 * a - 5 * b + 4 * c - d + u * (3 * b - a - 3 * c + d))
        )

    u = s * (len(guides) - 1)
    k = u.astype(int)
    g = np.pad(guides, ((1, 1), (0, 0), (0, 0)), mode="edge")
    paths = cubic(*(g[k + j] for j in range(4)), (u - k)[:, None, None])
    # Broad, intermediate and individual strand variation. Keep root offsets
    # small for subsequent projection onto the actual subdivided skin.
    p = np.linspace(0.0, 1.0, paths.shape[1])[:, None]
    amp = rng.normal(size=(packs, 1, 3))[band] * spread
    paths += amp * np.sin(p * 6 + rng.uniform(-3, 3, (packs, 1, 1))[band])
    paths += rng.normal(size=(count, 1, 3)) * spread * 0.49
    paths += rng.normal(size=paths.shape) * spread * 0.21
    paths += rng.normal(size=(count, 1, 3)) * loose * p**1.5
    fly = rng.random(count) < 0.032
    paths[fly] += rng.normal(size=(fly.sum(), 1, 3)) * spread * 2.0 * np.sin(p * 4.0)
    s = t * rng.uniform(*cutoff, size=(count, 1)) * (paths.shape[1] - 1)
    i = s.astype(int).clip(max=paths.shape[1] - 2)
    j = np.arange(count)[:, None]
    fields = np.pad(paths, ((0, 0), (1, 1), (0, 0)), mode="edge")
    y = cubic(*(fields[j, i + offset] for offset in range(4)), (s - i)[:, :, None])
    y = curl_layers(
        y,
        [(1.45, spread * 0.65, 0.081), (0.48, spread * 0.17, 0.023)],
        envelope=np.clip(7 * t, 0, 1),
        seed=int(rng.integers(1000000)),
    )
    r = (
        rng.uniform(0.000295, 0.000515, (count, 1))
        * (0.65 + 0.35 * np.clip(t * 18, 0, 1))
        * (1 - 0.967 * t**3.2)
    )
    r[fly] *= 0.66
    return y, r
