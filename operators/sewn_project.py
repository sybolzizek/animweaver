"""Weld before integration. Project paper edge and bias lengths on a moving skin."""

import numpy as np
from scipy.spatial import cKDTree
from scipy import sparse
from .worn_surface import normals
from .wardrobe import bind_surface as binding


def unit(v):
    return v / np.maximum(1e-10, np.linalg.norm(v, axis=-1, keepdims=True))


def solve(
    pattern,
    rest,
    body,
    tri,
    sockets,
    *,
    fps=24,
    iterations=12,
    gap=0.008,
    follow=0.024,
    bend=0.045,
    drag=0.76,
    self_gap=0.006,
    fit_rest=False,
):
    """Positions and material in metres. Approximate vertex contacts, fixed dt.

    fit_rest relaxes a rough placement before frame one. Socket targets stay
    fixed. Rebind after relaxation so the motion leash follows the fitted cut.
    """
    if (
        fps <= 0
        or iterations < 1
        or gap < 0
        or min(follow, bend, self_gap) < 0
        or not 0 <= drag <= 1
    ):
        raise ValueError("bad dynamics")
    paper, placed, faces, _, _ = pattern.arrays()
    x, f, index = pattern.join(placed)
    bind = binding(x, rest)
    pins = np.zeros(len(x))
    for ids in sockets.values():
        pins[index[ids]] = 6
    # One set of DOFs per seam. Keep both pattern metrics where ease differs.
    edges = np.vstack(
        [faces[:, [a, b]] for a, b in [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)]]
    )
    D = np.linalg.norm(paper[edges[:, 0]] - paper[edges[:, 1]], axis=1)
    i, j = index[edges].T
    size = len(x)
    W = np.repeat([0.5] * 4 + [0.32] * 2, len(f))
    E = sparse.csr_matrix(
        (
            np.tile([1.0, -1.0], len(i)),
            (np.repeat(np.arange(len(i)), 2), np.stack([i, j], 1).ravel()),
        ),
        shape=(len(i), size),
    )
    A = E.T @ sparse.diags(W)
    L = A @ E
    inertia = 0.047 * (fps / 24) ** 2
    system = L + bend * (L.T @ L) + sparse.diags(pins + follow + inertia)
    solve_step = sparse.linalg.splu(system.tocsc()).solve
    if fit_rest:
        # Static local/global iterations. Remove the motion leash and gravity
        # during fitting. A small proximal term keeps unconstrained islands stable.
        prox = 0.002
        static = sparse.linalg.splu(
            (L + bend * (L.T @ L) + sparse.diags(pins + prox)).tocsc()
        ).solve
        N = normals(rest, tri)
        guide, anchor, outward = bind(rest, N)
        samples = np.vstack([rest, rest[tri].mean(1)])
        ns = np.vstack([N, unit(N[tri].sum(1))])
        tree = cKDTree(samples)
        goal = pins[:, None] * guide
        for _ in range(max(60, iterations * 5)):
            x = static(goal + prox * x + A @ (unit(E @ x) * D[:, None]))
            dist, near = tree.query(x)
            n = ns[near]
            depth = gap - ((x - samples[near]) * n).sum(1)
            contact = (dist < 0.055) & ((n * outward).sum(1) > -0.25)
            x += np.where(contact, np.clip(depth, 0, 0.015), 0)[:, None] * n
        bind = binding(x, rest)
    out = []
    old = None
    prev = None
    for frame, skin in enumerate(body):
        N = normals(skin, tri)
        guide, anchor, outward = bind(skin, N)
        # Keep material on the exposed side even when the nearest triangle
        # switches to the opposite wall of a bent limb.
        allowance = np.clip(np.sum((guide - anchor) * outward, axis=1) - gap, 0, 0.035)
        guide += (
            np.maximum(0, gap - np.sum((guide - anchor) * outward, axis=1))[:, None]
            * outward
        )
        if old is None:
            old = guide
            prev = guide
            x = guide
        drift = guide - old
        predicted = x + drift + drag * (x - prev - drift)
        predicted[:, 2] -= 9.81 / fps**2
        rhs = (pins + follow)[:, None] * guide + inertia * predicted
        prev = x
        x = x + drift
        old = guide
        samples = np.vstack([skin, skin[tri].mean(1)])
        ns = np.vstack([N, unit(N[tri].sum(1))])
        tree = cKDTree(samples)
        count = iterations if frame else iterations * 3
        for step in range(count):
            x = solve_step(rhs + A @ (unit(E @ x) * D[:, None]))
            if step % 3 == 0 or step == count - 1:
                if self_gap:
                    pairs = cKDTree(x).query_pairs(self_gap, output_type="ndarray")
                    a, b = pairs.T
                    vec = x[a] - x[b]
                    delta = 0.45 * (self_gap * unit(vec) - vec)
                    np.add.at(x, a, delta)
                    np.add.at(x, b, -delta)
                rel = x - guide
                rel -= (
                    np.minimum(0, (rel * outward).sum(1) + allowance)[:, None] * outward
                )
                x = guide + rel / np.maximum(
                    1,
                    np.linalg.norm(rel, axis=1, keepdims=True)
                    / (0.018 + allowance[:, None]),
                )
                d, ix = tree.query(x)
                direction = ns[ix]
                h = np.sum((x - samples[ix]) * direction, axis=1)
                x += (
                    np.where(
                        (d < 0.055) & ((direction * outward).sum(1) > -0.25),
                        np.clip(gap - h, 0, 0.025),
                        0,
                    )[:, None]
                    * direction
                )
        if not np.isfinite(x).all():
            raise ArithmeticError("invalid cloth")
        out.append(x.astype("f"))
    return np.stack(out), f, index
