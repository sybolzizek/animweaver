"""NumPy-only, evaluated-surface feedback for an already fitted cage."""

import numpy as np

if __package__:
    from .quality import inspect_surface
    from .rotation import proper_rotation
else:
    from quality import inspect_surface
    from rotation import proper_rotation


def _proposal(rest, goal, adj, seed, halo):
    # Each connected cluster gets a rigid approximation of its fitted motion.
    weight = np.zeros(len(rest))
    step = np.zeros_like(rest)
    left = set(seed)
    while left:
        group = {left.pop()}
        front = group
        while front:
            front = set.union(*(adj[i] for i in front)) & left
            left -= front
            group |= front
        visited = set(group)
        ring = set(group)
        influence = {i: 1.0 for i in group}
        for k in range(1, halo + 1):
            if not ring:
                break
            ring = set.union(*(adj[i] for i in ring)) - visited
            visited |= ring
            influence.update(
                {i: 0.5 + 0.5 * np.cos(np.pi * (k - 1) / halo) for i in ring}
            )
        core = sorted(group)
        a, b = rest[core].mean(0), goal[core].mean(0)
        R = proper_rotation(((rest[core] - a).T @ (goal[core] - b))[None])[0]
        ids = np.asarray(sorted(visited))
        w = np.array([influence[i] for i in ids])
        step[ids] += w[:, None] * ((rest[ids] - a) @ R.T + b - goal[ids])
        weight[ids] += w
    return goal + step / np.maximum(weight, 1.0)[:, None]


def feedback(
    rest,
    fitted,
    faces,
    measure,
    *,
    max_drift,
    protected=(),
    halo=4,
    rounds=3,
    cage_guard=None,
):
    """measure(cage) returns (priority tuple of nonnegative costs, failing control face IDs).
    Caller evaluates candidates and commits only the returned positions.
    """
    p = np.asarray(rest, float)
    base = np.asarray(fitted, float)
    if (
        p.shape != base.shape
        or p.ndim != 2
        or p.shape[1] != 3
        or not np.isfinite([p, base]).all()
    ):
        raise ValueError("Expected corresponding finite cages")
    if (
        not np.isfinite(max_drift)
        or max_drift <= 0
        or not isinstance(halo, int)
        or halo < 1
        or not isinstance(rounds, int)
        or rounds < 1
    ):
        raise ValueError("Invalid drift, halo or rounds")
    faces = [np.asarray(row) for row in faces]
    adj = [set() for _ in p]
    for row in faces:
        if (
            row.ndim != 1
            or len(row) < 3
            or row.dtype.kind not in "iu"
            or row.min() < 0
            or row.max() >= len(p)
        ):
            raise ValueError("Invalid cage face")
        for i, j in zip(row, np.roll(row, 1)):
            adj[i].add(j)
            adj[j].add(i)
    pins = np.asarray(protected)
    if pins.ndim != 1 or (
        pins.size
        and (pins.dtype.kind not in "iu" or pins.min() < 0 or pins.max() >= len(p))
    ):
        raise ValueError("Invalid pins")

    def assess(q):
        metrics, bad = measure(q.copy())
        score = tuple(float(v) for v in metrics)
        if not score or not np.isfinite(score).all() or min(score) < 0:
            raise ValueError("Invalid costs")
        idx = np.asarray(bad)
        if idx.ndim != 1 or (
            idx.size
            and (idx.dtype.kind not in "iu" or idx.min() < 0 or idx.max() >= len(faces))
        ):
            raise ValueError("Invalid evaluated face ownership")
        return score, idx

    q = base.copy()
    score, bad = assess(q)
    history = [score]
    for _ in range(rounds):
        if not len(bad):
            break
        seed = np.unique(np.concatenate([faces[i] for i in bad]))
        trial = _proposal(p, q, adj, seed, halo)
        delta = trial - base
        trial = (
            base
            + delta
            * np.minimum(
                1.0, max_drift / np.maximum(np.linalg.norm(delta, axis=1), 1e-30)
            )[:, None]
        )
        trial[pins.astype(int)] = base[pins.astype(int)]
        for scale in (1.0, 0.5, 0.25, 0.125):
            candidate = q + scale * (trial - q)
            if cage_guard is not None and not cage_guard(candidate):
                continue
            new, issues = assess(candidate)
            if len(new) != len(score):
                raise ValueError("Cost dimensions changed")
            if new < score:
                q, score, bad = candidate, new, issues
                history.append(score)
                break
        else:
            break
    drift = np.linalg.norm(q - base, axis=1)
    return dict(positions=q, history=history, remaining_faces=bad, drift=drift)


def surface_cost(
    rest,
    posed,
    triangles,
    owners,
    *,
    stretch_bounds,
    min_area_ratio=0.2,
    min_normal_dot=0.0,
):
    """Prioritize abnormal normal turns and area loss, then stretch violations."""
    if np.shape(owners) != (len(triangles),):
        raise ValueError("Need owner per triangle")
    r = inspect_surface(
        rest,
        posed,
        triangles,
        strict=False,
        return_fields=True,
        stretch_bounds=stretch_bounds,
        min_normal_dot=min_normal_dot,
        min_area_ratio=min_area_ratio,
    )
    data = r["fields"]
    dot = data["normal_dot"]
    bad = (dot < min_normal_dot) | (data["area_ratio"] < min_area_ratio)
    stretched = r["bad_stretch_ids"]
    violations = bad.copy()
    violations[stretched] = True
    return (int((dot < 0).sum()), int(bad.sum()), len(stretched)), np.unique(
        np.asarray(owners)[violations]
    )


def regional_fit(neutral, triangles, fields, *, bounds=None, backtracks=5):
    """Apply ordered displacement layers, backtracking only the current layer.

    Validate all incident triangles against the same neutral surface. Earlier
    fields have priority. This checks local distortion, not global contact.
    """
    p = np.asarray(neutral, float)
    f = np.asarray(triangles)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or not np.isfinite(p).all()
        or f.ndim != 2
        or f.shape[1] != 3
        or not len(f)
        or f.dtype.kind not in "iu"
        or f.min() < 0
        or f.max() >= len(p)
        or not isinstance(backtracks, int)
        or backtracks < 0
    ):
        raise ValueError("Expected finite vertices and indexed triangles")
    limits = dict(bounds or {})
    if set(limits) - {
        "min_edge_ratio",
        "max_edge_ratio",
        "min_area_ratio",
        "min_normal_dot",
        "stretch_bounds",
    }:
        raise ValueError("Expected local triangle limits")
    q = p.copy()
    weights = {}
    for name, field in fields.items():
        d = np.asarray(field, float)
        if d.shape != p.shape or not np.isfinite(d).all():
            raise ValueError("Invalid displacement layer")
        moving = np.any(d != 0, axis=1)
        affected = f[moving[f].any(axis=1)]
        if not len(affected):
            if moving.any():
                raise ValueError("No incident faces")
            weights[name] = 0.0
            continue
        ids, indices = np.unique(affected.ravel(), return_inverse=True)
        if not np.isin(np.flatnonzero(moving), ids).all():
            raise ValueError("Isolated moving vertex")
        weights[name] = 0.0
        for step in range(backtracks + 1):
            w = 2.0 ** (-step)
            candidate = q[ids] + w * d[ids]
            report = inspect_surface(
                p[ids], candidate, indices.reshape(-1, 3), strict=False, **limits
            )
            if report["within_bounds"]:
                q[ids] = candidate
                weights[name] = w
                break
    return dict(positions=q, weights=weights)
