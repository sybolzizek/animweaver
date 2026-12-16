"""Detector-driven frontal corrections with a separate oblique acceptance view."""

import numpy as np

PAIRS = [
    (234, 454),
    (93, 323),
    (132, 361),
    (58, 288),
    (172, 397),
    (136, 365),
    (150, 379),
    (149, 378),
    (148, 377),
    (33, 263),
    (133, 362),
    (468, 473),
    (70, 300),
    (105, 334),
    (107, 336),
    (98, 327),
    (61, 291),
    (78, 308),
    (159, 386),
    (145, 374),
]
MID = [1, 2, 0, 13, 14, 17, 152]


def frame(pts):
    p = np.asarray(pts, float)[:, :2]
    if len(p) < 478 or not np.isfinite(p).all():
        raise ValueError("478 finite landmarks required")
    origin = p[[468, 473]].mean(0)
    axis = p[473] - p[468]
    if axis[0] < 4:
        raise ValueError("invalid frontal view")
    axis /= np.linalg.norm(axis)
    rot = np.array([axis, [-axis[1], axis[0]]])
    q = (p - origin) @ rot.T
    scale = q[152, 1]
    if scale < 10:
        raise ValueError("invalid chin")
    return q / scale, origin, rot, scale


def measures(pts):
    p = frame(pts)[0]

    def width(i, j):
        return float(p[j, 0] - p[i, 0])

    def height(i, j):
        return float(p[j, 1] - p[i, 1])

    return dict(
        cheek=width(93, 323),
        jaw=width(172, 397),
        lower=width(150, 379),
        chin=width(148, 377),
        pupils=width(468, 473),
        mouth=width(61, 291),
        nose=width(98, 327),
        eye_width=(width(33, 133) + width(362, 263)) / 2,
        aperture=(height(159, 145) + height(386, 374)) / 2,
        iris=(abs(width(469, 471)) + abs(width(474, 476))) / 2,
        lip=height(0, 17),
        brow=-float(p[[105, 334], 1].mean()),
        nose_y=float(p[2, 1]),
        mouth_y=float(p[13, 1]),
    )


def propose(ref, source, gain=1):
    """XY image anchors, bounded shifts, radii and confidence from two views."""
    a, b = [frame(t)[0] for t in ref]
    x, o, r, s = frame(source[0])
    y = frame(source[1])[0]
    rows = []
    for i, j in PAIRS + [(k, k) for k in MID]:

        def feature(q):
            return np.array([(q[j, 0] - q[i, 0]) / 2, (q[i, 1] + q[j, 1]) / 2])

        d = feature(a) - feature(x)
        other = feature(b) - feature(y)
        conf = 1 / (1 + np.abs(d - other) / 0.045)
        delta = np.clip(d, -0.055, 0.055) * conf * gain
        radius = np.clip(np.linalg.norm(x[j] - x[i]) * 0.26, 0.095, 0.32)
        if i in (159, 145, 33, 133, 468):
            radius = 0.105
        if i in MID:
            radius = 0.14
        for k, sign in [(i, -1), (j, 1)][: 1 if i == j else 2]:
            rows.append(
                [*(x[k] @ r * s + o), *((delta * [sign, 1]) @ r * s), radius * s, *conf]
            )
    return np.array(rows)


def assess(ref, current):
    err = []
    for a, b in zip(ref, current, strict=True):
        x, y = measures(a), measures(b)
        err.append({k: abs(y[k] - v) / max(abs(v), 0.12) for k, v in x.items()})
    return err


def feedback_loop(ref, initial, render, *, steps=3):
    """render(parent, controls, index) returns fresh landmark arrays, never edits parent."""
    if len(ref) != 2 or len(initial) != 2:
        raise ValueError("front and oblique required")
    best = 0
    current = initial
    gain = 1.0

    def stats(p):
        e = assess(ref, p)
        return e, np.array([np.mean(list(row.values())) for row in e])

    e, score = stats(initial)
    log = [dict(index=0, accepted=True, errors=e, score=score.tolist())]
    for k in range(1, steps + 1):
        proposal = propose(ref, current, gain)
        trial = render(best, proposal, k)
        if trial is None:
            log.append(
                dict(index=k, parent=best, accepted=False, reason="detector failure")
            )
            gain *= 0.5
            continue
        te, ts = stats(trial)
        flags = [
            (i, key)
            for i, row in enumerate(te)
            for key, val in row.items()
            if val > e[i][key] + 0.065
        ]
        accept = bool(
            ts.mean() < score.mean() - 0.0003
            and np.all(ts <= score + 0.002)
            and not flags
        )
        log.append(
            dict(
                index=k,
                parent=best,
                accepted=accept,
                gain=gain,
                errors=te,
                score=ts.tolist(),
                flags=flags,
            )
        )
        if accept:
            best, current, e, score = k, trial, te, ts
        gain *= 0.8 if accept else 0.5
    return best, log


def pixel_warp(uv, controls, *, batch=4096):
    """Evaluate bounded Gaussian displacements on projected vertices in batches."""
    uv = np.asarray(uv, float)
    c = np.asarray(controls, float)
    if (
        uv.ndim != 2
        or uv.shape[1] != 2
        or c.ndim != 2
        or c.shape[1] < 5
        or np.any(c[:, 4] <= 0)
        or batch < 1
        or not np.isfinite(uv).all()
        or not np.isfinite(c).all()
    ):
        raise ValueError("invalid points or controls")
    result = np.zeros_like(uv)
    for i in range(0, len(uv), batch):
        d = (uv[i : i + batch, None, :] - c[None, :, :2]) / c[None, :, 4:5]
        w = np.exp(-1.3 * np.sum(d * d, axis=2))
        result[i : i + batch] = (w @ c[:, 2:4]) / np.maximum(1, w.sum(1, keepdims=True))
    return result


def run_files(directory, reference, detector, renderer, *, steps=3):
    """Renderer(parent_dir_or_None, fresh_dir, controls_or_None) returns two image paths."""
    from pathlib import Path
    import json

    root = Path(directory)
    root.mkdir(parents=True, exist_ok=False)

    def observe(paths):
        points = [detector(p) for p in paths]
        if len(points) != 2 or any(v is None for v in points):
            return None
        try:
            for v in points:
                frame(v)
        except ValueError:
            return None
        return points

    ref = observe(reference)
    if ref is None:
        raise ValueError("invalid reference detection")

    def trial(parent, c, k):
        dest = root / str(k)
        dest.mkdir()
        if c is not None:
            np.save(dest / "controls.npy", c)
        return observe(
            renderer(None if parent is None else root / str(parent), dest, c)
        )

    initial = trial(None, None, 0)
    if initial is None:
        raise ValueError("invalid baseline detection")
    best, log = feedback_loop(ref, initial, trial, steps=steps)
    (root / "audit.json").write_text(json.dumps(dict(best=best, log=log), indent=2))
    return root / str(best)
