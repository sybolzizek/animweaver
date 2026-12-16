"""Optional feature-grid observations. No network or fixed label vocabulary."""

from dataclasses import dataclass

import numpy as np


@dataclass
class FeatureGrid:
    """A regular HWC grid covering an entire camera frame, with optional soft regions."""

    features: np.ndarray
    regions: dict | None = None


def feature_session(path, output, *, threads=4):
    """Expose one float NCHW tensor on an in-memory copy of a trusted ONNX model."""
    import onnx
    import onnxruntime as ort

    model = onnx.load(str(path))
    graph = model.graph
    if output not in {name for node in graph.node for name in node.output}:
        raise ValueError("unknown model tensor")
    if output not in {x.name for x in graph.output}:
        graph.output.append(
            onnx.helper.make_tensor_value_info(
                output, onnx.TensorProto.FLOAT, [None] * 4
            )
        )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    return ort.InferenceSession(
        model.SerializeToString(), opts, providers=["CPUExecutionProvider"]
    )


def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-7)


def region_alignment(source, target):
    """Estimate translation from marginal quantiles of paired soft regions.

    The shift is in pixels, with reliability reduced by shape and area changes.
    Empty or missing evidence never specifies a zero-motion target.
    """
    if set(source) != set(target):
        raise ValueError("paired region names required")
    result = {}

    def quantiles(mask):
        def axis(q):
            return np.interp(
                np.linspace(0.1, 0.9, 9), np.cumsum(q) / q.sum(), np.arange(len(q))
            )

        return np.stack([axis(mask.sum(i)) for i in (0, 1)], axis=1)

    for key, a in source.items():
        a, b = np.asarray(a, float), np.asarray(target[key], float)
        if (
            a.ndim != 2
            or a.shape != b.shape
            or not a.size
            or any(
                not np.isfinite(m).all() or m.min() < 0 or m.max() > 1 for m in (a, b)
            )
        ):
            raise ValueError("paired finite probability masks expected")
        if min(a.sum(), b.sum()) <= 1e-8:
            continue
        diff = quantiles(b) - quantiles(a)
        shift = np.median(diff, axis=0)
        spread = np.median(np.linalg.norm(diff - shift, axis=1))
        reliability = (
            min(a.sum(), b.sum()) / max(a.sum(), b.sum()) / np.hypot(1, spread)
        )
        result[key] = dict(shift=shift.tolist(), weight=float(reliability))
    return result


def _planes(field, keys):
    import cv2

    a = np.asarray(field.features, dtype="f")
    if a.ndim != 3 or min(a.shape) < 2 or not np.isfinite(a).all():
        raise ValueError("expected finite HWC descriptors")
    if set(field.regions or {}) != set(keys):
        raise ValueError("provide the same named regions in both grids")
    planes = []
    for key in keys:
        mask = np.asarray(field.regions[key], dtype="f")
        if (
            mask.ndim != 2
            or not mask.size
            or not np.isfinite(mask).all()
            or mask.min() < 0
            or mask.max() > 1
        ):
            raise ValueError("invalid semantic mask")
        planes.append(cv2.resize(mask, a.shape[1::-1], interpolation=cv2.INTER_AREA))
    membership = np.stack(planes, axis=2) if planes else np.ones((*a.shape[:2], 1), "f")
    return _unit(a), membership


def _peak(scores, steps):
    """Mutual grid search with independent local maxima and ambiguous-peak veto."""
    k = scores.argmax(0)
    yy, xx = np.indices(k.shape)
    peak = scores[k, yy, xx]
    step = steps[k]
    runner = np.full_like(peak, -2.0)
    for plane, offset in zip(scores, steps):
        outside = ((step - offset) ** 2).sum(-1) > 1
        np.maximum(runner, plane, out=runner, where=outside)
    margin = peak - runner
    valid = (runner > -1) & (peak > 0.6) & (margin > 0.025)
    score = np.where(valid, peak * np.clip(margin / 0.12, 0, 1), 0)
    # Estimate within-cell position only for a complete, concave peak.
    sub = np.zeros_like(step, dtype=float)
    for axis, stride in enumerate((1, int(np.ptp(steps[:, 0])) + 1)):
        before = scores[(k - stride).clip(0, len(steps) - 1), yy, xx]
        after = scores[(k + stride).clip(0, len(steps) - 1), yy, xx]
        inner = (
            (abs(step[:, :, axis]) < steps[:, axis].max())
            & (before > -1)
            & (after > -1)
        )
        correction = (
            0.5 * (after - before) / np.maximum(2 * peak - before - after, 1e-6)
        )
        sub[:, :, axis] = np.where(inner, correction.clip(-0.5, 0.5), 0)
    return step, score, sub


def feature_anchors(source, target, shape, travel):
    """Symmetric local grid matching. Semantic membership gates feature scores.

    The output displacement is in camera pixels. A shared label alone supplies
    no match. Aggregate nearby evidence before testing peak uniqueness.
    """
    import cv2

    keys = sorted(source.regions or {})
    a, ma = _planes(source, keys)
    b, mb = _planes(target, keys)
    if a.shape != b.shape:
        raise ValueError("source and reference require matching feature grids")
    h, w = a.shape[:2]
    scale = np.array(shape[::-1]) / np.array([w, h])
    bound = np.maximum(2, np.ceil(travel / scale).astype(int))
    if np.prod(2 * bound + 1) * w * h > 16_000_000:
        raise ValueError("crop the camera or downsample the feature grid")
    steps = np.array(
        [
            (i, j)
            for j in range(-bound[1], bound[1] + 1)
            for i in range(-bound[0], bound[0] + 1)
        ],
        dtype=np.int32,
    )
    costs = np.full((len(steps), h, w), -2.0, "f")
    reverse = np.full_like(costs, -2.0)
    priors = region_alignment(
        dict(zip(keys, ma.transpose(2, 0, 1))), dict(zip(keys, mb.transpose(2, 0, 1)))
    )
    affinity = np.ones_like(costs)
    for k, (dx, dy) in enumerate(steps):
        if abs(dx) >= w or abs(dy) >= h:
            continue
        u = np.s_[max(0, -dy) : min(h, h - dy), max(0, -dx) : min(w, w - dx)]
        v = np.s_[max(0, dy) : min(h, h + dy), max(0, dx) : min(w, w + dx)]
        sim = np.einsum("ijk,ijk->ij", a[u], b[v])
        overlap = np.minimum(ma[u], mb[v]).sum(-1)
        union = np.maximum(ma[u], mb[v]).sum(-1)
        agreement = overlap / np.maximum(union, 1e-6)
        valid = (agreement > 0.35) & (overlap > 0.2)
        # Never use a class boundary to disambiguate identical feature vectors.
        local = cv2.blur(sim, (3, 3))
        score = np.where(valid, 0.7 * sim + 0.3 * local, -2.0)
        costs[k][u] = score
        reverse[-k - 1][v] = score
        if keys:
            # A region can lower confidence, never invent a feature peak.
            losses = []
            for key in keys:
                prior = priors.get(key)
                if prior is None:
                    losses.append(1.0)
                    continue
                dist = np.linalg.norm(np.array(prior["shift"]) - steps[k])
                losses.append(prior["weight"] * (1 - 1 / np.hypot(1, dist / 2)))
            common = np.minimum(ma[u], mb[v])
            affinity[k][u] = agreement * (
                1 - (common * np.asarray(losses)).sum(2) / np.maximum(overlap, 1e-6)
            )
    f, q, correction = _peak(costs, steps)
    back, r, inverse = _peak(reverse, steps)
    yy, xx = np.indices((h, w))
    x = (xx + f[:, :, 0]).clip(0, w - 1)
    y = (yy + f[:, :, 1]).clip(0, h - 1)
    shift = (f + 0.5 * (correction - inverse[y, x])) * scale
    keep = np.all(f + back[y, x] == 0, axis=-1) & (
        np.linalg.norm(shift, axis=-1) <= travel
    )
    # Competing basins and flat grids have no independent support.
    weight = np.where(
        keep, np.minimum(q, r[y, x]) * affinity[costs.argmax(0), yy, xx], 0.0
    ).clip(0, 1)
    return shift, weight


def sample_anchors(flow, weight, uv, shape):
    """Interpolate only supported shifts and penalize local disagreement."""
    from scipy.ndimage import map_coordinates

    xy = (uv + 0.5) * np.array(weight.shape[::-1]) / np.array(shape[::-1]) - 0.5

    def sample(z):
        return map_coordinates(z, xy.T[::-1], order=1, mode="constant", cval=0.0)

    mass = sample(weight)
    den = np.maximum(mass, 1e-8)
    delta = np.column_stack([sample(weight * s) / den for s in flow.transpose(2, 0, 1)])
    var = sample(weight * (flow * flow).sum(2)) / den - (delta * delta).sum(1)
    return delta, mass / np.sqrt(1 + np.maximum(0, var))
