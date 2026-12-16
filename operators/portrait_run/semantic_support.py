"""Fuse detector points with observed spans, preserving gaps in partial views."""

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from operators.surface_edit.semantic_render import label_spans, paired_spans

if __package__:
    from .eye_pass import CURVES
else:
    from eye_pass import CURVES


def face_probability(labels, *, neck=False):
    groups = [1, 2, 4, 5, 6, 7, 10, 11, 12]
    if neck:
        groups.append(17)
    return np.clip(labels[:, :, groups].sum(2), 0, 1)


def sample(field, points):
    return map_coordinates(field, points[:, ::-1].T, order=1, mode="constant", cval=0.0)


def fuse(points, labels):
    raw = np.asarray(points, float)
    q = raw.copy()
    scale = max(1.0, (raw[152, 1] - raw[[468, 473], 1].mean()) / 108)
    visibility = sample(gaussian_filter(face_probability(labels), scale), raw)
    confidence = 0.03 + 0.97 * visibility
    region = labels.argmax(2)
    counts = dict(lid=0, lip=0, nasal_base=0)

    def pull(name, indices, x, edge, limit):
        ids = np.asarray(indices, int)
        if len(x) < 3:
            return
        delta = np.interp(raw[ids, 0], x, edge, left=np.nan, right=np.nan) - raw[ids, 1]
        valid = (np.abs(delta) < limit * scale) & (visibility[ids] > 0.55)
        ii = ids[valid]
        shift = delta[valid]
        q[ii, 1] += 0.72 * visibility[ii] * shift * (1 - (shift / (limit * scale)) ** 2)
        counts[name] += len(ii)

    for up, dn, iris in CURVES.values():
        a, b = raw[up[0]], raw[up[-1]]
        # Isolate this eye in the image, regardless of the parser's L/R convention.
        row, col = np.ogrid[: region.shape[0], : region.shape[1]]
        window = (abs(col - (a[0] + b[0]) / 2) < abs(b[0] - a[0]) / 2 + 2 * scale) & (
            abs(row - raw[iris, 1]) < 10 * scale
        )
        x, top, bottom = label_spans(np.where(window, region, 0), [4, 5]).T
        pull("lid", up[1:-1], x, top - 0.5, 4)
        pull("lid", dn[1:-1], x, bottom + 0.5, 4)

    for run in paired_spans(region, [11], [12], max_gap=scale, sigma=scale):
        x, y, a, b = run.T
        pull("lip", [185, 40, 39, 37, 0, 267, 269, 270, 409], x, y - a, 5)
        pull("lip", [146, 91, 181, 84, 17, 314, 405, 321, 375], x, y + b, 5)
        if abs(raw[14, 1] - raw[13, 1]) < 1.5 * scale:
            pull(
                "lip",
                [80, 81, 82, 13, 312, 311, 310, 88, 178, 87, 14, 317, 402, 318],
                x,
                y,
                3,
            )
    x, _, base = label_spans(region, [2]).T
    pull("nasal_base", [97, 2, 326], x, base + 0.5, 4)
    return (
        q,
        confidence,
        dict(
            accepted=counts,
            low_support=int((visibility < 0.5).sum()),
            median_correction_px=float(
                np.median(abs(q[:, 1] - raw[:, 1])[q[:, 1] != raw[:, 1]])
            )
            if np.any(q[:, 1] != raw[:, 1])
            else 0.0,
        ),
    )
