"""Compare calibrated projected spans without assuming a particular detector."""

import numpy as np

FACE_SPANS = {
    "pupils": [(468, 473)],
    "mouth": [(61, 291), (78, 308)],
    "jaw": [(132, 361), (58, 288), (172, 397)],
    "outer_eyes": [(33, 263)],
    "nose": [(98, 327)],
    "chin_width": [(148, 377)],
}


def span_report(
    reference,
    initial,
    result=None,
    *,
    groups=FACE_SPANS,
    pixels_per_unit=1.0,
    deadband=0.5,
):
    """Use like-sized images and matched poses. An offset is per side in model units."""
    arrays = [
        np.asarray(a, float) for a in (reference, initial, result) if a is not None
    ]
    if (
        not np.isfinite([pixels_per_unit, deadband]).all()
        or pixels_per_unit <= 0
        or deadband < 0
        or len(arrays) < 2
        or any(
            a.ndim != 2 or a.shape != arrays[0].shape or a.shape[1] < 2 for a in arrays
        )
    ):
        raise ValueError("invalid scale or landmarks")
    out = {}
    for label, pairs in groups.items():
        pairs = np.asarray(pairs)
        if (
            pairs.ndim != 2
            or pairs.shape[1] != 2
            or not pairs.size
            or pairs.dtype.kind not in "iu"
            or pairs.min() < 0
            or pairs.max() >= len(arrays[0])
        ):
            raise ValueError("invalid landmark pairs")
        i, j = pairs.T
        spans = np.array([a[j, 0] - a[i, 0] for a in arrays])
        ok = np.all(np.isfinite(spans) & (spans > 0), axis=0)
        if not ok.any():
            out[label] = dict(status="missing")
            continue
        s = spans[:, ok]
        errors = np.abs(s - s[0]).mean(1)
        item = dict(
            target=float(s[0].mean()),
            before=float(s[1].mean()),
            offset=float(np.median(s[0] - s[1]) / (2 * pixels_per_unit)),
            error_before=float(errors[1]),
        )
        if len(s) == 3:
            gain = errors[1] - errors[2]
            item.update(
                after=float(s[2].mean()),
                error_after=float(errors[2]),
                status="stable"
                if abs(gain) <= deadband
                else "closer"
                if gain > 0
                else "worse",
            )
        out[label] = item
    return out


def review_regions(reports):
    """Flag conflicting or unreliable regions before visual inspection."""
    if not reports:
        raise ValueError("expected view reports")
    flags = {}
    for name in sorted(set().union(*reports)):
        states = [r.get(name, {}).get("status", "missing") for r in reports]
        if "worse" in states:
            flags[name] = "conflict" if "closer" in states else "worse"
        elif "missing" in states:
            flags[name] = "missing"
    return flags


def audit_images(triples, detect, *, groups=FACE_SPANS, deadband=0.5):
    """Pass aligned (reference, before, after) crops and a detector returning Nx2 pixels."""
    reports = []
    for triple in triples:
        if len(triple) != 3 or len({a.shape[:2] for a in triple}) != 1:
            raise ValueError("expected three equal-size crops per view")
        results = [detect(a) for a in triple]
        if any(x is None for x in results):
            reports.append({k: dict(status="missing") for k in groups})
        else:
            reports.append(span_report(*results, groups=groups, deadband=deadband))
    return dict(views=reports, review=review_regions(reports))
