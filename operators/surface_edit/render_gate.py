"""Native-image acceptance for surface proposals, using pre-registered masks."""

import numpy as np
from .fusion import _contrast


def read_final(png, exr, *, layer=None):
    """Pair display-referred output and full precision passes of the same exposure."""
    import cv2 as cv
    from ..look_response import read_response

    image = cv.imdecode(np.fromfile(png, np.uint8), cv.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unreadable beauty pass: {png}")
    parts = read_response(exr, layer=layer)
    return image[:, :, ::-1], parts


def _anisotropy(position, uv, mask):
    """Compute singular value ratio of d(world)/d(UV) on valid pixel triangles.

    A screen-space UV derivative alone mistakes foreshortening for stretch.
    Skip discontinuous, seam-crossing or poorly conditioned triangles.
    """
    y, x = np.nonzero(mask[:-1, :-1] & mask[1:, :-1] & mask[:-1, 1:])
    result = np.full(mask.shape, np.nan, np.float32)
    if not len(y):
        return result

    def tangents(field):
        center = field[y, x].astype(float)
        return field[y, x + 1] - center, field[y + 1, x] - center

    a, b = tangents(position)
    u, v = tangents(uv)
    # The common determinant cancels from the ratio.
    dx = a * v[:, 1:] - b * u[:, 1:]
    dy = b * u[:, :1] - a * v[:, :1]
    length = np.linalg.norm
    det = abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
    valid = det > np.maximum(1e-15, 0.025 * length(u, axis=1) * length(v, axis=1))
    for pair in ((a, b), (u, v)):
        step = np.maximum(*(length(e, axis=1) for e in pair))
        valid &= step <= 8 * np.median(step)
    area = length(np.cross(dx, dy), axis=1)
    valid &= area > 1e-30
    s = ((dx[valid] ** 2 + dy[valid] ** 2).sum(1) / area[valid]) * 0.5
    result[y[valid], x[valid]] = s + np.sqrt(np.maximum(0, s * s - 1))
    return result


def _frame(exposure):
    import cv2 as cv

    rgb, parts = exposure
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("Expected display RGB uint8")
    for key, width in (
        ("Object Index", 1),
        ("Normal", 3),
        ("Glossy", 3),
        ("Diffuse", 3),
        ("Position", 3),
        ("UV", 2),
    ):
        a = parts[key]
        if a.shape != (*rgb.shape[:2], width) or not np.isfinite(a).all():
            raise ValueError(f"Invalid size or nonfinite {key} pass")
    y = rgb.astype("f") @ np.array([0.2126, 0.7152, 0.0722], "f") / 255
    detail = abs(cv.GaussianBlur(y, (0, 0), 0.7) - cv.GaussianBlur(y, (0, 0), 2.5))
    return parts["Object Index"][:, :, 0], y, detail


def _hotspot(bad, support, tile):
    """Worst occupied block, in top-left PNG coordinates (exclusive upper bounds)."""
    h, w = support.shape
    rows, cols = np.arange(0, h, tile), np.arange(0, w, tile)

    def counts(a):
        return np.add.reduceat(np.add.reduceat(a, rows, axis=0), cols, axis=1)

    pixels = counts(support)
    hits = counts(bad & support)
    # A few isolated samples at a silhouette should not veto an entire take.
    fraction = hits / np.maximum(pixels, min(support.sum(), max(8, tile * tile // 10)))
    i, j = np.unravel_index(fraction.argmax(), fraction.shape)
    return dict(
        fraction=float(fraction[i, j]),
        pixels=int(hits.sum()),
        box=[
            int(j * tile),
            int(i * tile),
            min(int((j + 1) * tile), w),
            min(int((i + 1) * tile), h),
        ]
        if hits[i, j]
        else None,
    )


def _windows(ids, index, outer, area, crop, positions=None, covered=None):
    """Small inner-surface islands completely enclosed by another visible layer."""
    import cv2 as cv

    if outer == index or not isinstance(area, int) or area < 1:
        raise ValueError("Expected distinct layers and a positive island area")
    _, labels, stats, _ = cv.connectedComponentsWithStats((ids == index).astype("u1"))
    h, w = ids.shape
    boxes = []
    for i, (x, y, dx, dy, n) in enumerate(stats[1:], 1):
        if n < 3 or n > area or x == 0 or y == 0 or x + dx == w or y + dy == h:
            continue
        block = np.s_[y - 1 : y + dy + 1, x - 1 : x + dx + 1]
        here = labels[block] == i
        if crop.ndim and not crop[block][here].any():
            continue
        rim = cv.dilate(here.astype("u1"), np.ones((3, 3), "u1")).astype(bool) & ~here
        if (ids[block][rim] == outer).all():
            if covered is not None:
                covered[block] |= here
            window = dict(
                box=[int(a) for a in (x, y, x + dx, y + dy)],
                pixels=int(n),
                cover=int(outer),
            )
            if positions is not None:
                points = positions[block][here]
                window["world"] = points[:: max(1, (len(points) + 31) // 32)].tolist()
            boxes.append(window)
    return boxes


def review_frame(exposure, regions, *, anchor=None, tile=64):
    """Review a matched shot. Keep fixed baseline coverage even under occlusion.

    Each named region has an object index, optional fixed mask, target bands
    for luma, spec_share or detail and per-defect maximum local fractions.
    Set texture=True for UV diagnostics. No identity or realism score.
    """
    import cv2 as cv
    from ..look_response import highlight_feedback

    if not regions or not isinstance(tile, int) or tile < 1:
        raise ValueError("Expected regions and positive tile size")
    ids, y, detail = _frame(exposure)
    anchor = exposure if anchor is None else anchor
    base, y0, detail0 = _frame(anchor) if anchor is not exposure else (ids, y, detail)
    if base.shape != ids.shape:
        raise ValueError("Exposure dimensions changed")
    output = {}
    for key, rule in regions.items():
        crop = np.asarray(rule.get("mask", True), bool)
        if crop.ndim and crop.shape != ids.shape:
            raise ValueError("Mask dimensions changed")
        support = (base == rule["index"]) & crop
        visible = (ids == rule["index"]) & crop
        if not support.any():
            raise ValueError(f"Empty anchor for {key}")
        both = visible & support
        pixels = int(visible.sum())
        metrics = dict(pixels=pixels, anchor_pixels=int(support.sum()))
        if pixels:
            metrics.update(highlight_feedback(exposure[1], {key: visible})[key])
            metrics.update(
                luma=float(np.median(y[visible])), detail=float(detail[visible].mean())
            )
        issues = {}

        def check(name, event, domain=support):
            issues[name] = _hotspot(event, domain, tile)

        lost = cv.dilate(visible.astype("uint8"), np.ones((3, 3), "u1")) == 0
        if "under" in rule and anchor is not exposure:
            repaired = np.zeros_like(support)
            previous = _windows(
                base,
                rule["index"],
                rule["under"],
                rule.get("max_island", tile**2),
                crop,
                covered=repaired,
            )
            # Only the exact baseline defect pixels, now hidden by the intended
            # cover, are exempt. A different occluder still counts as a loss.
            lost &= ~(repaired & (ids == rule["under"]))
        check("occlusion", lost)
        box = issues["occlusion"]["box"]
        if box:
            x, top, right, bottom = box
            block = np.s_[top:bottom, x:right]
            owners, counts = np.unique(
                ids[block][lost[block] & support[block]], return_counts=True
            )
            issues["occlusion"]["owners"] = [
                dict(index=int(owners[i]), pixels=int(counts[i]))
                for i in np.argsort(-counts)
            ]
        check("shadow", both & (y < y0 * 0.60) & (y0 - y > 0.12))
        check("clipping", both & (y > 0.983) & (y0 < 0.95))
        # Keep the 1 px registration tolerance used for silhouettes. A moving
        # seam must not count as erased just because its edge shifted one pixel.
        nearby = cv.dilate(detail * visible, np.ones((3, 3), "u1"))
        check("detail_loss", both & (detail0 > 0.035) & (nearby < 0.30 * detail0))
        a, b = (frame[1]["Normal"] for frame in (exposure, anchor))
        check("normal", both & (np.sum((a - b) ** 2, axis=-1) > 0.59))
        if rule.get("texture"):

            def measure(frame, m):
                return _anisotropy(frame[1]["Position"], frame[1]["UV"], m)

            current = measure(exposure, visible)
            prior = current if anchor is exposure else measure(anchor, support)
            valid = np.isfinite(current) & np.isfinite(prior) & both
            metrics["uv_samples"] = int(valid.sum())
            if valid.any():
                metrics["uv_p95"] = float(np.percentile(current[valid], 95))
            check("stretch", valid & (current > np.maximum(2.0, prior * 1.4)))
            check("uv_lost", both & np.isfinite(prior) & ~np.isfinite(current))
        limits = dict(
            occlusion=0.16,
            shadow=0.15,
            clipping=0.05,
            detail_loss=0.15,
            normal=0.20,
            **({"stretch": 0.12, "uv_lost": 0.15} if rule.get("texture") else {}),
        )
        for name, value in rule.get("limits", {}).items():
            if name not in limits or not 0 <= value <= 1:
                raise ValueError(f"Invalid limit for {name}")
            limits[name] = value
        veto = [name for name, v in limits.items() if issues[name]["fraction"] > v]
        if "occlusion" in veto:
            evidence = {}
            missing = lost & support
            for index in np.unique(ids[missing]):
                if index <= 0:
                    continue
                p = exposure[1]["Position"][missing & (ids == index)]
                evidence[int(index)] = p[:: max(1, (len(p) + 127) // 128)].tolist()
            p = anchor[1]["Position"][missing]
            evidence[int(rule["index"])] = p[:: max(1, (len(p) + 127) // 128)].tolist()
            issues["occlusion"]["world"] = evidence
        if not both.any():
            veto.append("missing")
        if rule.get("texture") and not metrics["uv_samples"]:
            veto.append("no_uv")
        error = 0.0
        if "under" in rule:
            cover = rule["under"]
            area = rule.get("max_island", tile**2)
            remaining = np.zeros_like(support)
            islands = _windows(
                ids,
                rule["index"],
                cover,
                area,
                crop,
                exposure[1]["Position"],
                covered=remaining,
            )
            metrics["windows"] = islands
            count = sum(o["pixels"] for o in islands)
            error += float(np.log1p(count / tile))
            if anchor is not exposure and np.any(
                repaired & ~remaining & (ids != cover)
            ):
                # An island merged into the silhouette, exceeded the area
                # threshold, or disappeared behind the wrong object.
                veto.append("unverified_cover")
            if anchor is not exposure and count:
                if count > sum(o["pixels"] for o in previous) or any(
                    not any(_overlap(o["box"], p["box"]) for p in previous)
                    for o in islands
                ):
                    veto.append("new_window")
        for name, (lo, hi) in rule.get("targets", {}).items():
            if name not in {"spec_share", "luma", "detail"} or not 0 <= lo <= hi <= 1:
                raise ValueError(f"Invalid target for {name}")
            if pixels:
                v = metrics[name]
                error += max(lo - v, 0.0, v - hi) / max(0.01, (hi + lo) * 0.5)
        output[key] = dict(metrics=metrics, issues=issues, veto=veto, cost=0.05 + error)
    return output


def _overlap(a, b):
    return all(a[i] < b[i + 2] and b[i] < a[i + 2] for i in (0, 1))


def occluding_layers(views):
    """First rollback proposal for each blocked region. Recheck all cameras."""
    layers = set()
    for observations in views.values():
        for region in observations.values():
            if "occlusion" in region["veto"]:
                owners = region["issues"]["occlusion"].get("owners", [])
                if owners and owners[0]["index"] > 0:
                    layers.add(owners[0]["index"])
    return sorted(layers)


def propose_response(views, regions):
    """One bounded material proposal shared by every camera, never per-shot grading."""
    if not views or any(set(obs) != set(regions) for obs in views.values()):
        raise ValueError("Incomplete measurements")
    changes = {}
    for key, rule in regions.items():
        gains = {}
        for metric, param, exponent in (
            ("luma", "diffuse", 2.0),
            ("spec_share", "gloss", 1.6),
        ):
            if metric not in rule.get("targets", {}):
                continue
            lo, hi = rule["targets"][metric]
            values = [obs[key]["metrics"][metric] for obs in views.values()]
            center = float(np.median(values))
            if not lo <= center <= hi and center > 1.0e-5:
                gains[param] = float(
                    np.clip((((lo + hi) * 0.5) / center) ** exponent, 0.45, 1.65)
                )
        if gains:
            changes[key] = gains
    return changes


def review_take(takes, regions, *, tile=64, **thresholds):
    """Stream one camera at a time. Takes map to {view: (png, exr)}.

    First take supplies fixed anchors. Per-view region masks are optional.
    """
    if not takes:
        raise ValueError("Missing baseline")
    control = next(iter(takes))
    cameras = takes[control].keys()
    if not cameras or any(t.keys() != cameras for t in takes.values()):
        raise ValueError("Missing camera")
    reports = {k: {} for k in takes}
    for view in cameras:
        anchor = read_final(*takes[control][view])
        specs = {
            k: dict(v, mask=v["mask"][view]) if isinstance(v.get("mask"), dict) else v
            for k, v in regions.items()
        }
        for name, files in takes.items():
            exposure = anchor if name == control else read_final(*files[view])
            reports[name][view] = review_frame(
                exposure, specs, anchor=anchor, tile=tile
            )
            del exposure
    winner, gate = choose_final(reports, **thresholds)
    return dict(
        winner=winner,
        occluders={k: occluding_layers(obs) for k, obs in reports.items()},
        gate=gate,
        reports=reports,
        proposal=propose_response(reports[winner], regions),
    )


def choose_final(reviews, **thresholds):
    """Veto local failures first, then apply the shared multi-view render gate."""
    scores, blocked = {}, {}
    for name, views in reviews.items():
        scores[name] = {
            k: {r: v["cost"] for r, v in obs.items()} for k, obs in views.items()
        }
        blocked[name] = [
            [k, r, reason]
            for k, obs in views.items()
            for r, v in obs.items()
            for reason in v["veto"]
        ]
    _, report = choose_render(scores, **thresholds)
    if blocked[next(iter(scores))]:
        raise ValueError("Baseline lacks required support")
    winner, _ = choose_render(
        {k: v for k, v in scores.items() if not blocked[k]}, **thresholds
    )
    for k in report:
        report[k]["veto"] = blocked[k]
    return winner, report


def rendered_errors(reference, candidate, masks):
    """Fixed multiscale contrasts and gradients, with a weak luminance term.
    Returns a diagnostic, not an identity probability. Inputs grayscale uint8.
    """
    import cv2 as cv

    if candidate.shape != reference.shape:
        raise ValueError("render size changed")
    a, b = map(_contrast, (reference, candidate))
    delta = []
    for sigma in (1.0, 3.0, 6.0):
        u, v = (cv.GaussianBlur(im, (0, 0), sigma) for im in (a, b))
        delta.append(np.abs(u - v))
        dy, dx = np.gradient(u - v)
        delta.append(np.hypot(dx, dy) * sigma)
    error = (
        np.mean(delta, axis=0)
        + 0.18 * np.abs(reference.astype(float) - candidate) / 255
    )
    result = {}
    for name, mask in masks.items():
        w = np.asarray(mask, float)
        if (
            w.shape != error.shape
            or not np.isfinite(w).all()
            or w.min() < 0
            or not w.any()
        ):
            raise ValueError("invalid image support")
        result[name] = float(np.average(error, weights=w))
    if not result:
        raise ValueError("empty image support")
    return result


def choose_render(scores, *, max_increase=0.03, min_gain=0.001):
    """First candidate is the baseline. All views and regions must be present.
    Average within view first. Per-region regressions above tolerance veto a proposal.
    """
    if (
        not scores
        or min(max_increase, min_gain) < 0
        or not np.isfinite([max_increase, min_gain]).all()
    ):
        raise ValueError("invalid selection thresholds")
    base = next(iter(scores))
    control = scores[base]
    if not control or not all(control.values()):
        raise ValueError("no observations")
    winner = base
    best = 0.0
    report = {}
    for name, views in scores.items():
        if views.keys() != control.keys():
            raise ValueError("missing camera")
        reasons = []
        gains = []
        for k, values in views.items():
            if values.keys() != control[k].keys():
                raise ValueError("missing region")
            relative = []
            for region, x in values.items():
                if not np.isfinite(x) or x < 0:
                    raise ValueError("invalid image error")
                change = (x - control[k][region]) / max(1e-8, control[k][region])
                if change > max_increase:
                    reasons.append([k, region])
                relative.append(-change)
            gains.append(np.mean(relative))
        gain = float(np.mean(gains))
        report[name] = dict(gain=gain, regressions=reasons)
        if not reasons and gain >= min_gain and gain > best:
            winner = name
            best = gain
    return winner, report
