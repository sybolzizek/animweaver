"""Visible edge constraints along arbitrary parallel rays in a profile camera."""

import numpy as np
from scipy import sparse as sp
from scipy.ndimage import gaussian_filter1d
from operators.surface_edit.profile_features import ProfileFeatures, profile_rows


def calibrate_profile(profile, rgb, landmarks, probability=None):
    """Share the atlas nose origin with the initial fit and discard non-skin rays.

    Profile's legacy outermost scan can be a lapel, neighbour or stray lock.
    Never extrapolate across such a gap in the initial camera solve.
    """
    if landmarks[1, 0] > landmarks[152, 0]:
        rgb = rgb[:, ::-1]
        if probability is not None:
            probability = probability[:, ::-1]
    mid = landmarks[[468, 473], 1].mean()
    scale = 108.0 / (landmarks[152, 1] - mid)
    bg = np.median(rgb[:, : max(4, rgb.shape[1] // 24)], axis=1)
    mask = np.linalg.norm(rgb.astype(float) - bg[:, None, :], axis=2) > 32
    runs = np.logical_and.reduce([mask[:, i : i + rgb.shape[1] - 5] for i in range(6)])
    x = runs.argmax(1)
    rows = np.arange(len(x))
    h = 22 + (mid - rows) * scale
    near = (x > 5) & (abs(rows - landmarks[1, 1]) < 18)
    if not near.any():
        raise ValueError("No visible profile nose origin")
    tip = int(x[near].min())
    valid = (x > 5) & (h > -83) & (h < 70)
    if not valid.any():
        raise ValueError("No profile samples")
    outer = int(x[valid].min())
    depth = 75.0 + (tip - x) * scale
    valid &= (depth > 9) & (depth < 82)
    if probability is not None:
        inside = [
            probability[
                rows, np.minimum(x + max(1, round(d / scale)), rgb.shape[1] - 1)
            ]
            for d in (2, 4, 6)
        ]
        valid &= np.median(inside, axis=0) > 0.45
    grid = profile.y.copy()
    y = mid + (22 - grid) / scale
    ok = np.interp(y, rows, valid.astype(float), left=0, right=0) > 0.99
    if ok.sum() < 36 or np.ptp(grid[ok]) < 86:
        raise ValueError("Not enough independent profile rows")
    profile.y = grid[ok]
    profile.depth = np.interp(y[ok], rows, depth)
    return dict(
        origin_px=tip, previous_outer_px=outer, kept=int(ok.sum()), total=len(ok)
    )


def outer_crossings(points, edges, levels):
    """Intersect projected edges with scan lines and keep the nearest hit."""
    a, b = points[edges].transpose(1, 0, 2)
    i, j = np.where((a[:, 1, None] > levels) != (b[:, 1, None] > levels))
    t = (levels[j] - a[i, 1]) / (b[i, 1] - a[i, 1])
    depth = a[i, 0] + t * (b[i, 0] - a[i, 0])
    first = np.lexsort((-depth, j))
    rows, start = np.unique(j[first], return_index=True)
    take = first[start]
    return rows, edges[i[take]], t[take], depth[take]


def profile_trace(rgb, landmarks, *, probability=None):
    """Construct an ordered outline in the initial Profile camera coordinates."""
    import cv2

    if landmarks[1, 0] > landmarks[152, 0]:
        rgb = rgb[:, ::-1]
        if probability is not None:
            probability = probability[:, ::-1]
    mid = landmarks[[468, 473], 1].mean()
    scale = 108.0 / (landmarks[152, 1] - mid)
    bg = np.median(rgb[:, : max(4, rgb.shape[1] // 24)], axis=1)
    mask = np.linalg.norm(rgb.astype(float) - bg[:, None, :], axis=2) > 32
    ok = np.logical_and.reduce([mask[:, i : i + rgb.shape[1] - 5] for i in range(6)])
    x = ok.argmax(1)
    y = 22 + (mid - np.arange(len(x))) * scale
    valid = (x > 5) & (y > -83) & (y < 70)
    if not valid.any():
        raise ValueError("No visible profile")
    tip = x[valid].min()
    outlines = cv2.findContours(
        mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )[0]
    poly = max(outlines, key=cv2.contourArea)[:, 0, :].astype(float)
    if probability is None:
        return np.c_[75 + (tip - poly[:, 0]) * scale, 22 + (mid - poly[:, 1]) * scale]
    # Same origin as the side projection used by the dense pass and audit.
    around = (x > 5) & (abs(np.arange(len(x)) - landmarks[1, 1]) < 18)
    if not around.any():
        raise ValueError("Missing side projection origin")
    tip = x[around].min()
    from scipy.ndimage import map_coordinates

    def support(points, inward):
        def read(distance):
            d, h = (points + distance * inward).T
            return map_coordinates(
                probability,
                [mid + (22 - h) / scale, tip + (75 - d) / scale],
                order=1,
                mode="constant",
            )

        # Interior samples avoid the mixed background pixel at the contour.
        return np.clip((np.minimum(read(2.0), read(4.0)) - 0.2) / 0.6, 0, 1)

    return np.c_[
        75 + (tip - poly[:, 0]) * scale, 22 + (mid - poly[:, 1]) * scale
    ], support


class ProfileRays:
    def __init__(self, contour, camera, faces, *, support=None, features=False):
        a, s, u, w = camera
        c, t = np.cos(a), np.sin(a)
        self.R = np.exp(s) * np.array([[0, -t, c], [0, c, t]])
        self.offset = np.array([u, w])
        self.edges = np.unique(
            np.sort(np.vstack([faces[:, :2], faces[:, 1:], faces[:, [2, 0]]]), axis=1),
            axis=0,
        )
        self.vertices = np.unique(faces)
        self.scans = []
        self.support = []
        self.features = features
        self.counts = {}
        border = np.c_[np.arange(len(contour)), np.roll(np.arange(len(contour)), -1)]
        for angle, levels, weight in [
            (0.0, np.arange(-66.0, 69.0, 1.65), 0.85),
            (np.pi / 4, np.arange(-102.0, -8.0, 1.15), 2.8),
        ]:
            basis = np.array(
                [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
            )
            ids, _, _, depth = outer_crossings(contour @ basis.T, border, levels)
            if len(ids) < 10:
                continue
            # Keep the measured part only. Never bridge large occluded gaps.
            for segment in np.split(
                np.arange(len(ids)), np.where(np.diff(ids) > 1)[0] + 1
            ):
                if len(segment) < 10:
                    continue
                sample = levels[ids[segment]]
                values = gaussian_filter1d(depth[segment], 1.35)
                slope = np.gradient(values, sample)
                self.support.append(
                    None
                    if support is None
                    else support(np.c_[values, sample] @ basis, -basis[0])
                )
                self.scans.append(
                    (basis @ self.R, basis @ self.offset, sample, values, slope, weight)
                )

    def system(self, p, q):
        """Reacquire visible edges each iteration. Solve normal offsets from rest."""
        rows = []
        targets = []
        weights = []
        self.counts = dict(unsupported=0, scanned=0, curvature=0, extrema=0)
        for (R, offset, levels, trace, slope, strength), trust in zip(
            self.scans, self.support
        ):
            ix, ij, t, d = outer_crossings(q @ R.T + offset, self.edges, levels)
            n = 1.0 / np.hypot(1, slope[ix])
            normal = (R[0] - slope[ix, None] * R[1]) * n[:, None]
            residual = (trace[ix] - d) * n
            # Robust weighting for silhouette mismatches and partial occlusion.
            conf = np.minimum(1.0, 6.0 / np.maximum(0.01, np.abs(residual)))
            conf *= np.clip((23.0 - np.abs(residual)) / 6.0, 0, 1)
            self.counts["scanned"] += len(ix)
            if trust is not None:
                self.counts["unsupported"] += int((trust[ix] < 0.5).sum())
                conf *= trust[ix]
            if self.features:
                # Large gaps on the tangent silhouette are ambiguous. Avoid
                # snapping whichever single edge is currently most exposed.
                conf *= 1 / (1 + (residual / 5.0) ** 2)
            b = np.c_[1 - t, t]
            cols = (ij[:, :, None] * 3 + np.arange(3)).ravel()
            J = sp.csr_matrix(
                (
                    (b[:, :, None] * normal[:, None, :]).ravel(),
                    (np.arange(len(ix)).repeat(6), cols),
                ),
                shape=(len(ix), p.size),
            )
            rows.append(J)
            targets.append(residual + J @ (q - p).ravel())
            weights.append(strength * conf)
            if self.features:
                use = np.flatnonzero(conf > 0.05)
                if len(use) >= 5:
                    full = np.zeros(len(levels))
                    full[ix] = conf
                    xy = np.c_[trace, levels]
                    dirs = np.tile([1.0, 0.0], (len(xy), 1))
                    heights = sp.diags(1 / n[use]) @ J[use]
                    for H, err, gain, kind in profile_rows(
                        xy,
                        dirs,
                        ix[use],
                        (d - trace[ix])[use],
                        full,
                        ProfileFeatures(span_px=4.0, prominence_px=0.7),
                    ):
                        K = H @ heights
                        rows.append(K)
                        targets.append(K @ (q - p).ravel() - err)
                        weights.append(strength * gain)
                        self.counts[kind] += len(err)
            # A visible edge can switch to a formerly hidden one after an inward
            # step. Support the entire outside sheet without flattening it:
            # project excess in rest space, then taper translation with depth.
            if strength > 1.0:
                verts = self.vertices
                base = p[verts] @ R.T + offset
                near = q[verts] @ R.T + offset
                excess = base[:, 0] - np.interp(base[:, 1], levels, trace)
                live = near[:, 0] - np.interp(near[:, 1], levels, trace)
                use = (
                    (base[:, 1] > levels[0])
                    & (base[:, 1] < levels[-1])
                    & (excess > 0)
                    & (excess < 30)
                )
                who = verts[use]
                g = np.interp(near[use, 1], levels, slope)
                norm = 1.0 / np.hypot(1.0, g)
                direction = (R[0] - g[:, None] * R[1]) * norm[:, None]
                B = sp.csr_matrix(
                    (
                        direction.ravel(),
                        (
                            np.arange(len(who)).repeat(3),
                            (3 * who[:, None] + np.arange(3)).ravel(),
                        ),
                    ),
                    shape=(len(who), p.size),
                )
                rows.append(B)
                targets.append(B @ (q - p).ravel() - live[use] * norm)
                gain = strength * np.clip((live[use] + 0.65) / 1.25, 0.0, 1.0) * 2.0
                if trust is not None:
                    gain *= np.interp(near[use, 1], levels, trust, left=0.0, right=0.0)
                if self.features:
                    gain /= 1 + (live[use] * norm / 5.0) ** 2
                weights.append(gain)
        if not rows:
            raise ValueError("No valid profile rows")
        return (
            sp.vstack(rows, format="csr"),
            np.concatenate(targets),
            np.concatenate(weights),
        )
