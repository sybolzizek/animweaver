"""FLAME-Open rest-relative controls for the fitted mesh in millimetres."""

import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import spsolve

UPPER = [1336, 1331, 1340, 1343, 3855, 1344, 1218, 1216, 1202, 1201]
LOWER = [1355, 1354, 824, 827, 991, 994, 995, 814, 821, 1101, 1108]


def blink(v, faces, side, center, ring=None, radius=13.35, cap=None):
    """Seal the two margins against the current globe; propagate on skin edges."""
    n = 3931
    skin = v[:n]

    def margin(ids):
        if side == 1:
            return np.array(ids)
        return np.argmin(
            np.linalg.norm(skin[:, None] - skin[ids][None] * [-1, 1, 1], axis=2), axis=0
        )

    if ring is not None:
        top, bottom = ring[: len(UPPER)], ring[len(UPPER) :]
    else:
        top, bottom = margin(UPPER), margin(LOWER)
    a, b = skin[top], skin[bottom]
    anchors = np.r_[top, bottom]
    p = skin[anchors]

    # Parameterise both margins by distance along their respective arcs.
    def arc(curve):
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
        return s / s[-1]

    u, w = arc(a), arc(b)
    s = np.r_[u, w]
    target = np.stack(
        [
            0.32 * np.interp(s, u, a[:, i]) + 0.68 * np.interp(s, w, b[:, i])
            for i in range(3)
        ],
        axis=1,
    )
    target[:, 1] += np.where(np.arange(len(p)) < len(a), -0.18, 0.18)
    r2 = np.sum((target[:, :2] - center[:2]) ** 2, axis=1)
    target[:, 2] = np.maximum(
        target[:, 2],
        center[2] + np.sqrt(np.maximum(0.0, radius**2 - r2)) + 0.88 * np.exp(-r2 / 36),
    )
    if cap is not None:
        from scipy.spatial import cKDTree

        dist, index = cKDTree(cap[:, :2]).query(target[:, :2])
        keep = dist < 0.6
        target[keep, 2] = np.maximum(target[keep, 2], cap[index[keep], 2] + 0.32)
    fs = faces[faces.max(1) < n]
    edges = np.vstack((fs[:, :2], fs[:, 1:], fs[:, [2, 0]]))
    G = sp.csr_matrix((np.ones(len(edges)), edges.T), shape=(n, n))
    G = G + G.T
    L = sp.eye(n) - sp.diags(1 / np.maximum(1, G.sum(1).A1)) @ G
    diag = 0.015 + np.minimum(
        5, (np.linalg.norm((skin - center) / [23, 17, 29], axis=1) ** 6) * 0.07
    )
    diag[anchors] += 100.0
    rhs = np.zeros_like(skin)
    rhs[anchors] = 100 * (target - p)
    out = np.zeros_like(v)
    out[:n] = spsolve((L.T @ L + sp.diags(diag)).tocsc(), rhs)
    return out


def controls(v, beta, optics=None):
    import fit
    from model import E, F, J, W

    joints = J @ v
    weights = W.copy()
    # A soft transition to the fixed neck base. Keep eyeballs rigid.
    weights[:3931, 3:] = 0
    weights[:3931, 1] += W[:3931, 3:].sum(1)
    weights[3931:4477] = [0, 0, 0, 1, 0]
    weights[4477:] = [0, 0, 0, 0, 1]
    for i, start in enumerate([3931, 4477]):
        globe = v[start : start + 546]
        joints[3 + i] = (globe.min(0) + globe.max(0)) / 2

    def close(i):
        start = 3931 + i * 546
        radius = float(
            np.max(np.linalg.norm(v[start : start + 546] - joints[3 + i], axis=1))
        )
        return blink(
            v,
            F,
            1 if i == 0 else -1,
            joints[3 + i],
            optics["lid_rings"][i],
            radius + 0.16,
            optics["eye_caps"][i],
        )

    if optics is not None:
        joints[3:5] = optics["eye_centers"]
    weights[:3931, 0] *= np.clip((-v[:3931, 1] - 32) / 52, 0, 1)
    lower = np.clip((-v[:3931, 1] - 128.0) / 35.0, 0, 1)
    weights[:3931] *= 1.0 - lower[:, None]
    weights[:3931, 0] += lower
    weights /= weights.sum(1, keepdims=True)
    smile = fit.actions(beta)["smile"][0] @ E.reshape(len(E), -1)
    smile = smile.reshape(v.shape)
    smile[3931:] = 0.0
    return dict(
        joints=joints,
        weights=weights,
        Smile=smile,
        UpperLip=fit.upper_lip(beta),
        Blink_L=close(0) if optics is not None else blink(v, F, 1, joints[3]),
        Blink_R=close(1) if optics is not None else blink(v, F, -1, joints[4]),
        expression=E[:, :3931].astype("f"),
    )
