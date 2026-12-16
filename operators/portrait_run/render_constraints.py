"""Differential constraints on the detailed surface, in each calibrated view."""

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import json
import numpy as np
from scipy import sparse as sp
from operators.surface_edit.graph_fit import local_guard

if __package__:
    from .solve import constrained_step
    from .eye_pass import CURVES
    from .portrait_readout import ratios
else:
    from solve import constrained_step
    from eye_pass import CURVES
    from portrait_readout import ratios

# Pairs are measured in their own face's local image basis. Rows never compare subjects.
SPANS = [
    ("alar", 98, 327, 0),
    ("alar", 97, 326, 0),
    ("alar", 129, 358, 0),
    ("mouth", 61, 291, 0),
    ("mouth", 78, 308, 0),
    ("mouth", 146, 375, 0),
    ("mouth", 185, 409, 0),
    ("vermilion", 0, 17, 1),
    ("vermilion", 37, 84, 1),
    ("vermilion", 267, 314, 1),
    ("chin", 13, 152, 1),
    ("chin", 13, 148, 1),
    ("chin", 13, 377, 1),
    ("jaw", 172, 397, 0),
    ("jaw", 136, 365, 0),
    ("jaw", 150, 379, 0),
    ("jaw", 149, 378, 0),
    ("jaw", 176, 400, 0),
    ("jaw", 148, 377, 0),
    ("cheek", 234, 454, 0),
    ("cheek", 93, 323, 0),
    ("nose", 33, 2, 1),
    ("nose", 263, 2, 1),
    ("philtrum", 2, 13, 1),
    ("brow", 105, 159, 1),
    ("brow", 334, 386, 1),
    ("brow", 107, 133, 1),
    ("brow", 336, 362, 1),
]


def basis(xy):
    v = xy[263] - xy[33]
    length = np.linalg.norm(v)
    if length < 5 or not np.isfinite(length):
        raise ValueError("invalid projected scale")
    return np.array([v, [-v[1], v[0]]]) / length, length


def error(ref, rendered):
    b, k = basis(ref)
    t, q = basis(rendered)
    return (ref - ref[33]) @ b.T - (rendered - rendered[33]) @ t.T * (k / q)


def prior_images(previous, sheet, detect):
    config = json.loads((previous / "input.json").read_text(encoding="utf8"))
    if Path(config["sheet"]).resolve() != sheet.resolve():
        raise ValueError("Feedback images must be from the same sheet")
    return [
        detect(previous / (name + ".png"), None, True)[1][:, :2]
        for name in ("Front", "Oblique")
    ]


def load_layers(folder, detect):
    result = []
    for suffix in ("", "Oblique"):
        paths = [folder / (stage + suffix + ".png") for stage in ("Clay", "Skin")]
        if all(p.is_file() for p in paths):
            result.append([detect(path, None, True)[1][:, :2] for path in paths])
        else:
            result.append(None)
    return result


def partition(clay, skin, full, noise=0.28):
    """Common signed evidence, then two signed appearance increments (mm)."""
    r = np.array([clay, skin, full], float)
    if not np.isfinite(r).all() or noise <= 0:
        raise ValueError("Invalid layer observations")
    common = np.sign(full) * np.maximum(0, np.min(np.sign(full) * r, axis=0))
    spread = np.ptp(r, axis=0)
    reliability = (np.abs(common) + noise) / (np.abs(common) + spread + noise)
    return common, reliability, skin - clay, full - skin


def preserve(
    q, initial, fs, ids, bary, cameras, raw, obs, conf, previous=None, layers=None
):
    p = q[:3931]
    mat = sp.csr_matrix(
        (bary.ravel(), (np.arange(len(ids)).repeat(3), ids.ravel())),
        shape=(len(ids), len(p)),
    )
    corrected = [a.copy() for a in obs]
    rows = []
    values = []
    trace = []
    for j, (m, ref) in enumerate(zip(cameras, raw)):
        basis2, _ = basis(ref)
        scale = np.linalg.norm(m[0, :3])
        uv = mat @ p @ m[:, :3].T + m[:, 3]
        geom = (ref[: len(uv)] - uv) @ basis2.T / scale
        feedback = error(ref, previous[j]) / scale if previous is not None else None
        trust = np.ones(len(ref)) if conf is None else conf[j]
        view_gain = 1.0 if j == 0 else 0.42
        stats = {}
        attribution = []
        stages = (
            [error(ref, img) / scale for img in layers[j]]
            if feedback is not None and layers and layers[j]
            else []
        )
        for group, a, b, k in SPANS:
            weight = view_gain * np.sqrt(trust[a] * trust[b])
            if weight < 0.095:
                continue
            geometric = geom[b, k] - geom[a, k]
            target = geometric
            if feedback is not None:
                residual = feedback[b, k] - feedback[a, k]
                # Reproject the rendered residual as a displacement, not as an
                # absolute location on an unsubdivided mesh.
                target = 0.87 * residual + 0.13 * geometric
                if stages:
                    clay, skin = [a0[b, k] - a0[a, k] for a0 in stages]
                    common, trust_shape, pigment, hair = partition(clay, skin, residual)
                    target = (
                        0.76 * (common + (residual - common) * trust_shape)
                        + 0.24 * geometric
                    )
                    weight *= 0.45 + 0.55 * trust_shape
                    attribution.append(
                        dict(
                            region=group,
                            ids=[a, b],
                            shared_mm=common,
                            skin_step_mm=pigment,
                            hair_step_mm=hair,
                            reliability=trust_shape,
                        )
                    )
                elif layers and layers[0] is not None:
                    # Do not let an unpaired view override the matched controls.
                    weight *= 0.62
            limit = 4.8 if group in ("chin", "jaw", "cheek") else 3.0
            gain = weight * (1.3 if group in ("chin", "jaw", "cheek") else 1.0)
            gain *= min(1, limit * 1.7 / max(abs(target), 1e-6))
            goal = limit * np.tanh(target / limit)
            row = sp.kron(mat[b] - mat[a], basis2[k] @ m[:, :3] / scale, format="csr")
            rows.append(row * gain)
            values.append(goal * gain)
            stats.setdefault(group, []).append(float(goal))
        if feedback is not None:
            for up, dn, k in CURVES.values():
                ii = np.array(up[1:-1])
                jj = np.array(dn[1:-1])
                mismatch = feedback[jj, 1] - feedback[ii, 1]
                if stages:
                    diffs = [h[jj, 1] - h[ii, 1] for h in stages]
                    common, reliability, _, _ = partition(*diffs, mismatch)
                    mismatch = common + reliability * (mismatch - common)
                # Downweight the corners and move the upper margin more than the lower.
                close = np.clip(0.6 * mismatch + 0.4 * np.median(mismatch), -1.65, 1.65)
                close *= np.sin(np.linspace(0, np.pi, len(ii) + 2)[1:-1]) ** 0.6
                close *= np.sqrt(trust[ii] * trust[jj])
                corrected[j][ii] -= 0.77 * close[:, None] * basis2[1] * scale
                corrected[j][jj] += 0.31 * close[:, None] * basis2[1] * scale
                stats["aperture_" + str(k)] = close.tolist()
        trace.append(
            dict(
                goals_mm=stats,
                attribution=attribution,
                reference=ratios(ref),
                previous=ratios(previous[j]) if previous is not None else None,
            )
        )
    if not rows:
        return q, corrected, dict(skipped="no reliable facial spans")
    A = sp.vstack(rows, format="csr")
    E = np.vstack([fs[:, [0, 1]], fs[:, [1, 2]], fs[:, [2, 0]]])
    G = sp.csr_matrix((np.ones(len(E)), E.T), shape=(len(p), len(p)))
    G = G + G.T
    degree = G.sum(1).A1
    L = sp.eye(len(p)) - sp.diags(1 / np.maximum(degree, 1)) @ G
    support = np.sqrt(np.asarray(A.power(2).sum(0)).reshape(-1, 3).sum(1))
    for _ in range(4):
        support = np.maximum(support, 0.78 * ((sp.eye(len(p)) - L) @ support))
    prior = 0.012 / (1 + 12 * support) + 0.09 * (p[:, 1] < -116)
    reg = sp.diags(prior) + 7 * (L.T @ L) + 0.034 * (sp.diags(degree) - G)
    step, n = constrained_step(
        p, fs, A.T @ A + sp.kron(reg, sp.eye(3)), A.T @ np.array(values)
    )
    result = q.copy()
    result[: len(p)], weights = local_guard(
        initial[: len(p)],
        fs,
        p,
        p + step,
        area=0.20,
        stretch=(0.35, 2.5),
        min_normal_dot=0.12,
        repair_steps=2,
        projected_area=False,
    )
    return (
        result,
        corrected,
        dict(
            views=trace,
            rows=len(values),
            repairs=n,
            limited=int((weights < 1).sum()),
            max_mm=float(np.max(np.linalg.norm(result - q, axis=1))),
        ),
    )


def stages(d):
    from landmarks import detect

    reference = np.load(d / "reference.npz")["xy"]
    result = {"reference": ratios(reference)}
    for name in ["Clay", "Skin", "Front"]:
        try:
            result[name] = ratios(detect(d / (name + ".png"), None, True)[1][:, :2])
        except ValueError as exc:
            if name == "Front":
                raise
            result[name] = {"unavailable": str(exc)}
    (d / "stage-feedback.json").write_text(
        json.dumps(result, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    import sys

    sys.path.append(
        str(Path(__file__).resolve().parents[4] / "experiments/portrait-kit")
    )
    stages(Path(sys.argv[1]))
