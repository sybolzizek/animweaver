"""Map the paired scapulae, soft tissue and tendon excursions to a new neutral skin."""

from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from .tissue_transfer import atlas_parts, transplant, attachment_keys, diffuse
from .mh_core import read_core
from .muscle_volume import muscle_envelope, section_response
from .worn_surface import normals
from .soft_motion import smooth


def muscle_shape(points, normal, edges, parts, profile):
    """Per-substring height (metres), belly peak and taper. Axis increases toward the upper or lateral end."""
    fields = {}
    matched = set()
    for name, v, keys, w, tendon in parts:
        matches = [k for k in profile if k.lower() in name.lower()]
        if not matches:
            continue
        key = max(matches, key=len)
        matched.add(key)
        offset, peak, power = profile[key]
        if not np.isfinite([offset, peak, power]).all() or not (
            0 < peak < 1 and power > 0
        ):
            raise ValueError("Invalid belly profile")
        q = v - v.mean(0)
        axis = np.linalg.eigh(q.T @ q)[1][:, -1]
        dominant = np.argmax(abs(axis))
        axis *= np.sign(axis[dominant]) * (
            np.sign(v[:, 0].mean()) if dominant == 0 else 1.0
        )
        x = q @ axis
        t = (x - x.min()) / np.ptp(x)
        # Normalize each side of the peak separately before applying tendon falloff.
        u = np.where(t <= peak, t / peak, (1 - t) / (1 - peak))
        strength = np.sin(np.pi / 2 * u) ** power * (1 - 0.9 * tendon)
        radial, _, _ = section_response(
            v, w, np.tile(np.eye(4), (1, len(keys), 1, 1)), axis=axis
        )
        side = smooth(0.0, 0.035, points[:, 0] * np.sign(v[:, 0].mean()))
        # Use the same support and outward test as the moving envelope.
        dist, ix = cKDTree(v).query(points)
        mask = side * strength[ix] * smooth(0.05, 0.015, dist)
        fields[name] = v, radial, [0.0], offset, mask
    if not fields or set(profile) != matched:
        raise ValueError(f"Unmatched muscle groups: {set(profile) - matched}")
    rest, _ = muscle_envelope(points, normal, edges, fields, smoothing=4)
    return diffuse(rest[None], edges, 3)[0]


def prepare(neutral, atlas, core, targets, output, *, profile=None):
    """Register once per morphology. Neutral is a posed-cage snapshot from tissue_rig.sample."""
    with np.load(neutral) as data:
        p = data["skin"][0].astype(float)
        edges, tri = data["edges"], data["tri"]
        names = list(data["names"]) + ["scapula.L", "scapula.R"]
    src, faces, _, weights = read_core(core, targets)
    if src.shape != p.shape or not np.array_equal(
        np.unique(
            np.sort(
                np.concatenate([np.column_stack([f, np.roll(f, 1)]) for f in faces]), 1
            ),
            axis=0,
        ),
        np.unique(np.sort(edges, 1), axis=0),
    ):
        raise ValueError("Incompatible atlas skin topology")
    fit = transplant(src, p, edges)
    from .tissue_transfer import UPPER, LOWER

    groups = UPPER + LOWER if profile else UPPER
    parts = [
        (name, fit(v), keys, w, t) for name, v, keys, w, t in atlas_parts(atlas, groups)
    ]
    shape = (
        muscle_shape(p, normals(p, tri), edges, parts, profile)
        if profile
        else np.zeros_like(p)
    )
    ribs = sum(
        w for k, w in weights.items() if k.startswith(("spine", "clavicle", "shoulder"))
    )
    normal = normals(p, tri)
    out = dict(neutral=p, shape=shape, edges=edges)
    for name, v, _, _, _ in atlas_parts(atlas, ("scapula.",), kind_filter="bone"):
        v = fit(v)
        side = name[-1].upper()
        center = v.mean(0)
        anchor = v[v[:, 2] < np.quantile(v[:, 2], 0.07)].mean(0)
        dist, _ = cKDTree(v).query(p)
        support = (
            smooth(0.064, 0.008, dist)
            * smooth(-0.1, 0.67, normal[:, 1])
            * np.clip(ribs, 0, 1)
        )
        support = diffuse(support[None, :, None], edges, 4)[0, :, 0] * np.clip(
            ribs, 0, 1
        )
        out[side + "_blade"] = np.array([center, anchor])
        out[side + "_weight"] = support
        # Section-end moments are sufficient to estimate muscle excursion during pose search.
        rows = []
        palette = [
            "spine01",
            "shoulder01." + side,
            "scapula." + side,
            "upperarm01." + side,
        ]
        for label, points, keys, w, _ in parts:
            if not label.endswith("." + side.lower()) or not any(
                s in label.lower()
                for s in (
                    "pectoralis major",
                    "deltoid",
                    "latissimus dorsi",
                    "serratus anterior",
                    "trapezius",
                )
            ):
                continue
            keys = attachment_keys(label, keys, names)
            q = points - points.mean(0)
            axis = np.linalg.eigh(q.T @ q)[1][:, -1]
            u = q @ axis
            t = (u - u.min()) / np.ptp(u)
            basis = np.exp(-0.5 * ((t - np.array([[0.0], [1.0]])) / 0.075) ** 2)
            basis /= basis.sum(1, keepdims=True)
            mapped = np.zeros((len(w), len(palette)))
            for i, k in enumerate(keys):
                mapped[:, palette.index(k) if k in palette else 0] += w[:, i]
            rows.append(
                np.einsum(
                    "an,nb,nj->abj",
                    basis,
                    mapped,
                    np.c_[points, np.ones(len(points))],
                    optimize=True,
                )
            )
        out[side + "_tendons"] = np.stack(rows)
    if not all(k + "_blade" in out for k in "LR"):
        raise ValueError("Paired scapula meshes required")
    np.savez_compressed(Path(output), **out)
