"""Read-only comparison of paired fits on their old cameras. No refitting."""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy import sparse as sp

if __package__:
    from .profile_rays import outer_crossings
    from .surface_pass import parse_views
    from .semantic_support import face_probability
else:
    from profile_rays import outer_crossings
    from surface_pass import parse_views
    from semantic_support import face_probability


def drift(p, q, f):
    """Largest displacement and largest displacement relative to a one-ring mean."""
    edges = np.vstack([f[:, [i, (i + 1) % 3]] for i in range(3)])
    g = sp.csr_matrix((np.ones(len(edges)), edges.T), shape=(len(p), len(p)))
    g = g + g.T
    v = q - p
    local = v - (g @ v) / np.maximum(1, g.sum(1).A1[:, None])
    return dict(
        peak_mm=float(np.linalg.norm(v, axis=1).max()),
        local_peak_mm=float(np.linalg.norm(local, axis=1).max()),
    )


def side_errors(stages, faces, m, rgb, labels):
    """Visible foreground error in raw side-view pixels on identical rows."""
    h, w = rgb.shape[:2]
    bg = np.median(rgb[:, : max(4, w // 24)], axis=1)
    fg = np.linalg.norm(rgb.astype(float) - bg[:, None], axis=2) > 32
    run = np.logical_and.reduce([fg[:, i : i + w - 5] for i in range(6)])
    x = run.argmax(1)
    y = np.arange(h)
    support = face_probability(labels)
    visible = (x > 5) & (support[y, x + 5] > 0.6) & (support[y, x + 3] > 0.5)
    nose = labels[y, x + 5, 2] > 0.5
    edges = np.unique(
        np.sort(np.vstack([faces[:, :2], faces[:, 1:], faces[:, [2, 0]]]), axis=1),
        axis=0,
    )
    scores = []
    for v in stages:
        xy = (v @ m[:, :3].T + m[:, 3]) * [-1, 1]
        err = np.full(h, np.nan)
        for part in np.array_split(y, max(1, h // 64)):
            i, _, _, d = outer_crossings(xy, edges, part)
            err[part[i]] = abs(-d - x[part[i]])
        scores.append(err)
    scores = np.array(scores)
    visible &= np.isfinite(scores).all(0)

    def report(mask):
        return dict(
            rows=int(mask.sum()),
            mae_px=scores[:, mask].mean(1).tolist() if mask.any() else None,
        )

    return dict(
        face=report(visible),
        nose=report(visible & nose),
        outside_nose=report(visible & ~nose),
    )


def view_errors(stages, faces, cam, labels, sample):
    from operators.surface_edit.observations import observe
    from operators.surface_edit.semantic_render import label_spans

    region = labels.argmax(2)
    eye = np.isin(region, [4, 5])
    lip = label_spans(region, [10, 11, 12])
    scores = []
    for v in stages:
        hits = observe(v, faces, np.vstack((cam, [0, 0, 0, 1])), region.shape)
        visible = (hits.project(np.arange(len(v)) >= 3931) > 0.5) & np.isin(
            region, [1, 2, 4, 5, 6, 7, 10, 11, 12]
        )
        metrics = dict(
            eye_iou=float((visible & eye).sum() / (visible | eye).sum())
            if eye.any()
            else None,
            visible_globe_px=int(visible.sum()),
        )
        if len(lip):
            corners = sample(v)[[61, 291]] @ cam[:, :3].T + cam[:, 3]
            metrics["mouth_span_px"] = float(np.ptp(corners[:, 0]))
            metrics["corner_x_mae_px"] = float(
                np.mean(abs(np.sort(corners[:, 0]) - lip[[0, -1], 0]))
            )
        scores.append(metrics)
    return dict(
        eye_reference_px=int(eye.sum()),
        lip_span_px=int(np.ptp(lip[:, 0])) if len(lip) else None,
        runs=scores,
    )


def audit(d, lab):
    import sys

    sys.path.insert(0, str(lab))
    from fit import sample
    from PIL import Image, ImageOps

    meta = json.loads((d / "measurements.json").read_text(encoding="utf8"))
    if not meta["previous"]:
        raise ValueError("Requires a paired --previous audit")
    with np.load(d / "geometry.npz") as z:
        stages = z["stages"][1:]
        cams = z["cameras"]
        m = cams[2]
        sizes = z["sizes"]
        f = z["faces"]
        full = f
        f = f[f.max(1) < 3931]
    if m[0, 2] >= 0:
        raise ValueError("Expected left-facing profile")
    with Image.open(meta["sheet"]) as img:
        im = ImageOps.exif_transpose(img).convert("RGB")
        images = [
            np.asarray(
                im.crop(
                    (
                        round(im.width * i / 3),
                        0,
                        round(im.width * (i + 1) / 3),
                        im.height,
                    )
                ).resize(tuple(size), Image.Resampling.LANCZOS)
            )
            for i, size in enumerate(sizes)
        ]
    labels = parse_views(images)
    out = dict(
        order=["previous", "current"],
        side=side_errors(stages, f, m, images[2], labels[2]),
        front=view_errors(stages, full, cams[0], labels[0], sample),
        oblique=view_errors(stages, full, cams[1], labels[1], sample),
        runs=[],
    )
    for i, src in enumerate([Path(meta["previous"]).parent, d.parent]):
        with np.load(src / "mesh.npz") as mesh:
            np.testing.assert_array_equal(mesh["vertices"], stages[i])
            p = mesh["initial"][:3931]
            if i == 0:
                initial = p.copy()
            else:
                np.testing.assert_allclose(initial, p, rtol=0, atol=1e-6)
        with np.load(src / "stages.npz") as steps:
            out["runs"].append(
                dict(
                    sparse=drift(p, steps["sparse"][:3931], f),
                    final=drift(p, stages[i][:3931], f),
                )
            )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audits", type=Path, nargs="+")
    parser.add_argument(
        "--lab",
        type=Path,
        default=Path(__file__).resolve().parents[4] / "experiments/flame-lab",
    )
    args = parser.parse_args()
    print(
        json.dumps({str(path): audit(path, args.lab) for path in args.audits}, indent=2)
    )
