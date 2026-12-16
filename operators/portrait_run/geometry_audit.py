"""Read-only neutral mesh audit. Compare vanilla FLAME, fit and refined surface."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAIRS = ((0, 1), (1, 2), (0, 2))


def rigid_residual(p, q):
    """Local Kabsch fit without scaling. Preserve size changes, forbid reflections."""
    a = p - p.mean(0)
    b = q - q.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    return np.linalg.norm(a @ (u @ vt) - b, axis=1)


def local_changes(stages):
    v = stages[0]
    x, y, z = v.T
    skin = np.arange(len(v)) < 3931

    def patch(center, r):
        return skin & (np.linalg.norm(v - center, axis=1) <= r)

    masks = {
        "nose_tip_r10": patch(v[z.argmax()], 10),
        "nose": skin & (abs(x) < 15) & (y > -30) & (y < 4) & (z > 54),
        "lips": skin & (abs(x) < 29) & (abs(y - v[3531, 1]) < 11) & (z > 39),
        "chin": skin & (abs(x) < 27) & (y < -56) & (y > -90) & (z > 8),
    }
    for side in (-1, 1):
        masks[f"eye_{side}"] = (~skin) & (x * side > 0)
        masks[f"lids_{side}"] = (
            skin & (abs(x - 32 * side) < 17) & (abs(y - 22) < 9) & (z > 24)
        )
        masks[f"cheek_{side}"] = (
            skin & (x * side > 28) & (x * side < 55) & (z > 8) & (y < 12) & (y > -28)
        )
    rows = {}
    for name, mask in masks.items():
        rows[name] = []
        for i, j in PAIRS:
            a, b = stages[i, mask], stages[j, mask]
            diff = rigid_residual(a, b)
            rows[name].append(
                dict(
                    n=len(a),
                    shift=(b - a).mean(0).tolist(),
                    median_mm=float(np.median(np.linalg.norm(b - a, axis=1))),
                    residual_mm=float(np.median(diff)),
                    p95_residual_mm=float(np.percentile(diff, 95)),
                )
            )
    return rows


def measures(stages, masks):
    diffs = np.stack([stages[j] - stages[i] for i, j in PAIRS])
    lengths = np.linalg.norm(diffs, axis=-1)
    report = {}
    for name, mask in masks.items():
        if not mask.any():
            continue
        report[name] = dict(n=int(mask.sum()), stages=[])
        for delta, dist in zip(diffs, lengths):
            x = dist[mask]
            report[name]["stages"].append(
                dict(
                    median=float(np.median(x)),
                    p95=float(np.percentile(x, 95)),
                    max=float(np.max(x)),
                    above_one=float(np.mean(x > 1)),
                    median_abs_xyz=np.median(abs(delta[mask]), axis=0).tolist(),
                )
            )
    return lengths, report


def prepare(source, d, lab, previous=None):
    sys.path.insert(0, str(lab))
    import atlas
    import fit
    import multiview
    from model import F, V
    from PIL import Image, ImageOps

    meta = json.loads((source / "timing.json").read_text(encoding="utf8"))
    sheet = Path(meta["input"])
    with Image.open(sheet) as im:
        w, h = ImageOps.exif_transpose(im).size
    refs = [(sheet, (round(i * w / 3), 0, round((i + 1) * w / 3), h)) for i in range(3)]
    with np.load(source / "mesh.npz") as z:
        if not np.array_equal(F, z["faces"]) or not meta["profile"]:
            raise ValueError("Expected original topology and fitted profile")
        stages = np.stack([V, z["initial"], z["vertices"]])
        if "profile_cam" in z:
            pc = z["profile_cam"]
            mode = "saved"
        else:
            profile = multiview.Profile(refs[2])
            beta, state, _ = fit.solve([refs[0]], profile=profile)
            check = fit.pose(beta, state[0, :100], state[0, 100])
            if np.max(abs(check - stages[1])) > 0.001:
                raise ValueError("Cannot reproduce legacy profile calibration")
            pc = profile.cam
            mode = "recovered from verified initial fit"
        proj = atlas.view(refs[2], stages[2], "side", pc)[0][:, :2]
        P = np.c_[stages[2], np.ones(len(V))]
        side = np.linalg.lstsq(P, proj, rcond=None)[0].T
        if np.max(abs(P @ side.T - proj)) > 0.001:
            raise ValueError("Expected affine profile projection")
        cameras = np.concatenate([z["cameras"], side[None]])
    sizes = np.array([multiview.raw_detect(*r, True)[0].shape[:2][::-1] for r in refs])
    if previous is not None:
        prev_info = json.loads(
            (previous / "measurements.json").read_text(encoding="utf8")
        )
        if Path(prev_info["sheet"]).resolve() != sheet.resolve():
            raise ValueError("Different reference images")
        with np.load(previous / "geometry.npz") as old:
            for key, expected in [("faces", F), ("sizes", sizes)]:
                np.testing.assert_array_equal(old[key], expected)
            np.testing.assert_allclose(old["stages"][0], V, atol=1e-6, rtol=0)
            stages[1] = old["stages"][2]
            cameras = old["cameras"]
            mode = "all cameras locked to previous audit"
    x, y, depth = V.T
    x = np.abs(x)
    skin = np.arange(len(V)) < 3931
    face = skin & (depth > 8) & (y > -90) & (y < 58) & (x < 65)
    regions = atlas.regions()
    masks = dict(
        face=face,
        skin=skin,
        eyeballs=~skin,
        lids=regions["lids"],
        lips=regions["lips"],
        nose=face & (x < 15) & (y > -30) & (y < 4) & (depth > 54),
        cheek=face & (x > 28) & (x < 55) & (y < 12) & (y > -28),
        chin=face & (x < 27) & (y < -56),
        neck=skin & (y < -92) & (y > -135) & (depth > -10),
    )
    lengths, stats = measures(stages, masks)
    data = dict(
        stages=stages,
        faces=F,
        cameras=cameras,
        sizes=sizes,
        distances=lengths,
        limit=max(1.0, np.ceil(lengths.max())),
    )
    np.savez_compressed(d / "geometry.npz", **data)
    report = dict(
        sheet=str(sheet),
        mesh=str(source / "mesh.npz"),
        units="nominal mm",
        profile=mode,
        previous=str(previous) if previous else None,
        pairs=["template to previous", "previous to current", "template to current"]
        if previous
        else ["template to initial", "initial to final", "template to final"],
        regions=stats,
    )
    (d / "measurements.json").write_text(json.dumps(report, indent=2), encoding="utf8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--previous",
        type=Path,
        help="Previous audit directory. Lock all views to its cameras.",
    )
    p.add_argument(
        "--lab", type=Path, default=HERE.parents[3] / "experiments/flame-lab"
    )
    p.add_argument(
        "--blender", default=os.getenv("ANIMWEAVER_BLENDER") or shutil.which("blender")
    )
    args = p.parse_args()
    if not args.blender:
        p.error("Blender required")
    d = args.out.resolve()
    d.mkdir(parents=True, exist_ok=False)
    prepare(
        args.source.resolve(),
        d,
        args.lab.resolve(),
        args.previous.resolve() if args.previous else None,
    )
    with (d / "clay.log").open("w", encoding="utf8") as log:
        subprocess.run(
            [
                args.blender,
                "-b",
                "--factory-startup",
                "--disable-autoexec",
                "--python-exit-code",
                "1",
                "-P",
                str(HERE / "clay_pass.py"),
                "--",
                str(d),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    from geometry_charts import charts

    charts(d)


if __name__ == "__main__":
    main()
