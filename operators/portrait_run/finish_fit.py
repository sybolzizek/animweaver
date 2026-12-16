"""Resume from a geometry-only solve in a fresh directory, without refitting."""

import argparse
import os
import subprocess
import json
from pathlib import Path
import sys
import shutil
from functools import lru_cache
from types import SimpleNamespace
import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))


def optics_from_trace(before, fitted, trace, template):
    from operators.surface_edit.optical_warp import warp_optics
    from operators.portrait_run.eye_pass import lid_ids

    caps, centers, coords, rings = [], [], [], []
    for sign, start in [(1, 3931), (-1, 4477)]:
        info = trace["eyes"][str(sign)]
        c = np.asarray(info["controls"])
        sphere = before[start : start + 546]
        center = (sphere.max(0) + sphere.min(0)) / 2
        radius = info["radius"]

        def transform(x):
            return warp_optics(x, center, [0, 0, 1], radius, c)

        np.testing.assert_allclose(
            transform(sphere), fitted[start : start + 546], atol=1e-6, rtol=0
        )
        r, t = np.meshgrid(
            np.linspace(0.0001, 6.55, 20), np.arange(64) * 2 * np.pi / 64, indexing="ij"
        )
        cap = np.stack(
            (
                r * np.cos(t),
                r * np.sin(t),
                np.sqrt(radius**2 - r * r) + 0.12 + 0.68 * (1 - (r / 6.55) ** 2) ** 2,
            ),
            -1,
        )
        caps.append(transform(cap.reshape(-1, 3) + center))
        centers.append(center + c[:3])
        coords.append(sphere - center)
        rings.append(np.concatenate(lid_ids(template, sign)))
    return dict(
        eye_caps=np.array(caps),
        eye_centers=np.array(centers),
        eye_coords=np.vstack(coords),
        lid_rings=np.array(rings),
    )


def prepare(
    src, d, lab, groom, wardrobe, *, swept=False, stage_feedback=False, precision=False
):
    sys.path[:0] = [str(lab), str(lab.parent / ".freeform-deps")]
    import atlas
    import fit
    import multiview
    from oral import oral
    from operators.portrait_run.articulation import controls
    from operators.portrait_run.bake import iris_tone, project
    from operators.portrait_run.surface_pass import parse_views

    multiview.raw_detect = atlas.raw_detect = lru_cache(None)(multiview.raw_detect)
    meta = json.loads((src / "timing.json").read_text(encoding="utf8"))
    if not meta["complete"] or not meta["profile"]:
        raise ValueError("Complete three-view mesh required")
    sheet = Path(meta["input"])
    with Image.open(sheet) as im:
        w, h = ImageOps.exif_transpose(im).size
    refs = [(sheet, (round(j * w / 3), 0, round((j + 1) * w / 3), h)) for j in range(3)]
    trace = json.loads((src / "solve-trace.json").read_text(encoding="utf8"))
    z = np.load(src / "mesh.npz")
    np.testing.assert_array_equal(z["faces"], fit.F)
    v = z["vertices"]
    optics = optics_from_trace(np.load(src / "stages.npz")["detailed"], v, trace, fit.V)
    d.mkdir(exist_ok=False, parents=True)
    shutil.copyfile(src / "mesh.npz", d / "mesh.npz")
    for file in ("attribution.md", "Callable-LICENSE.txt"):
        shutil.copyfile(lab / file, d / file)
    np.savez(d / "oral.npz", **oral(v), **optics, names=[], angles=[])
    np.savez(d / "controls.npz", **controls(v, z["beta"], optics))
    detected = [multiview.raw_detect(*ref, True) for ref in refs]
    parsed = parse_views([a for a, _ in detected])
    views, coverage = project(
        d, refs, v, z["cameras"], SimpleNamespace(cam=z["profile_cam"]), parsed=parsed
    )
    if min(coverage) < 1:
        raise ValueError("Insufficient skin coverage")
    if precision:
        from operators.portrait_run.volume_fit import prepare as collect

        screen = atlas.view(refs[2], v, "side", z["profile_cam"])[0][:, :2]
        side = np.linalg.lstsq(np.c_[v, np.ones(len(v))], screen, rcond=None)[0]
        collect(d, detected, parsed, [*z["cameras"], side.T])
    np.savez(
        d / "reference.npz",
        xy=detected[0][1][:, :2],
        regions=parsed[0].argmax(2).astype("u1"),
    )
    cfg = dict(
        iris=iris_tone(*detected[0]),
        views=views,
        coverage=coverage,
        lab=str(lab),
        python=sys.executable,
        source=str(src),
        groom_file=str(groom),
        wardrobe=wardrobe,
        swept=swept,
        precision=precision,
        stage_feedback=stage_feedback or precision,
        sheet=str(sheet),
    )
    (d / "input.json").write_text(json.dumps(cfg, indent=2), encoding="utf8")
    if precision:
        subprocess.run(
            [
                os.environ.get("ANIMWEAVER_BLENDER", "blender"),
                "-b",
                "--factory-startup",
                "--disable-autoexec",
                "--python-exit-code",
                "1",
                "-P",
                str(HERE / "refine_domain.py"),
                "--",
                str(d),
            ],
            check=True,
        )
        subprocess.run(
            [sys.executable, str(HERE / "relief_pass.py"), str(d)], check=True
        )
    print("Prepared", d, coverage)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("groom", type=Path)
    p.add_argument("--swept", action="store_true")
    p.add_argument("--precision", action="store_true")
    p.add_argument("--stage-feedback", action="store_true")
    p.add_argument(
        "--lab", type=Path, default=HERE.parents[3] / "experiments/flame-lab"
    )
    p.add_argument("--wardrobe", choices=["scarf", "silk"], required=True)
    a = p.parse_args()
    if not a.groom.is_file():
        p.error("Missing native groom")
    prepare(
        a.source.resolve(),
        a.out.resolve(),
        a.lab.resolve(),
        a.groom.resolve(),
        a.wardrobe,
        swept=a.swept,
        precision=a.precision,
        stage_feedback=a.stage_feedback,
    )
