"""Multi-view portrait authoring. Each invocation owns one fresh output directory."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent.parent
sys.path.insert(0, str(PACKAGE))


def default_lab():
    # Only the source checkout has a sibling experiments directory. Installed
    # packages can be arbitrarily close to a filesystem root.
    return Path(
        os.getenv("ANIMWEAVER_LAB") or PACKAGE.parent.parent / "experiments/flame-lab"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sheet", type=Path, help="Equal columns: front / oblique / left-facing profile"
    )
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--lab",
        type=Path,
        default=default_lab(),
    )
    parser.add_argument(
        "--blender", default=os.getenv("ANIMWEAVER_BLENDER") or shutil.which("blender")
    )
    parser.add_argument("--budget", type=float, default=300.0)
    parser.add_argument(
        "--geometry-only",
        action="store_true",
        help="Finish after the mesh and geometry trace; skip appearance and rigging",
    )
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="Previous integrated solver for comparison",
    )
    parser.add_argument(
        "--require-dense",
        action="store_true",
        help="Fail if geometry/semantic observations cannot contribute",
    )
    parser.add_argument(
        "--feedback-from",
        type=Path,
        help="Same-sheet previous finished portrait, including Front and Oblique",
    )
    args = parser.parse_args()
    if args.baseline and args.feedback_from:
        parser.error("Cannot use final feedback with baseline")
    if (not args.blender and not args.geometry_only) or not 0 < args.budget <= 3600:
        parser.error("Need Blender and a valid budget")
    d = args.out.resolve()
    lab = args.lab.resolve()
    sys.path[:0] = [str(lab), str(lab.parent / ".freeform-deps")]
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    start = time.perf_counter()
    d.mkdir(parents=True, exist_ok=False)
    stats = dict(
        input=str(args.sheet.resolve()),
        seconds={},
        warnings=[],
        budget=args.budget,
        baseline=args.baseline,
        geometry_only=args.geometry_only,
    )

    def mark(stage):
        elapsed = time.perf_counter() - start
        stats["seconds"][stage] = round(elapsed, 3)
        print("AW", stage, round(elapsed, 2), flush=True)
        if elapsed >= args.budget:
            raise TimeoutError(stage)

    try:
        import numpy as np
        from PIL import Image, ImageOps

        with Image.open(args.sheet) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
        w, h = im.size
        if w < 900 or h < 300 or not 0.56 < w / (3 * h) < 1.55:
            raise ValueError("Expected a high resolution three-column sheet")
        refs = [
            (args.sheet.resolve(), (round(i * w / 3), 0, round((i + 1) * w / 3), h))
            for i in range(3)
        ]
        mark("input")
        from functools import lru_cache

        import atlas
        import fit
        import multiview
        from articulation import controls
        from bake import iris_tone, project
        from eye_pass import assembly_fit
        from groom import build
        from hairmap import HairMap
        from operators.surface_edit.graph_fit import local_guard
        from operators.surface_edit.quality import inspect_surface
        from oral import oral
        from profile_rays import ProfileRays, profile_trace, calibrate_profile
        from solve import refine
        from surface_pass import detail, model_paths, parse_views
        from semantic_support import face_probability, fuse

        multiview.raw_detect = atlas.raw_detect = lru_cache(None)(multiview.raw_detect)
        observations = [multiview.raw_detect(*r, True)[1][:, :2] for r in refs[:2]]
        try:
            profile = multiview.Profile(refs[2])
        except (ValueError, IndexError) as error:
            profile = None
            stats["warnings"].append("Profile excluded: " + str(error))
        mark("detection")
        images = [
            multiview.raw_detect(*r, True)[0]
            for r in refs[: 2 + int(profile is not None)]
        ]
        raw = [v.copy() for v in observations]
        parsed = confidence = None
        support = None
        semantic = []
        if not args.baseline and model_paths()[1].is_file():
            parsed = parse_views(images)
            observations, confidence, semantic = zip(
                *(fuse(obs, labels) for obs, labels in zip(observations, parsed))
            )
            mark("semantic")
        if profile is not None and not args.baseline:
            try:
                stats["profile_registration"] = calibrate_profile(
                    profile,
                    *multiview.raw_detect(*refs[2], True),
                    probability=face_probability(parsed[2])
                    if parsed is not None
                    else None,
                )
            except ValueError as error:
                stats["warnings"].append("Profile excluded: " + str(error))
                profile = None
                images = images[:2]
                if parsed is not None:
                    parsed = parsed[:2]
        beta, state, _ = fit.solve([refs[0]], profile=profile)
        initial = fit.pose(beta, state[0, :100], state[0, 100])
        rays = None
        if profile is not None:
            side = multiview.raw_detect(*refs[2], True)
            if parsed is not None:
                trace, support = profile_trace(
                    *side, probability=face_probability(parsed[2], neck=True)
                )
            else:
                trace = profile_trace(*side)
            rays = ProfileRays(
                trace,
                profile.cam,
                fit.F[fit.F.max(1) < 3931],
                support=support,
                features=not args.baseline,
            )
        q, cameras, history = refine(
            initial,
            fit.F,
            fit.ids,
            fit.bary,
            observations,
            3931,
            profile=rays,
            confidence=confidence,
            coherent=not args.baseline,
        )
        stats.update(profile=profile is not None, refinement=history)
        mark("camera_skin")
        fs = fit.F[fit.F.max(1) < 3931]
        sparse = q.copy()
        allcams = list(cameras)
        if profile is not None:
            # Only the side projection is affine in atlas.view. The other
            # atlas projections include a colour-only nonrigid registration.
            projected = atlas.view(refs[2], q, "side", profile.cam)[0][:, :2]
            P = np.c_[q, np.ones(len(q))]
            affine = np.linalg.lstsq(P, projected, rcond=None)[0]
            np.testing.assert_allclose(P @ affine, projected, atol=0.001)
            allcams.append(affine.T)
        dense = {}
        missing = [str(path) for path in model_paths() if not path.is_file()]
        if missing:
            dense["skipped"] = "missing model files: " + str(missing)
        else:
            q[:3931], dense = detail(
                q[:3931].copy(),
                fs,
                allcams,
                images,
                observations,
                fit.ids,
                fit.bary,
                rays,
                parsed=parsed,
                confidence=confidence,
            )
        if "skipped" in dense:
            stats["warnings"].append(dense["skipped"])
        else:
            q[:3931], fraction = local_guard(
                initial[:3931],
                fs,
                sparse[:3931],
                q[:3931],
                area=0.20,
                stretch=(0.35, 2.5),
                min_normal_dot=0.12,
                repair_steps=2,
                projected_area=False,
            )
            dense["limited_vertices"] = int((fraction < 1).sum())
        if args.require_dense and (
            not dense.get("evidence", {}).keys() >= {"depth", "normals", "sections"}
            or not np.any(q != sparse)
        ):
            raise RuntimeError(
                "Dense geometry unavailable: "
                + str(dense.get("skipped", dense.get("sections")))
            )
        mark("dense")
        preservation = {}
        if not args.baseline:
            from render_constraints import preserve, prior_images, load_layers

            previous = (
                prior_images(args.feedback_from, args.sheet, multiview.raw_detect)
                if args.feedback_from
                else None
            )
            q, observations, preservation = preserve(
                q,
                initial,
                fs,
                fit.ids,
                fit.bary,
                cameras,
                raw,
                observations,
                confidence,
                previous,
                layers=load_layers(args.feedback_from, multiview.raw_detect)
                if previous is not None
                else None,
            )
            preservation["feedback_from"] = (
                str(args.feedback_from.resolve()) if args.feedback_from else None
            )
            mark("spans")
        detailed = q.copy()
        q, optics, eyes = assembly_fit(
            q,
            fit.F,
            fit.V,
            cameras,
            observations,
            initial=initial,
            confidence=confidence,
            binocular=not args.baseline,
        )
        check = inspect_surface(initial, q, fit.F, strict=False)
        trace = dict(
            preservation=preservation,
            dense=dense,
            eyes=eyes,
            quality=check,
            stages={},
            semantic=semantic,
            profile=rays.counts if rays else {},
        )
        for name, u, v in [
            ("identity_expression", fit.V, initial),
            ("sparse", initial, sparse),
            ("detail", sparse, detailed),
            ("optics", detailed, q),
        ]:
            dist = np.linalg.norm(v - u, axis=1)
            trace["stages"][name] = dict(
                changed=int((dist > 1e-6).sum()),
                mm_p50_p95_max=np.percentile(dist, [50, 95, 100]).tolist(),
            )
        (d / "solve-trace.json").write_text(
            json.dumps(trace, indent=2, default=lambda x: x.tolist()), encoding="utf8"
        )
        if not check["within_bounds"]:
            raise ValueError(
                "Cumulative deformation exceeds bounds, see solve-trace.json"
            )
        np.savez_compressed(d / "stages.npz", sparse=sparse, detailed=detailed)
        mark("optics")
        np.savez(
            d / "mesh.npz",
            vertices=q,
            faces=fit.F,
            cameras=cameras,
            initial=initial,
            beta=beta,
            profile_cam=profile.cam if profile is not None else np.empty(0),
        )
        if args.geometry_only:
            stats["complete"] = True
            return
        np.savez(d / "oral.npz", **oral(q), **optics, names=[], angles=[])
        np.savez(d / "controls.npz", **controls(q, beta, optics))
        mark("shape")
        views, coverage = project(
            d, refs if profile else refs[:2], q, cameras, profile, parsed=parsed
        )
        if min(v["samples"] for v in views) < 500:
            raise ValueError("Insufficient visible skin")
        stats["atlas_support"] = coverage
        mark("atlas")
        try:
            hair = HairMap(*refs[0])
            stats["part_angle"] = hair.angle
        except ValueError as error:
            hair = None
            stats["warnings"].append("Short groom prior: " + str(error))
        rgb = multiview.raw_detect(*refs[0], True)[0]
        color = np.percentile(rgb[: len(rgb) // 3], 12, axis=(0, 1)) / 255.0
        np.savez(d / "groom.npz", **build(q, reference=hair, count=40))
        tone = iris_tone(rgb, observations[0])
        if tone is None:
            stats["warnings"].append(
                "Insufficient iris support, used stock iris pigment"
            )
        cfg = dict(
            iris=tone,
            calibrated_sclera=parsed is not None and tone is not None,
            views=views,
            lab=str(lab),
            hair_color=color.tolist(),
            python=sys.executable,
        )
        (d / "input.json").write_text(json.dumps(cfg, indent=2), encoding="utf8")
        for file in ("attribution.md", "Callable-LICENSE.txt"):
            shutil.copyfile(lab / file, d / file)
        mark("groom")
        command = [
            args.blender,
            "-b",
            "--factory-startup",
            "--disable-autoexec",
            "--python-exit-code",
            "1",
            "-P",
            str(HERE / "export_blender.py"),
            "--",
            str(d),
        ]
        with open(d / "render.log", "w", encoding="utf8") as log:
            subprocess.run(
                command,
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=max(0.1, args.budget - time.perf_counter() + start),
            )
        stats["worker"] = json.loads((d / "worker.json").read_text())
        mark("render")
        if (d / "Portrait.blend").stat().st_size < 1024:
            raise ValueError("Invalid Blender file")
        for name in ["Front", "Oblique", "Profile", "Unseen"]:
            with Image.open(d / (name + ".png")) as output:
                output.verify()
        for name in [
            "evidence0.npy",
            "evidence1.npy",
            "valid.npy",
            "probe0.png",
            "probe1.png",
            "groom.npz",
        ]:
            (d / name).unlink()
        mark("verified")
        stats["complete"] = True
    except Exception as error:
        stats.update(complete=False, error=str(error))
        raise
    finally:
        stats["elapsed"] = round(time.perf_counter() - start, 3)
        (d / "timing.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
        print("AW TOTAL", stats["elapsed"], flush=True)


def check_runtime():
    import importlib

    lab = default_lab().resolve()

    def missing(names):
        errors = {}
        for name in names:
            try:
                importlib.import_module(name)
            except Exception as exc:
                errors[name] = str(exc)
        return errors

    base = missing(["numpy", "PIL", "scipy", "cv2", "operators.surface_edit"])
    sys.path[:0] = [str(lab), str(lab.parent / ".freeform-deps")]
    dependencies = (
        missing(
            [
                "fit",
                "atlas",
                "multiview",
                "groom",
                "oral",
                "articulation",
                "hairmap",
                "surface_pass",
                "eye_pass",
                "semantic_support",
                "onnxruntime",
                "profile_rays",
                "solve",
                "bake",
            ]
        )
        if lab.is_dir()
        else {"lab": "Missing directory"}
    )
    if lab.is_dir():
        for name in (
            "attribution.md",
            "Callable-LICENSE.txt",
            "fittings.py",
            "ocular.py",
            "apply_guides.py",
        ):
            if not (lab / name).is_file():
                dependencies[name] = "Missing lab file"
    models = {}
    if "surface_pass" in sys.modules:
        from surface_pass import model_paths

        models = {str(p): p.is_file() for p in model_paths()}
    else:
        # Configured files can still be checked without a lab or numeric imports.
        for key in ("AW_MOGE", "AW_PARSING"):
            if path := os.getenv(key):
                models[str(Path(path))] = Path(path).is_file()
    print(
        json.dumps(
            dict(
                python=sys.executable,
                python_version=sys.version.split()[0],
                import_errors=base,
                lab=str(lab),
                portrait_errors=dependencies,
                dense_models=models,
            )
        )
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--check-runtime"]:
        check_runtime()
    else:
        main()
