"""One offline entry point for image-calibrated layered asset reconstruction.

Run with the configured AnimWeaver Python. The input recipe owns calibration and
masks. The output contains geometry, reference appearance priors and a small report.
"""

from pathlib import Path
import argparse
import json
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from operators import reference_volume as rv


def load_view(base, item):
    path = base / item["mask"]
    mask = np.asarray(Image.open(path).convert("L")) >= 128
    image = None
    if item.get("image"):
        image = np.asarray(Image.open(base / item["image"]).convert("RGB"))
        if image.shape[:2] != mask.shape:
            raise ValueError(f"image-mask dimensions differ: {path}")
    return rv.View(mask, item["camera"]), image


def cavity_modifier(cuts):
    """Subtract an open elliptical cavity along Z with a closed lower end."""

    def modifier(points, distance):
        for cut in cuts:
            center = np.asarray(cut["center"], float)
            radius = np.asarray(cut["radii"], float)
            if center.shape != (2,) or radius.shape != (2,) or np.any(radius <= 0):
                raise ValueError("invalid elliptical cavity")
            xy = points[..., :2] - center
            radial = (np.linalg.norm(xy / radius, axis=-1) - 1) * radius.min()
            bore = np.maximum(radial, float(cut["bottom"]) - points[..., 2])
            distance = rv.smooth_max(distance, -bore, float(cut.get("rounding", 0)))
        return distance

    return modifier


def reconstruct(recipe_path, output):
    recipe_path, output = Path(recipe_path).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    recipe = json.loads(recipe_path.read_text(encoding="utf-8-sig"))
    if recipe.get("units") != "metres" or not recipe.get("layers"):
        raise ValueError("recipe requires metric layers")
    base = recipe_path.parent
    views = {key: load_view(base, value) for key, value in recipe["views"].items()}
    bounds = recipe.get("bounds")
    arrays, reports, textures = {}, {}, {}
    model = None
    cache = {}

    def inference(key, *, bounded=False):
        nonlocal model
        from operators.portrait_run import surface_pass
        from operators.surface_edit.relief import moge_geometry
        import cv2

        source = recipe["views"][key].get("image")
        cache_key = (source, bounded)
        if cache_key in cache:
            return cache[cache_key]
        if model is None:
            model = surface_pass.session(surface_pass.model_paths()[0])
        _, rgb = views[key]
        if rgb is None:
            raise ValueError("missing reference photograph")
        size = rgb.shape[:2][::-1]
        scale = min(1.0, 864 / max(size)) if bounded else 1.0
        sample = (
            cv2.resize(
                rgb,
                tuple(max(1, round(x * scale)) for x in size),
                interpolation=cv2.INTER_AREA,
            )
            if scale < 1
            else rgb
        )
        info = moge_geometry(
            model, sample, tokens=1450 if bounded else 1200, mirror=False
        )
        if scale < 1:
            info = {
                key: cv2.resize(value, size, interpolation=cv2.INTER_LINEAR)
                for key, value in info.items()
            }
        cache[cache_key] = info
        return info

    for name, layer in recipe["layers"].items():
        ids = layer["views"]
        if "carrier" in layer:
            from operators import reference_shape as rs, reference_bake as rb

            carrier = layer["carrier"]
            with np.load(base / carrier["archive"], allow_pickle=False) as data:
                p, f = data[carrier["vertices"]], data[carrier["triangles"]]
                uv = data[carrier["uv"]] if "uv" in carrier else None
                mobility = data[carrier["mobility"]] if "mobility" in carrier else None
            observations, baked = [], []
            material = layer.get("material")
            for key in ids:
                view, rgb = views[key]
                if rgb is None:
                    continue
                info = inference(key, bounded=True)
                conf = info["confidence"] * np.clip(
                    distance_transform_edt(view.mask) / 8, 0, 1
                )
                priority = float(recipe["views"][key].get("priority", 1))
                observations.append(
                    rs.Observation(view, info["depth"], info["normals"], conf, priority)
                )
                if material is not None:
                    fields = rb.material_fields(
                        rgb,
                        view.mask,
                        info["normals"],
                        conf,
                        tone=material["tone"],
                        roughness=material.get("roughness", 0.55),
                    )
                    baked.append((view, fields, priority))
            report = {"vertices": len(p), "triangles": len(f), "views": ids}
            if layer.get("fit"):
                p, report["fit"] = rs.fit(
                    p,
                    f,
                    observations,
                    limit=float(layer["fit"]["limit"]),
                    mobility=mobility,
                    silhouette=float(layer["fit"].get("silhouette",0)),
                    inset=float(layer["fit"].get("inset",0)),
                    outside_only=bool(layer["fit"].get("outside_only",False)),
                )
            if material is not None:
                if uv is None or Path(name).name != name or name in (".", ".."):
                    raise ValueError(
                        "material layer requires UVs and a simple layer name"
                    )
                options = dict(
                    size=int(material.get("size", 1024)),
                    tolerance=float(material.get("tolerance", 0.004)),
                )
                channels, support, report["bake"] = rb.bake(
                    p,
                    f,
                    uv,
                    baked,
                    **options,
                    tone=material["tone"],
                    roughness=material.get("roughness", 0.55),
                )
                normal = rb.bake_normals(
                    p,
                    f,
                    uv,
                    observations,
                    **options,
                    strength=material.get("normal_strength", 0.65),
                )
                for label, img in (
                    ("albedo", channels[:, :, :3]),
                    ("roughness", channels[:, :, 3]),
                    ("height", channels[:, :, 4]),
                    ("normal", normal),
                    ("support", support),
                ):
                    textures[f"{name}-{label}.png"] = np.clip(
                        img * 255 + 0.5, 0, 255
                    ).astype("uint8")
                arrays[name + "_uv"] = uv
            arrays[name + "_vertices"], arrays[name + "_triangles"] = p, f
            reports[name] = report
            continue
        if bounds is None:
            raise ValueError("hull layers require metric bounds")
        selected = [views[key][0] for key in ids]
        p, f = rv.hull(
            selected,
            *bounds,
            resolution=int(layer.get("resolution", 144)),
            rounding=float(layer.get("rounding", 0.006)),
            modifier=cavity_modifier(layer.get("cavities", [])),
        )
        report = {"vertices": len(p), "triangles": len(f), "views": ids}
        if layer.get("detail") or layer.get("appearance"):
            from operators.portrait_run import reflectance

            sampled, signals, details = [], [], []
            for key in ids:
                view, rgb = views[key]
                if rgb is None:
                    continue
                info = inference(key)
                trust = view.mask * info["confidence"]
                margin = np.clip(distance_transform_edt(view.mask) / 18, 0, 1)
                if layer.get("detail"):
                    depth, support = rv.relative_detail(
                        info["depth"],
                        trust,
                        radius=13,
                        displacement=float(layer["detail"]),
                    )
                    details.append(np.dstack([depth, support * margin]))
                if layer.get("appearance"):
                    signals.append(
                        reflectance.normalize(rgb, info["normals"], trust, radius=15)
                    )
                sampled.append(view)
            if not sampled:
                raise ValueError("detail requires registered images")
            if layer.get("detail"):
                offset, weight = rv.fuse_fields(p, rv.normals(p, f), sampled, details)
                p, report["detail"] = rv.guarded_detail(
                    p, f, offset, weight, limit=float(layer["detail"])
                )
            if layer.get("appearance"):
                fields, confidence = rv.fuse_fields(
                    p, rv.normals(p, f), sampled, signals
                )
                arrays[name + "_fields"] = fields
                arrays[name + "_confidence"] = confidence
        arrays[name + "_vertices"], arrays[name + "_triangles"] = p, f
        reports[name] = report
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output / "asset.npz", **arrays)
    for name, img in textures.items():
        Image.fromarray(img).save(output / name)
    (output / "report.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(reconstruct(args.recipe, args.output), ensure_ascii=False))

