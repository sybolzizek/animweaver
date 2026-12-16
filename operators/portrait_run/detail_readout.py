"""Inspect full-colour renders at a common outer-canthus scale without warping anatomy."""

import sys
from pathlib import Path
import os
import json
import argparse
import html

import cv2
import numpy as np

if __name__ == "__main__":
    sys.path[:0] = [
        str(Path(__file__).resolve().parents[2]),
        str(Path(__file__).resolve().parents[4] / "experiments/portrait-kit"),
    ]
from operators.surface_edit.residual_router import image_bands


def align(points, scale):
    a, b = points[[33, 263], :2]
    delta = b - a
    size = np.linalg.norm(delta)
    if not np.isfinite(size) or size < 10:
        raise ValueError("No usable eye span")
    rotation = np.array([delta, [-delta[1], delta[0]]]) * (scale / (size * size))
    return np.c_[rotation, scale * np.array([0.95, 0.54]) - rotation @ ((a + b) / 2)]


def readout(previous, current):
    from landmarks import detect
    from PIL import Image, ImageOps

    sheets = [
        Path(
            json.loads((d / "input.json").read_text(encoding="utf8"))["sheet"]
        ).resolve()
        for d in (previous, current)
    ]
    if sheets[0] != sheets[1]:
        raise ValueError("Reference differs")
    sheet = sheets[0]
    with Image.open(sheet) as im:
        w, h = ImageOps.exif_transpose(im).size
    paths = [sheet, previous / "Front.png", current / "Front.png"]
    inputs = [detect(paths[0], (0, 0, round(w / 3), h), True)] + [
        detect(p, None, True) for p in paths[1:]
    ]
    scale = min(
        220, int(min(np.linalg.norm(p[33, :2] - p[263, :2]) for im, p in inputs))
    )
    width, height = int(1.9 * scale), int(2.02 * scale)
    boxes = {
        "cheek_l": (-0.53, 0.18, -0.27, 0.47),
        "cheek_r": (0.27, 0.18, 0.53, 0.47),
        "forehead": (-0.20, -0.51, 0.20, -0.31),
        "nose": (-0.16, 0.29, 0.16, 0.55),
        "upper_lip": (-0.31, 0.6, 0.31, 0.81),
        "eyelids": (-0.52, -0.115, 0.52, 0.115),
    }
    stats = {}
    panels = []
    for path, label, (rgb, points) in zip(paths, ["参考", "上版", "本轮"], inputs):
        M = align(points, scale)
        # Sample the same frequency bands on a common image grid. This is a
        # diagnostic only; no appearance from this chart enters the asset.
        gray = rgb.astype(float) @ [0.2126, 0.7152, 0.0722]
        ratio = 1.0 / np.linalg.norm(M[0, :2])
        if ratio > 1.05:
            gray = cv2.GaussianBlur(gray, (0, 0), 0.5 * np.sqrt(ratio**2 - 1))
        gray = cv2.warpAffine(gray, M, (width, height), borderMode=cv2.BORDER_REPLICATE)
        bands = image_bands(gray)
        stats[label] = {}
        for region, rect in boxes.items():
            x, y, r, b = np.rint(
                (np.array(rect) + [0.95, 0.54, 0.95, 0.54]) * scale
            ).astype(int)
            stats[label][region] = [
                round(float(np.median(abs(bands[k][y:b, x:r]))), 5)
                for k in ("texture", "detail")
            ]
        M *= 320 / scale
        matrix = ",".join(str(float(s)) for s in M.T.ravel())
        src = html.escape(Path(os.path.relpath(path, current)).as_posix(), quote=True)
        size = rgb.shape[1] if path != sheet else rgb.shape[1] * w / round(w / 3)
        panels.append(
            f'<section>{label}<div><img src="{src}" style="width:{size}px;transform:matrix({matrix})"></div></section>'
        )
    (current / "detail-bands.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf8"
    )
    style = "body{display:flex;gap:2px;margin:0;background:#181818;color:#ddd;text-align:center;font:18px/36px system-ui}div{overflow:hidden;width:608px;height:646px}img{display:block;transform-origin:0 0}"
    (current / "Detail.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>正面局部对照</title><style>'
        + style
        + "</style>"
        + "".join(panels),
        encoding="utf8",
    )
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("previous", type=Path)
    parser.add_argument("current", type=Path)
    args = parser.parse_args()
    print(readout(args.previous, args.current))
