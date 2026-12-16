"""Read-only lateral outline diagnostic for upright left-facing FLAME captures.

All lengths are in the model's nominal mm. This estimates a 2D tangent angle,
not an anatomical bone angle. Requires a clear chin and neck on a plain backdrop.
"""

import json
from pathlib import Path

import numpy as np


def lateral(vertices, faces):
    p = np.asarray(vertices, float)
    f = np.asarray(faces, int)
    e = np.unique(
        np.sort(np.vstack((f[:, :2], f[:, 1:], f[:, [2, 0]])), axis=1), axis=0
    )
    a, b = p[e].transpose(1, 0, 2)
    # Scan diagonally so a horizontal under-chin contour remains observable.
    a, b = (v @ np.array([[0.0, 0.0], [-1.0, 1.0], [1.0, 1.0]]) for v in (a, b))
    levels = np.arange(1.0, -168.0, -0.15)
    i, j = np.where((a[:, 1, None] > levels) != (b[:, 1, None] > levels))
    t = (levels[j] - a[i, 1]) / (b[i, 1] - a[i, 1])
    depth = np.full(len(levels), -np.inf)
    np.maximum.at(depth, j, a[i, 0] + t * (b[i, 0] - a[i, 0]))
    return np.column_stack((-(depth + levels) * 0.5, (depth - levels) * 0.5))[
        np.isfinite(depth)
    ]


def reference(image, eye_line, chin):
    import cv2

    rgb = np.asarray(image, float)
    h, w = rgb.shape[:2]
    bg = np.median(rgb[:, : max(1, w // 30)], axis=1)
    mask = (np.linalg.norm(rgb - bg[:, None], axis=2) > 32).astype("uint8")
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    if not contours or chin <= eye_line:
        raise ValueError("No upright profile")
    curve = max(contours, key=cv2.contourArea)[:, 0, :].astype(float)
    curve = curve[curve[:, 0] < 0.55 * w]
    return (curve - [0, eye_line]) * (108 / (chin - eye_line)) - [0, 22]


def measure(curve):
    x, y = np.asarray(curve).T
    band = (y > 74) & (y < 82)
    if not band.any():
        raise ValueError("Missing chin")
    x = x - x[band].min()
    mid = (x >= 18) & (x <= 24) & (y > 78)
    if not mid.any():
        raise ValueError("Missing submental outline")
    y = y - np.median(y[mid])

    def fit(a, b, keep):
        if keep.sum() < 6 or np.ptp(a[keep]) < 10:
            raise ValueError("Too little visible tangent support")
        m, c = np.polyfit(a[keep], b[keep], 1)
        return float(m), float(c)

    u = fit(x, y, (x >= 12) & (x <= 31) & (abs(y) < 14))
    n = fit(y, x, (y >= 12) & (y <= 32) & (x >= 16) & (x < 90))
    deg = float(90 + np.degrees(np.arctan(u[0]) + np.arctan(n[0])))
    keep = (x >= -5) & (x < 88) & (y >= -23) & (y < 40)
    return dict(angle=deg, under=u, neck=n, curve=np.c_[x, y][keep].round(3).tolist())


def audit(sheet, mesh, lab):
    import sys

    sys.path.insert(0, str(lab))
    from multiview import raw_detect
    from PIL import Image

    with Image.open(sheet) as im:
        w, h = im.size
    rgb, lm = raw_detect(sheet, (round(w * 2 / 3), 0, w, h), True)
    eye = lm[[468, 473], 1].mean()
    result = {"reference": measure(reference(rgb, eye, lm[152, 1]))}
    with np.load(mesh) as z:
        fs = z["faces"]
        for key in ("initial", "vertices"):
            result[key] = measure(lateral(z[key], fs[fs.max(1) < 3931]))
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sheet", type=Path)
    parser.add_argument("mesh", type=Path)
    parser.add_argument(
        "--lab",
        type=Path,
        default=Path(__file__).resolve().parents[4] / "experiments/flame-lab",
    )
    args = parser.parse_args()
    print(json.dumps(audit(args.sheet, args.mesh, args.lab)))
