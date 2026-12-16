"""One material update from two Cycles probes. No view-dependent shaders."""

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from operators.surface_edit.material_gain import surface_gain


def update(d):
    face = np.asarray(Image.open(d / "Diffuse.png"), dtype=float) / 255.0
    valid = np.load(d / "valid.npy")
    delta = np.zeros_like(face)
    total = np.zeros(face.shape[:2])
    for j in range(2):
        preview = (
            np.asarray(Image.open(d / f"probe{j}.png").convert("RGB"), float) / 255.0
        )
        u, v, s, t, w, r, g, b = np.load(d / f"evidence{j}.npy").T
        x, y = u.astype(int), v.astype(int)
        ix = np.clip((s * preview.shape[1]).astype(int), 0, preview.shape[1] - 1)
        iy = np.clip((t * preview.shape[0]).astype(int), 0, preview.shape[0] - 1)
        # Fit broad response only. Do not imprint lash edges or noisy probe pixels.
        measured = cv2.GaussianBlur(preview, (0, 0), 2.4)[iy, ix]
        a = np.zeros_like(face)
        p = a.copy()
        m = np.zeros_like(total)
        a[y, x] = np.stack([r, g, b], axis=1).clip(0, 1)
        p[y, x] = measured.clip(0, 1)
        m[y, x] = np.clip(w / 0.20, 0, 1) * np.clip(
            (measured.mean(1) - 0.11) / 0.16, 0, 1
        )
        m[y, x] *= (s > 0) & (s < 1) & (t > 0) & (t < 1)
        gain, _ = surface_gain(
            a, p, m, radius=5.0, response=0.91, grain=0.04, limit=0.37
        )
        delta[y, x] += np.log(gain[y, x]) * w[:, None]
        total[y, x] += w
    corrected = face * np.exp(delta / np.maximum(0.12, total[:, :, None]))
    nearest = distance_transform_edt(
        ~valid, return_distances=False, return_indices=True
    )
    Image.fromarray(
        (corrected[tuple(nearest)] * 255).clip(0, 255).astype("uint8")
    ).save(d / "Pigment.png")


if __name__ == "__main__":
    update(Path(sys.argv[1]))
