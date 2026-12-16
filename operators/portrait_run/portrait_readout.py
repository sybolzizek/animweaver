"""Read-only shape transfer and binocular observability checks on packed portraits."""

import sys
import json
from pathlib import Path
import numpy as np


def paired_probe(centers, axis, radii, cameras):
    """Test for ambiguity of pupil-centre-only observations. No changes to the asset."""
    axis = axis / np.linalg.norm(axis, axis=1, keepdims=True)
    mean = axis.mean(0)
    mean /= np.linalg.norm(mean)
    original = centers + radii[:, None] * axis
    fixed = centers + radii[:, None] * mean
    shift = original - fixed

    def proj(delta):
        return np.linalg.norm(delta @ cameras[:, :, :3].transpose(0, 2, 1), axis=-1)

    return dict(
        yaws_deg=np.rad2deg(np.arctan2(axis[:, 0], axis[:, 2])).tolist(),
        parallel_shift_mm=np.linalg.norm(shift, axis=1).tolist(),
        fixed_centers_marker_change_px=proj(fixed - original).tolist(),
        translated_centers_marker_change_px=proj(fixed + shift - original).tolist(),
    )


def ratios(xy):
    # Unit is projected outer-canthus distance. Do not fit a nonrigid registration.
    u = xy[263] - xy[33]
    scale = u @ u
    if scale < 25:
        raise ValueError("Invalid outer canthi")
    x, y = (
        (xy - (xy[263] + xy[33]) / 2) @ np.stack([u, [-u[1], u[0]]]).T * (100 / scale)
    ).T
    return dict(
        alar_width=x[327] - x[98],
        lip_width=x[291] - x[61],
        mouth_to_chin=y[152] - y[13],
        chin_width=x[377] - x[148],
        inner_canthus_width=x[362] - x[133],
        lip_height=y[17] - y[0],
        brow_to_eye=np.mean(y[[159, 386]]) - np.mean(y[[105, 334]]),
        eye_height=np.mean(y[[145, 374]]) - np.mean(y[[159, 386]]),
        cheek_width=x[454] - x[234],
        jaw_width=x[397] - x[172],
        eye_to_nose=y[2],
        nose_to_lip=y[13] - y[2],
    )


def inspect(d, asset=None):
    from landmarks import detect

    cfg = json.loads((d / "input.json").read_text(encoding="utf8"))
    src = Path(cfg["source"])
    asset = asset or d
    if (
        Path(
            json.loads((asset / "input.json").read_text(encoding="utf8"))["source"]
        ).resolve()
        != src.resolve()
    ):
        raise ValueError("Wrong optics source")
    o = np.load(asset / "oral.npz")
    z = np.load(src / "mesh.npz")
    ref = np.load(asset / "reference.npz")["xy"]
    center = o["eye_centers"]
    cap = o["eye_caps"].reshape(2, 20, 64, 3)[:, 0].mean(1)
    radii = np.array([np.ptp(z["vertices"][j : j + 546, 2]) / 2 for j in (3931, 4477)])
    probe = paired_probe(center, cap - center, radii, z["cameras"])
    result = ratios(detect(d / "Front.png", None, True)[1][:, :2])
    original = ratios(ref)
    return dict(
        optics=probe,
        front={k: [float(original[k]), float(v)] for k, v in result.items()},
    )


if __name__ == "__main__":
    sys.path.insert(
        0, str(Path(__file__).resolve().parents[4] / "experiments/portrait-kit")
    )
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("d", type=Path)
    parser.add_argument("--asset", type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect(args.d, args.asset), indent=2))
