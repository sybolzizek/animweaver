"""Validate independent fingertip loading on a captured performance."""

from pathlib import Path
import sys
import json
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.hand_projection import flex_digits
from operators.hand_arc import _skeleton
from operators.body_tasks import origins
from operators.foreshorten import _world


def check(clip, rest_path, side="L"):
    rest = json.loads(rest_path.read_text())
    tracks = dict(np.load(clip))
    snapshot = {k: v.copy() for k, v in tracks.items()}
    t = tracks["time"]
    s = "." + side
    curve = [
        (t[0], 0, 0),
        (t[len(t) // 4], 1, 0),
        (t[len(t) // 2], 0, 0),
        (t[len(t) * 3 // 4], 0, 1),
        (t[-1], 0, 0),
    ]
    ix = flex_digits(tracks, rest, curve=curve, side=side)
    for k, v in snapshot.items():
        if k == "A:tips" + s or (
            k.startswith("A_finger") and k.endswith(s) and not k.startswith("A_finger1")
        ):
            keep = np.ones(len(t), dtype=bool)
            keep[ix] = False
            np.testing.assert_array_equal(tracks[k][keep], v[keep])
            if k.startswith("A_finger"):
                np.testing.assert_allclose(
                    np.linalg.norm(tracks[k][ix], axis=-1), 1, atol=1e-6
                )
        else:
            np.testing.assert_array_equal(tracks[k], v)
    b = _skeleton(rest)
    R = _world(tracks, "A", b, ix)
    p = origins(b, R, np.zeros((len(ix), 3)))
    name = "finger3-3" + s
    tip = p[name] + (R[name] @ (b[name][2] - b[name][1]))
    tip += tracks["A:shoulder" + s][ix] - p["upperarm01" + s]
    if "A:tips" + s in tracks:
        np.testing.assert_allclose(tip, tracks["A:tips" + s][ix], atol=1e-5)
    assert np.max(np.abs(snapshot["A_" + name] - tracks["A_" + name])) > 0.04
    for invalid in (
        [(0, 0, 0), (0, 1, 0)],
        [(0, 0, 0), (1, 1, 0.5)],
        [(0, 0, -1), (1, 1, 0)],
    ):
        try:
            flex_digits(tracks, rest, curve=invalid)
        except ValueError:
            continue
        raise AssertionError("Expected bad loads to fail")


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
    print("OK")
