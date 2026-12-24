"""Use a paired carrier to verify screen fitting and preserved off-shot keys."""

import sys
import json
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.gesture_window import fit_window
from operators.hand_projection import _gate, _project
from operators.hand_arc import _skeleton
from operators.foreshorten import _world
from operators.body_tasks import origins


def check(take, rest, camera):
    t = dict(np.load(take))
    bones = json.loads(rest.read_text())
    b = _skeleton(bones)
    track = np.load(camera)["camera"]
    rows = np.vstack(
        (track, np.repeat(track[-1:], len(t["time"]) - len(track), axis=0))
    )
    i = len(track) // 2
    lo, hi = t["time"][[i - 3, i + 3]]
    mark = t["time"][i]
    names = ["eyes", "chest", "hip", "elbow.L", "elbow.R", "wrist.L", "wrist.R"]

    def uv(n):
        local = _gate(rows[i : i + 1])[0] @ (t["A:" + n][i] - rows[i, 1:4])
        return _project(local, rows[i, 7] / 24, 16 / 9)

    target = {k: (*uv(k), 3.0) for k in names}
    x, y, w = target["wrist.L"]
    target["wrist.L"] = (x - 0.08, y + 0.035, w)
    old = {k: v.copy() for k, v in t.items()}
    corrected, report = fit_window(
        t, bones, rows, {mark: {"marks": target}}, window=(lo, hi)
    )
    gap = np.linalg.norm(
        np.array(report[mark]["marks"]["wrist.L"][2:]) - target["wrist.L"][:2]
    )
    assert gap < 0.02, gap
    inactive = (t["time"] <= lo) | (t["time"] >= hi)
    np.testing.assert_array_equal(corrected[inactive], rows[inactive])
    for k, v in old.items():
        if k.startswith(("B", "A_move", "A_root", "A_finger", "A_upperleg")):
            np.testing.assert_array_equal(t[k], v)
        elif v.shape and len(v) == len(inactive):
            np.testing.assert_array_equal(t[k][inactive], v[inactive])
    ix = np.flatnonzero(~inactive)
    R = _world(t, "A", b, ix)
    new = origins(b, R, t["A_move"][ix] * bones["scale"])
    np.testing.assert_allclose(R["head"], t["A:matrix"][ix], atol=1.0e-6)
    for side in (".L", ".R"):
        np.testing.assert_allclose(
            new["wrist" + side], t["A:wrist" + side][ix], atol=1.0e-6
        )
    for bad in ({"front": (0, 0, 0, 1)}, {"dorsal.L": (1.5, 1)}, {"marks": {}}):
        try:
            fit_window(
                t, bones, rows, {mark: {"marks": target, **bad}}, window=(lo, hi)
            )
        except ValueError:
            continue
        raise AssertionError("Malformed observations must fail")


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
    print("Gesture window OK")
