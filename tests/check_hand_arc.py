"""Regression for a two-hand reveal and a surface-limited back contact.

Pass the take folder and calibrated rig JSON. Report only geometric checks,
not an assertion that the choreography is identical to a capture.
"""

import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.hand_arc import _skeleton, fan
from operators.foreshorten import _world
from operators.body_tasks import act, origins


def check(folder, rig):
    folder = Path(folder)
    data = json.loads(Path(rig).read_text(encoding="utf-8-sig"))
    b = _skeleton(data)
    tr = dict(np.load(folder / "Performance.npz"))
    t = tr["time"]
    frames = np.array([777, 801, 805, 807, 809, 811, 813, 1191, 1269, 1271, 1285])
    ix = np.searchsorted(t, frames)
    assert (t[ix] == frames).all()
    r = _world(tr, "A", b, ix)
    p = origins(b, r, tr["A_move"][ix] * data["scale"])

    def tip(j, side):
        key = f"finger{j}-3.{side}"
        return p[key] + act(r[key], b[key][2] - b[key][1])

    for side in ("L", "R"):
        for bone, mark in (
            ("lowerarm01", "elbow"),
            ("wrist", "wrist"),
            ("finger3-1", "hand"),
        ):
            np.testing.assert_allclose(
                p[bone + "." + side], tr["A:" + mark + "." + side][ix], atol=1e-6
            )
    # Tracking the MCP is insufficient: a false pinch can reappear on the thumb.
    assert np.linalg.norm(tip(1, "L")[0] - tip(2, "L")[0]) > 0.04
    spans = np.linalg.norm(
        np.diff(np.stack([tip(i, "L")[7] for i in (3, 4, 5)]), axis=0), axis=1
    )
    assert min(spans) > 0.016
    fist = p["finger3-1.R"]
    assert np.linalg.norm(fist[0] - fist[6]) > 0.32
    assert np.linalg.norm(fist[8] - tr["B:back"][ix[8]]) > 0.06
    assert np.linalg.norm(fist[9] - tr["B:back"][ix[9]]) < 0.01
    assert (
        np.dot(tr["B:core"][ix[9]] - tr["B:back"][ix[9]], fist[9] - p["wrist.R"][9]) > 0
    )
    for x in json.loads((folder / "surface.json").read_text()):
        assert x["after_mm"] <= x["before_mm"] and x["after_mm"] < 1
    # A second hand task must not disturb the opposite arm, even with explicit
    # thumb and metacarpal channels present elsewhere on the timeline.
    previous = {k: v.copy() for k, v in tr.items()}
    fan(tr, data, side="L", curve=[(777, 1.0, 0.0, 1.0), (813, 1.0, 1.0, 0.2)])
    for key, row in previous.items():
        if key.endswith(".R") or key.startswith("B"):
            np.testing.assert_array_equal(row, tr[key])
        elif key.startswith("A_finger"):
            keep = (t < 777) | (t > 813)
            assert np.min(np.abs((row[keep] * tr[key][keep]).sum(1))) > 0.9999
    print(
        "Paired arm FK, hand aperture, shoulder release, opposing contact and surface clearance verified."
    )


if __name__ == "__main__":
    check(*sys.argv[1:])
