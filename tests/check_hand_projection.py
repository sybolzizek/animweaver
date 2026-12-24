"""Check solved phalanges in the native camera and verify isolated motion channels."""

import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.hand_projection import match_hand, _gate, _project
from operators.hand_arc import _skeleton, _hand
from operators.body_tasks import origins
from operators.foreshorten import _world
from operators.impact_finish import zoom_exposure


def check_shutter():
    frame = np.zeros((81, 121, 3), np.float32)
    frame[40, 60] = 1
    frame[40, 97] = 1
    original = frame.copy()
    smear = zoom_exposure(frame, 0.19)
    assert abs(smear[40, 60, 0] - 1) < 1e-5
    assert smear[40, 100, 1] > 0 and smear[40, 94, 1] == 0
    np.testing.assert_array_equal(frame, original)
    np.testing.assert_array_equal(zoom_exposure(frame, 0), original)
    np.testing.assert_allclose(zoom_exposure(frame + 3, 0.19), smear + 3, atol=2e-6)


def check_take(before, after, rig):
    data = dict(np.load(before / "Performance.npz"))
    rest = json.loads(rig.read_text())
    spec = json.loads((after / "QA/key.json").read_text())["observations"]
    camera = np.loadtxt(before / "lens.csv", delimiter=",")
    np.testing.assert_array_equal(camera, np.loadtxt(after / "lens.csv", delimiter=","))
    ix = camera[:, 0].astype(int) - 1
    rows = np.zeros((len(data["time"]), 9))
    rows[ix] = camera
    posed = {k: v.copy() for k, v in data.items()}
    result = match_hand(posed, rest, rows, **spec)
    keep = np.ones(len(rows), dtype=bool)
    keep[ix] = False
    with np.load(after / "Performance.npz") as baked:
        for k, v in posed.items():
            np.testing.assert_allclose(baked[k], v, atol=2e-6)
            np.testing.assert_array_equal(v[keep], data[k][keep])
            if not (k.startswith("A") and k.endswith(".L")):
                np.testing.assert_array_equal(v, data[k])
    assert np.max(result["bend"]) < 54
    b = _skeleton(rest)
    R = _world(posed, "A", b, ix)
    p = origins(b, R, np.zeros((len(ix), 3)))
    offset = posed["A:shoulder.L"][ix] - p["upperarm01.L"]
    tips = []
    for digit in range(2, 6):
        name = f"finger{digit}-3.L"
        tips.append(p[name] + offset + R[name] @ (b[name][2] - b[name][1]))
    np.testing.assert_allclose(tips[1], posed["A:tips.L"][ix], atol=1e-6)
    m = np.where(data["time"][ix] == spec["frame"])[0][0]
    world = np.stack(tips, axis=1)
    local = (world - camera[:, None, 1:4]) @ _gate(camera).transpose(0, 2, 1)
    screen = _project(local, camera[:, 7, None, None] / 24, 16 / 9)
    clock = data["time"][ix]
    trace = np.asarray(spec["trace"])
    end = trace[np.argmax(np.diff(trace[:, 0])) + 1, 0]
    hold = (clock >= spec["frame"]) & (clock <= end)
    assert hold.any()
    assert np.min(np.diff(screen[hold, :, 1], axis=1)) > 0.03
    normal = R["wrist.L"][m] @ _hand(b, ".L")[0][:, 2]
    assert normal @ (world[m].mean(0) - camera[m, 1:4]) > 0
    delta = np.linalg.norm((screen[m] - spec["tips"]) * [1152, 648], axis=1)
    assert max(delta) < 10
    print("Anchor tip errors at 1152 x 648", np.round(delta, 2))
    try:
        match_hand(posed, rest, rows, **spec, dorsal=False)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected contradictory knuckle order to fail")


if __name__ == "__main__":
    check_shutter()
    if len(sys.argv) > 1:
        check_take(*map(Path, sys.argv[1:]))
    print("OK")
