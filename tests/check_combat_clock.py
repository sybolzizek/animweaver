"""Exercise a contact clock, material response, and optional baked two-person take."""

from pathlib import Path
import sys
import json

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.combat_clock import rephase
from operators.contact_corrective import displacement, response
from operators.exposure_trail import short_shutter
from operators.impact_paint import impact_trail
from operators.impact_lens import open_pair, Shot


def test_two_shot():
    shots = [
        Shot("look", "A:eyes", ((2, 179), (4, -179)), readable=("A", "B")),
        Shot("cut", "B:eyes", ((6, 0),)),
    ]
    t = np.arange(8)
    roles = [
        dict(face=side, events=[dict(at=f, gaze=0, twist=0) for f in (0, 7)])
        for side in (1, -1)
    ]
    resp = {k: np.zeros((10, len(t))) for k in "AB"}
    open_pair(shots, t, roles, resp)
    assert min(resp["A"][6, 2:6]) > 0 and max(resp["B"][6, 2:6]) < 0
    for v in resp.values():
        assert np.max(np.abs(v[6] - v[3])) <= 60
        assert not v[:, [0, 1, 6, 7]].any()
        assert not v[[0, 1, 2, 4, 5, 7, 8, 9]].any()


def test_clock():
    t = np.arange(0, 42, 2)
    observed = np.column_stack((t, np.full_like(t, 20), np.full_like(t, 3)))
    hit = dict(striker="A:hand.L", frame=12, strength=1)
    replay = dict(hit, frame=32, replay=True)
    phase = rephase(observed, [hit, replay], anchors=[22])
    assert np.all(np.diff(phase) > 0)
    np.testing.assert_allclose(phase[[0, 6, 11, 16, 20]], [0, 12, 22, 32, 40])
    np.testing.assert_allclose(phase[11:], t[11:])
    assert phase[6] - phase[5] > 2 > phase[7] - phase[6]
    for frame in [13, 42]:
        try:
            rephase(observed, [dict(hit, frame=frame)])
        except ValueError:
            pass
        else:
            raise AssertionError("unsampled contact accepted")


def test_skin():
    # Positive displaced ring and a negative centre, falloff at the back of the limb.
    g = displacement(
        np.array([[0.0, 0, 0], [0.13, 0, 0], [0, 0, 0.16], [0.4, 0, 0]]),
        np.zeros(3),
        np.array([0.0, 0, 1]),
        0.05,
        0.012,
    )
    np.testing.assert_allclose(g[:, :2], 0)
    assert np.isclose(g[0, 2], -0.012) and g[1, 2] > 0 and np.all(g[2:] == 0)
    v = response(30, 2)
    assert v[0] == v[-1] == 0 and max(v) == 1 and min(v) < 0


def test_shutter():
    a = np.random.default_rng(35).integers(0, 255, (180, 320, 3), dtype=np.uint8)
    b = np.roll(a, 6, axis=1)
    rgb = short_shutter(
        a, b, np.roll(b, 6, axis=1), angle=np.float64(110), limit=np.float64(13)
    )
    assert rgb.shape == a.shape and rgb.dtype == a.dtype and np.any(rgb != b)
    hit = dict(
        frame=12,
        x=0.49,
        y=0.52,
        strength=1,
        angle=0.6,
        striker="A:hand.L",
        target="B:chin",
        impulse=20.0,
    )
    for h in (hit, dict(hit, striker="floor")):
        shot = np.zeros_like(a, dtype=np.float32)
        impact_trail(shot, h, -0.012)
        assert not shot.any()
        copies = [impact_trail(shot.copy(), h, np.float64(0.034)) for _ in range(2)]
        assert copies[0].max() > 1 and np.isfinite(copies[0]).all()
        np.testing.assert_array_equal(*copies)


def check_take(root):
    def read(f):
        return json.loads((root / f).read_text(encoding="utf-8-sig"))

    events = read("events.json")
    solved = read("correctives.json")
    active = {
        h["frame"] for h in events if h["striker"] != "floor" and not h.get("replay")
    }
    assert {e["frame"] for e in solved if e.get("layers")} == active
    assert not any(
        e["frame"] in {h["frame"] for h in events if h.get("replay")}
        for e in read("impulses.json")
    )
    with np.load(root / "Performance.npz") as track:
        t = track["time"]
        phase = track["phase"]
        assert np.all(np.diff(phase) > 0)
        ix = np.searchsorted(t, [h["frame"] for h in events])
        np.testing.assert_allclose(phase[ix], t[ix], atol=1e-6, rtol=0)
        for who in "AB":
            for side in "LR":
                for a, b in [("shoulder", "elbow"), ("elbow", "wrist")]:
                    length = np.linalg.norm(
                        track[f"{who}:{a}.{side}"] - track[f"{who}:{b}.{side}"], axis=-1
                    )
                    assert np.ptp(length) < 1e-5, (
                        who,
                        side,
                        a,
                        b,
                        length.min(),
                        length.max(),
                    )
        print(f"{len(t)} frames, {len(events)} anchors, {len(active)} skin contacts")


if __name__ == "__main__":
    test_two_shot()
    test_clock()
    test_skin()
    test_shutter()
    if len(sys.argv) > 1:
        check_take(Path(sys.argv[1]))
    print("OK")
