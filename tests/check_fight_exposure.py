"""Exposure regression tests. No production plates or Blender required."""

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.fight_exposure import finish, _mask


def test_exposures():
    h, w = 126, 224
    raw = np.random.default_rng(7).integers(21, 236, (h, w, 3), dtype="uint8")
    base = raw.astype("f")
    mask = np.zeros((h // 2, w // 2), "uint8")
    mask[:, 20:-20] = 255
    row = np.array([103, 4, 1, 62, 0.1, 67])
    hit = dict(x=0.5, y=0.6, angle=0, frame=100)
    for role in ("grip", "drive", "release"):

        def plate(hits, kind=role):
            return finish(base, raw, mask, 103, row, hits, cue=(kind, 0.52))

        a = plate([hit])
        assert a.shape == raw.shape and a.dtype == "float32"
        assert np.isfinite(a).all() and 0 <= a.min() < a.max() < 254
        b = plate([dict(hit, frame=105)])
        np.testing.assert_array_equal(b, plate([]))
        np.testing.assert_array_equal(a, plate([hit]))
        if role == "release":
            assert np.mean(np.abs(a - base)) > 10
        else:
            assert np.mean(np.abs(a - b)) > 1
        np.testing.assert_array_equal(raw, base)
    try:
        finish(base, raw, mask, 103, row, [], cue=("drive", 0.1), fps=0)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected frame rate validation")


def test_direction():
    raw = np.full((144, 256, 3), 80, "uint8")
    base = raw.astype("f")
    mask = np.full((72, 128), 255, "uint8")
    row = [10, 0, 0, 76, 0.5, 69]

    def render(theta):
        hit = dict(frame=4, angle=theta, x=0.5, y=0.5)
        return finish(base, raw, mask, 10, row, [hit], cue=("drive", 0.2))

    right, left = render(0.0), render(np.pi)
    assert right[:, 170:].mean() > left[:, 170:].mean() + 3
    assert left[:, :86].mean() > right[:, :86].mean() + 3


def test_sparse_matte():
    # Gaps within a low-sample forehead should not expose dark background.
    raw = np.full((180, 320, 3), 140, "uint8")
    mask = np.zeros((90, 160), "uint8")
    mask[16:80:4, 24:130:4] = 255
    filled = _mask(mask, raw)
    assert filled[50:120, 80:180].min() > 0.9
    assert filled[:, 0].max() < 0.1


def test_contact_layer():
    """Keep the stroke behind the fighter and preserve the hold's silhouette."""
    h, w = 180, 320
    edge = w // 2
    raw = np.full((h, w, 3), 120, "uint8")
    raw[:, :edge] = 44
    base = raw.astype("f")
    mask = np.full((h // 2, w // 2), 255, "uint8")
    row = (118, 0, 0, 135, 0.51, 25)
    event = dict(frame=100, x=0.5, y=0.5, angle=np.pi)

    def render(kind, at, *, effects=False, occupancy=mask, hits=(event,)):
        return finish(
            base,
            raw,
            occupancy,
            at,
            row,
            hits,
            cue=(kind, at / 60),
            read_contact=effects,
        )

    # Non-drive and pre-contact are byte-identical, even with the optional mode enabled.
    for role, at in [("release", 118), ("grip", 118), ("drive", 98)]:
        np.testing.assert_array_equal(render(role, at), render(role, at, effects=True))
    old = render("drive", 118)
    new = render("drive", 118, effects=True)
    source = render("drive", 118, effects=True, hits=())
    lane = np.s_[78:102, 60:edge]
    old_gain = np.mean(np.abs(old[lane] - source[lane]))
    new_gain = np.mean(np.abs(new[lane] - source[lane]))
    assert new_gain < 0.35 * old_gain, (old_gain, new_gain)
    assert (
        np.mean(new[78:102, edge : edge + 20]) - np.mean(new[78:102, edge - 20 : edge])
        > 30
    )
    np.testing.assert_array_equal(new, render("drive", 118, effects=True))
    np.testing.assert_array_equal(
        old, finish(base, raw, mask, 118, row, [event], cue=("drive", 118 / 60))
    )
    empty = np.zeros_like(mask)
    backdrop = render("drive", 118, effects=True, occupancy=empty)
    energy = backdrop - render("drive", 118, effects=True, occupancy=empty, hits=())
    assert energy[:, : edge - 20].mean() > energy[:, edge + 20 :].mean() + 5
    assert new.max() <= 253 and np.isfinite(new).all()


def test_brush_drive():
    """The white bristles cross an occupied gate and shed paint on recovery."""
    h, w = 180, 320
    raw = np.full((h, w, 3), 76, "uint8")
    tone = raw.astype("f")
    mask = np.full((90, 160), 255, "uint8")
    hit = dict(frame=10, angle=np.pi, x=0.50, y=0.50, strength=1.25)
    reprise = dict(hit, frame=140, replay=True)

    def sample(at, *, shots=(hit, reprise), role="drive", brush=True):
        return finish(
            tone,
            raw,
            mask,
            at,
            (at, 0, 0, 143, 0.51, 28),
            shots,
            cue=(role, at / 60),
            read_contact=True,
            brush=brush,
        )

    for role, at in [("drive", 9), ("grip", 18), ("release", 21)]:
        np.testing.assert_array_equal(
            sample(at, role=role), sample(at, role=role, brush=False)
        )
    hold = sample(85)
    assert np.isfinite(hold).all() and 0 <= hold.min() < hold.max() <= 253
    assert hold.dtype == np.float32
    center = np.s_[74:106, 75:160]
    clear = np.s_[0:50, 260:315]
    assert hold[center].mean() > sample(85, brush=False)[center].mean() + 60
    assert hold[clear].mean() < hold[center].mean() - 90
    assert hold[center].mean() > sample(179)[center].mean() + 60
    vertical = sample(85, shots=[dict(hit, brush_angle=np.pi / 2)])
    assert vertical[134:, 150:170].mean() > hold[134:, 150:170].mean() + 30
    # A hold drifts slowly while particle birth stays locked to the source.
    assert np.abs(sample(87) - hold).mean() < 0.2 * np.abs(sample(12) - hold).mean()
    np.testing.assert_array_equal(hold, sample(85))
    np.testing.assert_array_equal(tone, raw)


def test_engulf():
    """The lens flash must cross the gate then resolve into a readable hold."""
    h, w = 180, 320
    raw = np.full((h, w, 3), 116, "uint8")
    raw[:, 220:245] = 21
    tone = raw.astype("f")
    m = np.full((90, 160), 255, "uint8")
    hit = dict(frame=28, x=0.31, y=0.35, angle=-2.3, strength=1.2)
    replay = dict(hit, frame=148, replay=True)

    def sample(at, whites, *, mode=True, role="drive", shots=(hit, replay)):
        return finish(
            tone,
            raw,
            m,
            at,
            (at, 17, 3.3, 140, whites, 36),
            shots,
            cue=(role, at / 60),
            brush=True,
            engulf=mode,
        )

    peak = sample(30, 0.65)
    hold = sample(92, 0.42)
    clear = sample(184, 0.11)
    dark = np.s_[:100, 222:243]
    light = np.s_[:100, 250:278]
    assert peak.mean() > hold.mean() > clear.mean() + 35
    assert (peak > 200).mean() > (sample(30, 0.65, mode=False) > 200).mean() + 0.26
    assert peak[dark].mean() > hold[dark].mean() + 30
    assert hold[dark].mean() < hold[light].mean() - 44
    assert (
        sample(32, 0.82, role="grip").mean() > sample(32, 0.16, role="grip").mean() + 45
    )
    for role in ("grip", "drive"):
        loose = sample(18, 0.31, role=role, shots=())
        np.testing.assert_array_equal(loose, sample(18, 0.31, role=role))
    np.testing.assert_array_equal(hold, sample(92, 0.42))
    np.testing.assert_array_equal(tone, raw)
    for data in (peak, hold, clear):
        assert np.isfinite(data).all() and data.dtype == np.float32
        assert 0 <= data.min() < data.max() <= 253


if __name__ == "__main__":
    test_exposures()
    test_direction()
    test_sparse_matte()
    test_contact_layer()
    test_brush_drive()
    test_engulf()
    print("OK")
