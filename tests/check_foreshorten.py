"""Run with a mounted Performance.npz and the paired rig measurement JSON."""

import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.foreshorten import apply, counterpose, _world
from operators.impact_lens import _axes, _project
from operators.body_tasks import origins


def check_capture(snapshot, rest):
    with np.load(snapshot) as data:
        tracks = dict(data)
    old = {k: v.copy() for k, v in tracks.items()}
    book = json.loads(Path(rest).read_text(encoding="utf-8-sig"))
    apply(tracks, book)
    time = tracks["time"]
    edited = (time > 735) & (time < 813)
    for k, base in old.items():
        assert np.isfinite(tracks[k]).all()
        if k.startswith("A_") or k.startswith("A:"):
            np.testing.assert_array_equal(tracks[k][~edited], base[~edited])
        else:
            np.testing.assert_array_equal(tracks[k], base)
    bones = {
        k: (par, np.array(v) * book["scale"], np.array(z) * book["scale"])
        for k, (par, v, z) in book["bones"].items()
    }
    R = _world(tracks, "A", bones, edited)
    posed = origins(bones, R, tracks["A_move"][edited] * book["scale"])
    for s in (".L", ".R"):
        for a, b in [
            ("upperarm01", "shoulder"),
            ("lowerarm01", "elbow"),
            ("wrist", "wrist"),
        ]:
            np.testing.assert_allclose(
                posed[a + s], tracks["A:" + b + s][edited], atol=1e-6
            )
    np.testing.assert_allclose(
        (posed["eye.L"] + posed["eye.R"]) * 0.5, tracks["A:eyes"][edited], atol=1e-6
    )
    sample = int(np.searchsorted(time, 777))
    aim = tracks["A:eyes"][sample]

    def project(mark):
        return _project(
            _axes(85, -18, 27),
            tracks["A:" + mark][sample] - aim,
            np.array([0.59, 0.23]),
            0.85,
            0.85 * 30 / 24,
            16 / 9,
        )

    np.testing.assert_allclose(project("wrist.L"), [0.73, 0.76], atol=0.002)
    assert project("hand.L")[1] < project("wrist.L")[1] and project("wrist.R")[0] < 0.28
    before = {k: v.copy() for k, v in tracks.items()}
    counterpose(tracks, book)
    hold = (time >= 779) & (time <= 803)
    for k, row in tracks.items():
        np.testing.assert_array_equal(row[~edited], before[k][~edited])
    for mark in ("eyes", "matrix", "chest", "hip", "foot.L", "foot.R"):
        np.testing.assert_array_equal(tracks["A:" + mark], before["A:" + mark])
    posing = origins(
        bones,
        _world(tracks, "A", bones, edited),
        tracks["A_move"][edited] * book["scale"],
    )
    for side in (".L", ".R"):
        for k, mark in (
            ("wrist", "wrist"),
            ("lowerarm01", "elbow"),
            ("finger3-1", "hand"),
        ):
            np.testing.assert_allclose(
                posing[k + side], tracks["A:" + mark + side][edited], atol=1e-6
            )
        assert (
            min(np.abs(tracks["A_wrist" + side][hold, 0])) >= np.cos(np.pi / 6) - 1.0e-7
        )
    u, v = project("hand.R")
    assert 0.23 < u < 0.49 and 0.04 < v < 0.32
    assert project("wrist.R")[1] < project("shoulder.R")[1]
    assert project("hand.L")[0] > project("wrist.L")[0]
    print("Pose timebase, screen gates, raised hand and FK verified.")


if __name__ == "__main__":
    check_capture(*sys.argv[1:])
