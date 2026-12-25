"""A fresh two-hand rig with known projected landmarks, no take or scene files."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from operators.body_tasks import origins
from operators.foreshorten import _world
from operators.gesture_window import fit_window
from operators.hand_arc import _skeleton
from operators.hand_projection import _gate, _project


def rig():
    clock = np.arange(9) / 4
    bones = {"root": (None, [0, 0, 0.9], [0, 0, 1])}

    def link(k, parent, tail):
        bones[k] = (parent, bones[parent][2], tail)
        return k

    parent = "root"
    for i in range(5, 0, -1):
        parent = link(f"spine{i:02}", parent, [0, 0, 1 + 0.08 * (6 - i)])
    for i, k in enumerate(["neck01", "neck02", "neck03", "head"]):
        parent = link(k, parent, [0, 0, 1.46 + 0.06 * i])
    for s, sign in ((".L", 1), (".R", -1)):
        p = link("clavicle" + s, "spine01", [0.18 * sign, 0, 1.4])
        p = link("upperarm01" + s, p, [0.28 * sign, -0.2, 1.26])
        p = link("lowerarm01" + s, p, [0.30 * sign, -0.33, 1.315])
        p = link("lowerarm02" + s, p, [0.32 * sign, -0.46, 1.37])
        wrist = link("wrist" + s, p, [0.34 * sign, -0.46, 1.37])
        for j in range(1, 6):
            y = -0.46 + (3 - j) * 0.021
            p = link(f"palm{j}" + s, wrist, [0.40 * sign, y, 1.37])
            for i, x in enumerate((0.444, 0.47, 0.49), 1):
                p = link(f"finger{j}-{i}" + s, p, [x * sign, y, 1.37])
    tracks = {"A_" + k: np.tile([1.0, 0.0, 0.0, 0.0], (len(clock), 1)) for k in bones}
    tracks["time"] = clock
    tracks["A_move"] = np.zeros((len(clock), 3))
    tracks["A:eyes"] = np.tile([0.0, -0.08, 1.6], (len(clock), 1))
    tracks["A:tips.L"] = np.tile([0.49, -0.46, 1.37], (len(clock), 1))
    rows = np.tile([0.0, 0, -1.55, 1.4, 0, 0, 1.4, 42, 0], (len(clock), 1))
    rows[:, 0] = clock
    return tracks, {"scale": 1.0, "bones": bones}, rows


def project(t, rest, rows, i, s):
    b = _skeleton(rest)
    rot = _world(t, "A", b, [i])
    p = origins(b, rot, t["A_move"][[i]])
    last = "finger3-3" + s
    tip = p[last] + rot[last] @ (b[last][2] - b[last][1])
    points = {
        "eyes": t["A:eyes"][[i]],
        "elbow" + s: p["lowerarm01" + s],
        "wrist" + s: p["wrist" + s],
        "hand" + s: p["finger3-1" + s],
        "finger3.pip" + s: p["finger3-2" + s],
        "finger3.dip" + s: p[last],
        "finger3.tip" + s: tip,
    }
    m = _gate(rows[[i]])[0]
    uv = {
        k: (*_project(m @ (v[0] - rows[i, 1:4]), rows[i, 7] / 24, 16 / 9), 3.0)
        for k, v in points.items()
    }
    return uv, tip[0]


@pytest.mark.parametrize("s", [".L", ".R"])
def test_sparse_finger_fit_measured_from_written_bones(s):
    t, rest, rows = rig()
    target, _, _ = rig()
    for link, bend in enumerate([15, 38, 24], 1):
        q = Rotation.from_euler("y", -bend if s == ".L" else bend, degrees=True)
        target[f"A_finger3-{link}" + s][:] = q.as_quat()[[3, 0, 1, 2]]
    # Incoming sparse motion need not have distal keys on either hand.
    del t["A_finger3-3" + s], t["A_finger5-3.R"]
    initial = {k: v.copy() for k, v in t.items()}
    goal, _ = project(target, rest, rows, 2, s)
    out, report = fit_window(
        t, rest, rows, {x: {"marks": goal} for x in (0.5, 0.75)}, window=(0.25, 1.5)
    )
    assert set(report) == {0.5, 0.75}
    for i in (2, 3):
        actual, tip = project(t, rest, out, i, s)
        errors = report[t["time"][i]]["residuals"]
        for k, dest in goal.items():
            measured = np.linalg.norm(
                (np.array(actual[k][:2]) - dest[:2]) * [16 / 9, 1]
            )
            assert errors[k][1] == pytest.approx(measured, abs=1e-9)
            assert measured < 0.003, (k, errors[k])
        assert errors["finger3.tip" + s][0] > 0.08
        if s == ".L":
            np.testing.assert_allclose(t["A:tips.L"][i], tip, atol=1e-9)
    assert "A_finger5-3.R" not in t
    off = (t["time"] <= 0.25) | (t["time"] >= 1.5)
    np.testing.assert_array_equal(out[off], rows[off])
    for k, old in initial.items():
        np.testing.assert_array_equal(t[k][off], old[off])
        if k.startswith("A_finger") and not (
            k.startswith("A_finger3-") and k.endswith(s)
        ):
            np.testing.assert_array_equal(t[k], old)


def test_conflicting_landmarks_preserve_locked_hand_and_report_guard():
    t, rest, rows = rig()
    goal, _ = project(t, rest, rows, 3, ".L")
    # Two observations of the very same point. The heavily weighted one
    # must not silently pull the accurate one across the image.
    u, v, _ = goal["hand.L"]
    goal["finger3.base.L"] = (u - 0.05, v + 0.04, 100)
    target, _, _ = rig()
    for link, bend in enumerate([15, 38, 24], 1):
        q = Rotation.from_euler("y", bend, degrees=True)
        target[f"A_finger3-{link}.R"][:] = q.as_quat()[[3, 0, 1, 2]]
    goal.update(project(target, rest, rows, 3, ".R")[0])
    out, report = fit_window(
        t,
        rest,
        rows,
        {0.75: {"marks": goal}},
        window=(0, 2),
        free_hands=("R",),
        max_regression=0.001,
    )
    assert "hand.L" in report[0.75]["guarded"]
    old, new = report[0.75]["residuals"]["finger3.tip.R"]
    assert old > 0.08 and new < 0.001
    for old, new in report[0.75]["residuals"].values():
        assert new <= old + 0.001001
    for k in t:
        if k.startswith("A_finger") and k.endswith(".L"):
            assert np.all(t[k] == [1.0, 0.0, 0.0, 0.0])
    assert np.all(np.isfinite(out))


def test_no_finger_observations_keep_local_motion_and_sparse_keys():
    t, rest, rows = rig()
    del t["A_finger5-3.L"]
    del t["A_root"]
    t["A:hip"] = np.tile([0.0, 0.0, 0.9], (len(rows), 1))
    t["A_finger3-2.L"][:] = Rotation.from_euler("y", -33, degrees=True).as_quat()[
        [3, 0, 1, 2]
    ]
    initial = {k: v.copy() for k, v in t.items() if k.startswith("A_finger")}
    goal, _ = project(t, rest, rows, 3, ".L")
    goal = {k: v for k, v in goal.items() if not k.startswith("finger")}
    goal["wrist.L"] = (goal["wrist.L"][0] - 0.01, goal["wrist.L"][1], 5.0)
    _, report = fit_window(t, rest, rows, {0.75: {"marks": goal}}, window=(0, 2))
    assert len(report[0.75]["delta"]) == 27
    assert "A_finger5-3.L" not in t
    for k, old in initial.items():
        np.testing.assert_array_equal(old, t[k])


def test_bad_observation_does_not_partially_write_tracks():
    t, rest, rows = rig()
    old = {k: v.copy() for k, v in t.items()}
    goal, _ = project(t, rest, rows, 2, ".L")
    goal["finger3.tip.L"] = (0.9, 0.36, 1.0)
    with pytest.raises(ValueError, match="four finite"):
        fit_window(
            t, rest, rows, {0.5: {"marks": goal}, 0.75: {"marks": {}}}, window=(0, 2)
        )
    assert set(t) == set(old)
    for k in old:
        np.testing.assert_array_equal(t[k], old[k])


@pytest.mark.skipif(not os.getenv("ANIMWEAVER_BLENDER"), reason="needs Blender")
def test_gesture_bake_matches_actual_camera(tmp_path):
    """Round trip the carrier via Blender's own rig and film gate."""
    t, rest, rows = rig()
    rows[:, 8] = np.linspace(-0.22, 0.23, len(rows))
    rows[:, 1] = 0.08 * np.sin(4 * t["time"])
    rows[:, 7] = np.linspace(38, 42, len(rows))
    goal = {}
    for i in (2, 3, 5):
        target, _, _ = rig()
        marks = {}
        for s, amount in ((".L", -i / 5), (".R", 1.1 - i / 10)):
            for j, d in enumerate([15, 38, 24], 1):
                q = Rotation.from_euler("y", amount * d, degrees=True)
                target[f"A_finger3-{j}" + s][:] = q.as_quat()[[3, 0, 1, 2]]
            marks.update(project(target, rest, rows, i, s)[0])
        goal[t["time"][i]] = {"marks": marks}
    out, _ = fit_window(t, rest, rows, goal, window=(0.25, 1.5))
    expected = []
    for i, time in enumerate(t["time"]):
        for s in (".L", ".R"):
            points, tip = project(t, rest, out, i, s)
            expected.append([time, s, tip.tolist(), points["finger3.tip" + s][:2]])
    (tmp_path / "data.json").write_text(json.dumps([rest, out.tolist(), expected]))
    np.savez(tmp_path / "poses.npz", **t)
    subprocess.run(
        [
            os.environ["ANIMWEAVER_BLENDER"],
            "--background",
            "--factory-startup",
            "--threads",
            "2",
            "--python-exit-code",
            "1",
            "--python",
            str(Path(__file__).with_name("check_gesture_bake.py")),
            "--",
            str(tmp_path),
        ],
        check=True,
        timeout=90,
    )
