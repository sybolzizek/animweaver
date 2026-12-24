"""Validate the fitted arm against evaluated mesh and bone endpoints.
Use the local numerical Python from root, pass --mesh for a read-only Blender probe.
Set AW_FINGER_HOOK=1 for the full metacarpal and thumb articulation pass.
"""

from pathlib import Path
import numpy as np
import os
import sys
import json

repo = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(repo / "media-tools/reference-materials"))
root = repo / "productions/Jamie"


def measure():
    import bpy
    from mathutils.bvhtree import BVHTree
    from operators.partner_capture import drive

    file = Path(os.environ.get("AW_DUET", root / "Jamie-Critical.blend"))
    bpy.ops.wm.open_mainfile(filepath=str(file), load_ui=False)
    s = bpy.context.scene
    q = dict(np.load(os.environ["AW_GRIP_TRACK"]))
    rig = s.objects[s["aw_actor"]]
    if os.environ.get("AW_FINGER_HOOK"):
        skin = s.objects["Athlete | Body"]
        weighted = {
            g.group for v in skin.data.vertices for g in v.groups if g.weight > 0.08
        }
        for name in [f"metacarpal{i}.L" for i in range(1, 5)] + [
            f"finger{d}-{j}.L" for d in range(1, 6) for j in range(1, 4)
        ]:
            assert (
                skin.vertex_groups[name].index in weighted
                and rig.pose.bones[name].bone.use_deform
            )
            assert "A_" + name in q
    drive(s, rig, q, "A", (q["time"] - 735) / 2 + 1)
    for k in range(len(q["time"])):
        s.frame_set(int((q["time"][k] - 735) / 2 + 1))
        g = bpy.context.evaluated_depsgraph_get()
        obj = bpy.data.objects["Rival | Body"].evaluated_get(g)
        p = np.array([obj.matrix_world @ v.co for v in obj.data.vertices])
        tree = BVHTree.FromPolygons(p, [tuple(f.vertices) for f in obj.data.polygons])
        palm = rig.matrix_world @ rig.pose.bones["finger3-1.L"].head
        tip = rig.matrix_world @ rig.pose.bones["finger3-3.L"].tail
        for mark, loc in [("hand", palm), ("tips", tip)]:
            np.testing.assert_allclose(q["A:" + mark + ".L"][k], loc, atol=0.003)

        def depth(pos):
            a, b, _, d = tree.find_nearest(pos)
            return round(float(1000 * d * np.sign(b.dot(pos - a))), 1)

        clearances = np.array(
            [
                [
                    depth(rig.matrix_world @ (rig.pose.bones[f"finger{d}-{i}.L"].tail))
                    for i in range(1, 4)
                ]
                for d in range(1, 6)
            ]
        )
        if not os.environ.get("AW_FINGER_HOOK") and 1139 <= q["time"][k] <= 1213:
            assert clearances[0].min() > 8, clearances
            assert np.all((clearances[1:4, -1] > 0) & (clearances[1:4, -1] < 20)), (
                clearances
            )
        if os.environ.get("AW_FINGER_HOOK") and 1139 <= q["time"][k] <= 1213:
            assert clearances[0].min() > 8, clearances
            assert np.all((clearances[1:3, -1] > 0) & (clearances[1:3, -1] < 15)), (
                clearances
            )
            ends = np.array(
                [
                    rig.matrix_world @ rig.pose.bones[f"finger{d}-3.L"].tail
                    for d in range(2, 6)
                ]
            )
            assert np.min(np.linalg.norm(np.diff(ends, axis=0), axis=1)) > 0.020
        print(
            "Frame",
            q["time"][k],
            "palm and joint clearance in mm",
            depth(palm),
            clearances.tolist(),
        )
    print("OK")


def test_pose():
    import subprocess
    import tempfile
    from operators.surface_grip import apply, articulate

    rest = json.loads((root / "CA/rest.json").read_text())
    art = bool(os.environ.get("AW_FINGER_HOOK"))
    q = dict(np.load(root / ("Sightline" if art else "Coverage") / "Performance.npz"))
    baseline = {k: v.copy() for k, v in q.items()}
    (articulate if art else apply)(q, rest)
    t = q["time"]
    outside = (t < 1131) | (t > 1233)
    assert np.all(q["A:tips.L"][~outside, 2] < q["A:hand.L"][~outside, 2])
    assert not np.any(q["A_finger1-1.L"][outside, 1:])
    for k, v in baseline.items():
        np.testing.assert_array_equal(v[outside], q[k][outside])
    for a, b in [("shoulder", "elbow"), ("elbow", "wrist"), ("wrist", "hand")]:

        def span(p):
            return np.linalg.norm(p["A:" + a + ".L"] - p["A:" + b + ".L"], axis=1)

        np.testing.assert_allclose(span(q), span(baseline), atol=1e-6)
    if "--mesh" in sys.argv:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "grip.npz"
            np.savez(
                path,
                **{
                    k: v[np.isin(t, [1131, 1139, 1191, 1213, 1233])]
                    for k, v in q.items()
                },
            )
            subprocess.run(
                [str(repo / "aw.cmd"), "blender", str(Path(__file__).resolve())],
                check=True,
                env=dict(os.environ, AW_GRIP_TRACK=str(path)),
            )


if __name__ == "__main__":
    if os.environ.get("AW_GRIP_TRACK"):
        measure()
    else:
        test_pose()
