"""Blender-side regression on a posed, unmodified cast. No file saved."""

import os
from time import perf_counter
from operators.contact_corrective import install, response, _surfaces
from pathlib import Path
import numpy as np
import bpy

root = Path(
    os.environ.get(
        "AW_TEST_CAST", Path(__file__).resolve().parents[3] / "productions/Jamie/CA"
    )
)
bpy.ops.wm.open_mainfile(filepath=str(root / "Cast.blend"), load_ui=False)
s = bpy.context.scene
s.frame_set(1)
tracks = dict(np.load(root / "Performance.npz"))
rig = s.objects[s["aw_rival"]]


t = perf_counter()
hits = [
    dict(frame=833, striker="A:hand.R", target="B:ribs", strength=0.88),
    dict(frame=851, striker="A:foot.L", target="B:knee.L", strength=0.93),
    dict(frame=1031, striker="A:hand.R", target="B:chest", strength=0.9),
    dict(frame=1053, striker="A:hand.L", target="B:ribs", strength=0.93),
    dict(frame=1073, striker="A:hand.R", target="B:chin", strength=0.95),
    dict(
        frame=1095, striker="A:hand.L", target="B:chest", strength=0.95, hold_frames=3
    ),
    dict(frame=1155, striker="A:hand.R", target="B:neck", strength=0.46),
    dict(frame=1211, striker="A:hand.R", target="B:ribs", strength=1.10),
    dict(frame=1271, striker="A:shoulder.R", target="B:chest", strength=1.32),
    dict(frame=1279, striker="A:hand.R", target="B:chest", strength=1.44),
]


def sample(obj, f):
    s.frame_set(int((f - 735) // 2) + 1)
    graph = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(graph)
    p = np.empty(len(ev.data.vertices) * 3, "f")
    ev.data.vertices.foreach_get("co", p)
    M = np.asarray(ev.matrix_world)
    return p.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]


def snapshot():
    s.frame_set(229)
    jaw = s.objects[s["aw_face_rig"]].pose.bones["Jaw"]
    face = s.objects[s["aw_expression_cage"]].data.shape_keys
    return np.array(
        [
            *np.asarray(jaw.matrix).flat,
            *(k.value for k in face.key_blocks),
            *np.asarray(rig.pose.bones["spine01"].matrix).flat,
        ]
    )


def modifiers():
    return tuple(
        (o.name, tuple((m.name, m.show_viewport, m.show_render) for m in o.modifiers))
        for o in s.objects
    )


skin = _surfaces(s, "B")[0]
keys = tuple(k.name for k in skin.data.shape_keys.key_blocks)
saved = snapshot()
states = modifiers()
for fps in [24, 30, 60]:
    gain = response(fps, hold=3)
    assert min(gain) < 0 and max(gain) == 1 and gain[0] == gain[-1] == 0
    np.testing.assert_array_equal(gain[1:4], 1)
assert _surfaces(s, "A")[0].name == "Athlete | Body"
before = {
    f: sample(skin, f) for f in [h["frame"] for h in hits] + [735, 1561, 1099, 1105]
}
n = s.frame_current
r = install(s, tracks, hits)
assert s.frame_current == n
assert modifiers() == states
np.testing.assert_allclose(snapshot(), saved, atol=1e-6)
assert tuple(k.name for k in skin.data.shape_keys.key_blocks)[: len(keys)] == keys
print("SOLVED", round(perf_counter() - t, 3), "s")
ev = skin.evaluated_get(bpy.context.evaluated_depsgraph_get())
tri = np.empty(len(ev.data.loop_triangles) * 3, dtype=np.int32)
ev.data.loop_triangles.foreach_get("vertices", tri)
tri = tri.reshape(-1, 3)


def normals(points):
    a, b, c = points[tri].transpose(1, 0, 2)
    return np.cross(b - a, c - a)


for h in r:
    f = h["frame"]
    posed = sample(skin, f)
    delta = posed - before[f]
    a = np.linalg.norm(delta, axis=1) * 1000
    if f == 1271:
        # The older take is a punch. Its shoulder never makes contact.
        assert "skip" in h and a.max() < 0.01
        continue
    assert "skip" not in h, h
    np.testing.assert_allclose(np.linalg.norm(h["normal"]), 1, rtol=1e-5)
    assert skin.name in h["layers"]
    assert 0.44 * h["depth_mm"] < a.max() < 1.1 * h["depth_mm"]
    assert (delta @ h["normal"]).min() * -1000 > 0.44 * h["depth_mm"]
    inverted = np.sum((normals(before[f]) * normals(posed)).sum(1) < -1e-16)
    assert inverted == 0, (f, inverted)
    print(
        f,
        h["target"],
        len(h["layers"]),
        round(a.max(), 3),
        "mm",
        int(inverted),
        "inversions",
        flush=True,
    )
for f in [735, 1561]:
    np.testing.assert_allclose(sample(skin, f), before[f], atol=1e-6)
for f in [1099, 1105]:
    movement = np.linalg.norm(sample(skin, f) - before[f], axis=1)
    assert movement.max() > 0.001
print("OK")
