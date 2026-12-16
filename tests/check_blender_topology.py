from pathlib import Path
import sys
import bpy
import numpy as np

root = Path(__file__).resolve().parents[1] / "operators"
sys.path[:0] = [str(root), str(root / "surface_edit")]
from blender_topology import replace_patch, adaptive_refine  # noqa: E402
from freeform import coons, loft, smooth_loft  # noqa: E402

p, f = coons(
    [[0, 0, 0], [1, 0, 0]],
    [[0, 1, 0], [1, 1, 0]],
    [[0, 0, 0], [0, 1, 0]],
    [[1, 0, 0], [1, 1, 0]],
)
assert f == [(0, 1, 3, 2)] and p[3, 1] == 1
o = bpy.context.object
m = o.data
g = o.vertex_groups.new(name="gradient")
for v in m.vertices:
    g.add([v.index], (v.co.x + 1) / 2, "REPLACE")
for i in range(2):
    m.materials.append(bpy.data.materials.new("mat"))
face = next(f for f in m.polygons if f.normal.z > 0.9)
face.material_index = 1
old = list(face.vertices)
uv = m.uv_layers.active
for loop_id in face.loop_indices:
    uv.data[loop_id].uv = (
        np.array(m.vertices[m.loops[loop_id].vertex_index].co)[:2] + 1
    ) / 2
a = np.array([m.vertices[i].co[:] for i in old])
b = a * [0.5, 0.5, 1]
q, t = loft([a, b])
t.append((4, 5, 6, 7))
r = q.copy()
q[4:, 2] += 0.4
stitch = dict(enumerate(old))


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("expected rejection")


reject(lambda: replace_patch(m, [face.index], q, [s[::-1] for s in t], stitch, rest=r))
reject(lambda: replace_patch(m, [face.index], q, t, stitch, max_distance=0.01))
assert len(m.vertices) == 8
info = replace_patch(m, [face.index], q, t, stitch, rest=r)
print(info)
assert len(m.vertices) == 12 and len(m.polygons) == 10


def check():
    assert not m.validate()
    for v in m.vertices:
        assert abs(g.weight(v.index) - (v.co.x + 1) / 2) < 1e-5
    for face in m.polygons:
        if face.center.z > 1.001:
            assert face.material_index == 1
            for loop_id in face.loop_indices:
                co = np.array(m.vertices[m.loops[loop_id].vertex_index].co)
                assert np.allclose(
                    m.uv_layers.active.data[loop_id].uv, (co[:2] + 1) / 2, atol=1e-5
                )


check()
reject(lambda: adaptive_refine(m, target=0.1, budget=12))
assert len(m.vertices) == 12
print(
    adaptive_refine(
        m, target=2.1, signal=[4 * (v.co.z > 1) for v in m.vertices], curvature=0
    )
)
assert len(m.vertices) > 12 and sum(v.co.z < -0.99 for v in m.vertices) == 4
check()
print("PASS")

# Replace a band crossing the longitudinal UV seam and an existing material boundary.
N = 16
angle = np.arange(N) * 2 * np.pi / N


def ring(z, r=1.0):
    return np.c_[r * np.cos(angle), r * np.sin(angle), np.full(N, z)]


points, faces = loft([ring(z) for z in range(5)], cap=True)
m = bpy.data.meshes.new("Band")
m.from_pydata(points.tolist(), [], faces)
m.update()
for i in range(2):
    m.materials.append(bpy.data.materials.new("band"))
uv = m.uv_layers.new()
attr = m.attributes.new("height", "FLOAT", "POINT")
for i, v in enumerate(m.vertices):
    attr.data[i].value = v.co.z
for f in list(m.polygons)[: 4 * N]:
    j = f.index % N
    f.material_index = int(f.center.z > 2)
    for loop_id, u in zip(f.loop_indices, [j, j + 1, j + 1, j]):
        uv.data[loop_id].uv = (
            u / N,
            m.vertices[m.loops[loop_id].vertex_index].co.z / 4,
        )
zs = np.linspace(1, 3, 7)
q, t = loft([ring(z, 1 + 0.15 * np.sin((z - 1) * np.pi / 2)) for z in zs])
r, _ = loft([ring(z) for z in zs])
stitch = {i + row * N: i + old * N for row, old in [(0, 1), (6, 3)] for i in range(N)}
info = replace_patch(m, range(N, 3 * N), q, t, stitch, rest=r, max_distance=0.05)
print(info["removed"], info["added"], len(m.vertices))
assert len(m.vertices) == 9 * N and not m.validate()
for i, j in enumerate(info["vertex_ids"]):
    assert np.allclose(m.vertices[j].co, q[i], atol=1e-6)
for i, v in enumerate(m.vertices):
    assert abs(m.attributes["height"].data[i].value - v.co.z) < 1e-5
for f in m.polygons:
    if len(f.vertices) != 4:
        continue
    assert f.material_index == int(f.center.z > 2)
    u = [m.uv_layers.active.data[loop_id].uv.x for loop_id in f.loop_indices]
    assert abs(max(u) - min(u) - 1 / N) < 1e-5, (f.index, u)
print("band PASS")


stations = np.array([ring(0), ring(1, 1.5), ring(2)])
v, faces, rest = smooth_loft(stations, steps=16)
assert np.allclose(v.reshape(-1, N, 3)[::16], stations)
assert np.allclose(rest[8 * N], [1.25, 0, 0.5])
assert abs(v[17 * N, 0] - 2 * v[16 * N, 0] + v[15 * N, 0]) < 0.01
assert any(e.use_seam for e in m.edges)
assert adaptive_refine(m, target=1.2, curvature=2.0, levels=1)["split_edges"]
print("smooth and curvature PASS")
