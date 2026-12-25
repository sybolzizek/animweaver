"""Plain NumPy fit plus an evaluated moving-target test in background Blender."""

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.pad_contact import project, solve


def digits():
    # Wrist on the origin. Four finger paths have different lengths and a
    # slight initial curl. The thumb is deliberately shorter than the rest.
    hand = np.zeros((5, 4, 3))
    hand[:, :, 0] = [0.087, 0.122, 0.147, 0.166]
    hand[:, :, 1] = np.arange(2, -3, -1)[:, None] * 0.018
    hand[:, :, 2] = [0, -0.004, -0.015, -0.027]
    hand[0, :, 0] *= 0.68
    hand[-1, :, 0] *= 0.89
    return hand


def test_plane():
    w = np.zeros(3)
    hand = digits()
    pads = hand[:, 3] + [0, 0, -0.005]

    def clearance(point):
        return np.array([0.0, 0.0, 1.0]), point[2] + 0.049

    axes, pivots, q, gaps = solve(w, hand, pads, clearance)
    assert len(gaps) == 4 and max(abs(x) for x in gaps.values()) < 0.002
    assert np.isfinite(axes).all() and np.isfinite(pivots).all()
    assert np.max(abs(q)) < np.radians(26)
    shift = np.array([0.45, 0.54, 0.34])
    _, _, q2, gaps2 = solve(
        w + shift, hand + shift, pads + shift, lambda v: clearance(v - shift)
    )
    np.testing.assert_allclose(q, q2, atol=1.0e-6)
    assert gaps.keys() == gaps2.keys()
    # No mesh samples must be a pass-through.
    _, _, idle, missing = solve(w, hand, pads[:0], clearance)
    assert not idle.any() and not missing


def check_bake():
    import bpy

    scene = bpy.context.scene
    chains = digits()
    bpy.ops.object.armature_add(enter_editmode=True)
    rig = bpy.context.object
    bones = rig.data.edit_bones
    wrist = bones[0]
    wrist.name = "wrist.L"
    wrist.tail = (0.06, 0, 0)
    for d, chain in enumerate(chains, 1):
        parent = wrist
        for j, (a, b) in enumerate(zip(chain, chain[1:]), 1):
            bone = bones.new(f"finger{d}-{j}.L")
            bone.head, bone.tail, bone.parent = a, b, parent
            parent = bone
    bpy.ops.object.mode_set(mode="OBJECT")

    # The leading vertex is outside the search window. A change from box-local
    # to full-hand indices must not assign this point to an active pad.
    pads = chains[:, 3, None] + [
        [0, 0, -0.005],
        [-0.001, 0.002, -0.003],
        [0.001, -0.002, -0.003],
    ]
    mesh = bpy.data.meshes.new("Pad triangles")
    faces = [(1 + 3 * i, 2 + 3 * i, 3 + 3 * i) for i in range(5)]
    mesh.from_pydata([(2, 2, 2), *pads.reshape(-1, 3)], [], faces)
    hand = bpy.data.objects.new("Skinned fingertips", mesh)
    scene.collection.objects.link(hand)
    for d, ids in enumerate(faces, 1):
        hand.vertex_groups.new(name=f"finger{d}-3.L").add(ids, 1, "REPLACE")
    hand.modifiers.new("Armature", "ARMATURE").object = rig

    bpy.ops.mesh.primitive_plane_add(size=1)
    target = bpy.context.object
    target.scale.x = -1  # reflected geometry still has its outward normal up
    frames = np.arange(1, 6)
    for f, z in zip(frames, [-0.049, -0.051, -0.033, -0.047, -0.052]):
        target.location.z = z
        target.keyframe_insert(data_path="location", frame=int(f))

    def independent():
        graph = bpy.context.evaluated_depsgraph_get()
        obj = hand.evaluated_get(graph)
        plane = target.evaluated_get(graph).matrix_world.translation.z
        return {
            d: 1000
            * (min((obj.matrix_world @ obj.data.vertices[i].co).z for i in ids) - plane)
            for d, ids in enumerate(faces)
            if d
        }

    scene.frame_set(4, subframe=0.375)
    weights = [0, 0.75, 1, 0.75, 0]
    report = project(
        scene, rig, hand, target, frames, weights, details=True, max_penetration_mm=None
    )
    assert (scene.frame_current, scene.frame_subframe) == (4, 0.375)
    for f, amount in zip(frames, weights):
        scene.frame_set(int(f))
        row = report[f]
        assert row["influence"] == amount and not row["missing"]
        for digit, gap in independent().items():
            assert abs(gap - row["measured_mm"][digit]) <= 0.051
        if not amount:
            assert row["measured_mm"] == row["baseline_mm"]
            assert row["candidate_mm"] != row["measured_mm"]
    assert report[3]["measured_mm"] != report[3]["candidate_mm"]
    assert report[2]["measured_mm"] != report[2]["baseline_mm"]
    default = project(scene, rig, hand, target, frames, np.zeros(5))
    assert default == {k: r["measured_mm"] for k, r in report.items()}

    def reset_pose():
        rig.animation_data_clear()
        for bone in rig.pose.bones:
            bone.rotation_quaternion.identity()

    reset_pose()
    scene.frame_set(-3, subframe=0.625)
    guarded = project(scene, rig, hand, target, frames, weights, details=True)
    assert scene.frame_current + scene.frame_subframe == -2.375
    assert guarded[3]["guarded"] == [1, 2, 3, 4]
    assert guarded[3]["smoothed_mm"] == report[3]["measured_mm"]
    assert guarded[3]["applied_influence"] == 1
    for f in frames:
        scene.frame_set(int(f))
        if f != 3:
            assert not guarded[f]["guarded"]
            assert guarded[f]["measured_mm"] == report[f]["measured_mm"]
        for d, gap in independent().items():
            assert gap >= -0.1 and abs(gap - guarded[f]["measured_mm"][d]) <= 0.051
    print("Weight 0, candidate and measured (mm)", report[1])
    print("Moving contact, before and after guard (mm)", guarded[3])

    # Two deformation passes defeat even the unsmoothed candidate. The guard
    # must restore the captured pose rather than trust the predicted clearance.
    reset_pose()
    hand.modifiers.new("Extra skin deformation", "ARMATURE").object = rig
    rejected = project(
        scene, rig, hand, target, frames, [1] * 5, details=True, max_penetration_mm=0
    )
    assert rejected[1]["guarded"] and rejected[1]["applied_influence"] == 0
    assert rejected[1]["measured_mm"] == rejected[1]["baseline_mm"]
    print("Rejected overcorrection (mm)", rejected[1])
    scene.frame_set(-3, subframe=0.375)
    with np.testing.assert_raises(KeyError):
        project(scene, rig, hand, target, frames, weights, side="R")
    assert scene.frame_current + scene.frame_subframe == -2.625


if __name__ == "__main__":
    test_plane()
    if "bpy" in sys.modules:
        check_bake()
    print("Pad contact OK")
