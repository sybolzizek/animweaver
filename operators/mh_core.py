"""MakeHuman core OBJ, additive targets, mhskel joint markers and mhw skin weights."""

import json
from pathlib import Path
import numpy as np


def read_core(folder, targets=()):
    d = Path(folder)
    verts = []
    faces = []
    group = ""
    for line in (d / "base.obj").read_text(encoding="utf8").splitlines():
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:]])
        elif line.startswith("g "):
            group = line.split()[1]
        elif group == "body" and line.startswith("f "):
            faces.append([int(x.split("/")[0]) - 1 for x in line.split()[1:]])
    p = np.array(verts)
    for file, weight in targets:
        a = np.loadtxt(d / file, ndmin=2)
        p[a[:, 0].astype(int)] += weight * a[:, 1:]
    idx = np.unique(np.concatenate(faces))
    rev = np.full(len(p), -1)
    rev[idx] = np.arange(len(idx))
    p = p[:, [0, 2, 1]] * [0.1, -0.1, 0.1]
    p[:, 2] -= p[idx, 2].min()
    rig = json.loads((d / "default.mhskel").read_text(encoding="utf8"))
    bones = {
        k: (v["parent"], *[p[rig["joints"][v[j]]].mean(0) for j in ("head", "tail")])
        for k, v in rig["bones"].items()
    }
    raw = json.loads((d / "default_weights.mhw").read_text(encoding="utf8"))["weights"]
    weights = {}
    for k, rows in raw.items():
        if not rows:
            continue
        ids, w = np.array(rows).T
        a = np.zeros(len(p))
        a[ids.astype(int)] = w
        if a[idx].any():
            weights[k] = a[idx]
    return p[idx], [rev[f].tolist() for f in faces], bones, weights


def build_core(folder, targets=(), *, prepare=None):
    import bpy
    from .costume_bind import bind

    p, f, bones, weights = read_core(folder, targets)
    if prepare is not None:
        prepare(p, bones, weights)
    if (np.sum(list(weights.values()), 0) <= 0).any():
        raise ValueError("unweighted body vertices")
    ad = bpy.data.armatures.new("Skeleton")
    rig = bpy.data.objects.new("Skeleton", ad)
    bpy.context.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    for name, (_, h, t) in bones.items():
        e = ad.edit_bones.new(name)
        e.head = h
        e.tail = t
    for name, (parent, _, _) in bones.items():
        if parent:
            ad.edit_bones[name].parent = ad.edit_bones[parent]
    bpy.ops.object.mode_set(mode="OBJECT")
    m = bpy.data.meshes.new("Continuous body")
    m.from_pydata(p.tolist(), [], f)
    m.update()
    m.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    obj = bpy.data.objects.new("Body", m)
    bpy.context.collection.objects.link(obj)
    bind(obj, rig, weights)
    return obj, rig


def body_mix(
    folder, *, muscle=0.0, weight=0.0, female=0.0, senior=0.0, ancestry="asian"
):
    """Interpolate MakeHuman adult macro cells, preserving helper joint displacements."""
    if not (
        -1 <= muscle <= 1
        and -1 <= weight <= 1
        and 0 <= female <= 1
        and 0 <= senior <= 1
    ):
        raise ValueError("Expected signed muscle/weight and unit female/senior factors")

    def axis(x):
        return (("min", max(-x, 0)), ("average", 1 - abs(x)), ("max", max(x, 0)))

    def locate(name):
        for path in (Path(name + ".target"), Path("macrodetails") / (name + ".target")):
            if (Path(folder) / path).is_file():
                return str(path)
        raise FileNotFoundError(name)

    out = []
    for sex, s in (("male", 1 - female), ("female", female)):
        for age, a in (("young", 1 - senior), ("old", senior)):
            if not s * a:
                continue
            stem = sex + "-" + age
            out.append((locate(ancestry + "-" + stem), s * a))
            for m, i in axis(muscle):
                for w, j in axis(weight):
                    if i * j and (m, w) != ("average", "average"):
                        out.append(
                            (
                                locate(f"universal-{stem}-{m}muscle-{w}weight"),
                                s * a * i * j,
                            )
                        )
    return out


def follow_segments(rig, source, frames, *, bindings=None):
    """Transfer Rigify segment directions to separately registered MakeHuman bones.
    Use rest-space shortest swing for bind-axis correction and retain captured twist.
    Root translation is omitted. Ground the resulting pose separately.
    """
    import bpy
    from .tissue_rig import BINDINGS, LEG_BINDINGS
    from .blender_motion import _linear

    if bindings is None:
        bindings = {**BINDINGS, **LEG_BINDINGS}
    pb = rig.pose.bones
    refs = {k: source.pose.bones["DEF-" + v] for k, v in bindings.items()}
    corrections = {}
    for k, bone in refs.items():
        dst = pb[k].bone
        direction = dst.vector
        if k.startswith(("upperarm01", "lowerarm01", "upperleg01", "lowerleg01")):
            direction = pb[k.replace("01.", "02.")].bone.tail_local - dst.head_local
            corrections[k] = direction.rotation_difference(
                bone.bone.tail_local - bone.bone.head_local
            )
    prev = {}
    for f in frames:
        bpy.context.scene.frame_set(f)
        deltas = {}
        for bone in sorted(pb, key=lambda x: len(x.parent_recursive)):
            key = bone.name
            parent = deltas[bone.parent.name] if bone.parent else None
            if key not in refs:
                deltas[key] = parent
                continue
            ref = refs[key]
            q = (ref.matrix @ ref.bone.matrix_local.inverted()).to_quaternion()
            if key in corrections:
                q = q @ corrections[key]
            deltas[key] = q
            local = bone.bone.matrix_local.to_quaternion()
            v = local.inverted() @ (parent.inverted() @ q if parent else q) @ local
            if key in prev and prev[key].dot(v) < 0:
                v.negate()
            prev[key] = v.copy()
            bone.rotation_mode = "QUATERNION"
            bone.rotation_quaternion = v
            bone.keyframe_insert("rotation_quaternion", frame=f)
    _linear(rig.animation_data.action)


def bake_task(mesh, rig, take):
    """Apply a registered body task. Preserve bone hierarchy and bind weights."""
    from mathutils import Quaternion, Vector
    from .blender_motion import _linear

    n = len(take["move"])
    base = np.array([v.co[:] for v in mesh.data.vertices])
    mesh.shape_key_add(name="Basis")
    closures = (
        [("Hand closure" + side, take["grip" + side], take.get("curl" + side, take["close" + side]))
         for side in (".L", ".R")]
        if "close.L" in take else [("Hand closure", take["grip"], take["close"])]
    )
    for name, field, values in [
        ("Regional mass", take["region"], None),
        *closures,
        ("Follow", take["soft"][:, None] * [0, 0, 1], take["lag"]),
    ]:
        key = mesh.shape_key_add(name=name, from_mix=False)
        key.data.foreach_set("co", np.ascontiguousarray(base + field, "f").ravel())
        key.slider_min = -1
        if values is None:
            key.value = 1
        else:
            for f, x in enumerate(values, 1):
                key.value = x
                key.keyframe_insert("value", frame=f)
    for k in take:
        if k not in rig.pose.bones:
            continue
        pb = rig.pose.bones[k]
        q = pb.bone.matrix_local.to_quaternion()
        inv = q.inverted()
        pb.rotation_mode = "QUATERNION"
        for i, v in enumerate(take[k]):
            pb.rotation_quaternion = inv @ Quaternion(v) @ q
            pb.keyframe_insert("rotation_quaternion", frame=i + 1)
            if k == "root":
                pb.location = inv @ Vector(take["move"][i])
                pb.keyframe_insert("location", frame=i + 1)
    for obj in [rig, mesh.data.shape_keys]:
        _linear(obj.animation_data.action)
    return n
