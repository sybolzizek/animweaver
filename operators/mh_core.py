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


def build_core(folder, targets=()):
    import bpy
    from .costume_bind import bind

    p, f, bones, weights = read_core(folder, targets)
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
