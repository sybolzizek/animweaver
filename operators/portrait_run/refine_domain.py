"""Produce an adaptive UV solve domain from a copy of the rig's subdivided skin."""

import sys
from pathlib import Path
import numpy as np
import bpy
import bmesh

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "surface_edit"))
from blender_topology import adaptive_refine


def xyz(mesh):
    p = np.empty((len(mesh.vertices), 3), "f")
    mesh.vertices.foreach_get("co", p.ravel())
    return p.astype(float)


def domain(d):
    z = np.load(d / "mesh.npz")
    skin = z["faces"].max(1) < 3931
    me = bpy.data.meshes.new("Surface solve")
    me.from_pydata(z["vertices"][:3931].tolist(), [], z["faces"][skin].tolist())
    uv = me.uv_layers.new(name="FLAME")
    uv.data.foreach_set(
        "uv", np.ascontiguousarray(np.load(d / "atlas.npz")["uv"][skin], "f").ravel()
    )
    me.update()
    obj = bpy.data.objects.new("Domain", me)
    bpy.context.collection.objects.link(obj)
    sub = obj.modifiers.new("Smooth", "SUBSURF")
    sub.levels = 1
    bpy.context.view_layer.update()
    mesh = bpy.data.meshes.new_from_object(
        obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    )
    p = xyz(mesh)
    x, y, z = p.T
    signal = (
        np.clip((z + 7) / 40, 0, 1)
        * np.clip((y + 96) / 20, 0, 1)
        * np.clip((78 - y) / 15, 0, 1)
    )
    stats = adaptive_refine(
        mesh,
        signal=signal * 1.45,
        target=3.05,
        levels=2,
        curvature=1.65,
        budget=150000,
        signal_only=True,
    )
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.triangulate(bm, faces=list(bm.faces))
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()
    pts = xyz(mesh)
    faces = np.empty((len(mesh.polygons), 3), "i")
    mesh.polygons.foreach_get("vertices", faces.ravel())
    uv = np.empty((len(mesh.loops), 2), "f")
    mesh.uv_layers["FLAME"].data.foreach_get("uv", uv.ravel())
    np.savez(
        d / "domain.npz",
        p=pts,
        f=faces,
        uv=uv.reshape(-1, 3, 2),
        splits=stats["split_edges"],
        initial=len(p),
    )
    print(d.name, stats)


for directory in sys.argv[sys.argv.index("--") + 1 :]:
    domain(Path(directory))
