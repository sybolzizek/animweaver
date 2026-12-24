"""Headless inspection and assembly of native assets. Invoked by the CLI."""

import json
import os
from pathlib import Path
import sys


def inventory(scene):
    import bpy

    objects = []
    for obj in scene.objects:
        if obj.type not in {"ARMATURE", "MESH", "CURVES", "CURVE", "EMPTY"}:
            continue
        record = dict(
            name=obj.name,
            type=obj.type,
            part=obj.get("aw_part"),
            parent=obj.parent.name if obj.parent else None,
        )
        if obj.type == "ARMATURE":
            record["bones"] = list(obj.data.bones.keys())
        elif obj.type != "EMPTY":
            rig = obj.find_armature()
            record.update(
                rig=rig.name if rig else None,
                materials=[
                    s.material.name if s.material else None for s in obj.material_slots
                ],
                modifiers=[m.type for m in obj.modifiers],
            )
            if obj.type == "MESH":
                record["vertices"] = len(obj.data.vertices)
            if obj.type == "CURVES":
                record["strands"] = len(obj.data.curves)
        objects.append(record)
    return dict(
        kind="blend",
        frames=[scene.frame_start, scene.frame_end],
        fps=scene.render.fps / scene.render.fps_base,
        objects=objects,
        actions=[
            dict(name=a.name, frames=list(a.frame_range)) for a in bpy.data.actions
        ],
        portrait="AnimWeaver Portrait" in bpy.data.collections
        or "Portrait rig" in scene.objects,
    )


def assemble(scene, recipe, output):
    import bpy
    from operators import blender_motion, body_bind

    data = json.loads(recipe.read_text(encoding="utf-8-sig"))
    unknown = set(data) - {
        "rig",
        "body",
        "frames",
        "mounts",
        "skins",
        "solved",
        "hair_sides",
        "fit_frame",
    }
    if unknown:
        raise ValueError(f"Unknown assembly fields {sorted(unknown)}")
    first, last = data.get("frames", [scene.frame_start, scene.frame_end])
    if type(first) is not int or type(last) is not int or first >= last:
        raise ValueError("Expected increasing integer frames")
    scene.frame_set(data.get("fit_frame", first))
    original = dict(scene.objects.items())
    rig, body = original[data["rig"]], original[data["body"]]
    if rig.type != "ARMATURE" or body.type != "MESH" or body.find_armature() != rig:
        raise ValueError("The body must be a mesh bound to the selected armature")

    def library(name):
        path = (recipe.parent / name).resolve(strict=True)
        workspace = os.getenv("ANIMWEAVER_ASSET_ROOT")
        if workspace and not path.is_relative_to(Path(workspace).resolve()):
            raise ValueError("Part library leaves workspace")
        if path.suffix.lower() != ".blend":
            raise ValueError("Expected a .blend library")
        return path

    def member(spec):
        name = spec["object"]
        if "file" not in spec:
            return original[name]
        path = library(spec["file"])
        with bpy.data.libraries.load(str(path), link=False) as (src, dst):
            if name not in src.objects:
                raise ValueError(f"No object {name} in {path}")
            dst.objects = [name]
        obj = dst.objects[0]
        if obj.parent or obj.find_armature():
            raise ValueError(
                "Use a free object for an external part or supply a complete portrait"
            )
        scene.collection.objects.link(obj)
        bpy.context.view_layer.update()
        return obj

    mounts = {}
    for role, spec in data.get("mounts", {}).items():
        obj = (
            body_bind.append_portrait(library(spec["portrait"]), scene.collection)
            if "portrait" in spec
            else member(spec)
        )
        mounts[role] = (obj, spec["bone"], *([spec["fit"]] if "fit" in spec else []))
    skins = {k: (member(s), s["reach"]) for k, s in data.get("skins", {}).items()}
    solved = {k: member(s) for k, s in data.get("solved", {}).items()}
    from operators.asset_guard import snapshot,require_unchanged
    protected=[(o,snapshot(o)) for role,(root,*_) in mounts.items()
               if "portrait" in data["mounts"][role]
               for o in root.children_recursive if o.type=="MESH"]
    parts = body_bind.assemble(rig, body, mounts=mounts, skins=skins, solved=solved)
    for obj,state in protected:
        require_unchanged(state,obj)
    scene.frame_start, scene.frame_end = first, last
    scene.frame_set(first)
    output.mkdir(parents=True, exist_ok=False)
    if "FINISHED" not in bpy.ops.wm.save_as_mainfile(
        filepath=str(output / "actor.blend"), copy=True, relative_remap=True
    ):
        raise RuntimeError("Failed to save editable assembly")
    delivery = bpy.data.collections.new("Delivery")
    scene.collection.children.link(delivery)
    meshes = blender_motion.bake_character(
        scene,
        parts,
        range(first, last + 1),
        delivery,
        hair_sides=data.get("hair_sides", 4),
    )
    if "FINISHED" not in blender_motion.export_motion_gltf(
        scene, meshes, output / "actor.glb", first=first, last=last
    ):
        raise RuntimeError("Failed to export GLB")
    return {
        "roles": {k: [ob.name for ob in objs] for k, objs in parts.items()},
        "frames": [first, last],
    }


def job(args):
    command, source, *rest = args
    path = Path(source)
    if path.suffix.lower() == ".npz" and command == "inspect":
        from operators.wardrobe import load_cut

        pattern, sockets = load_cut(path)
        return dict(
            kind="cut",
            pieces=list(pattern.parts),
            vertices=pattern.count,
            sockets=list(sockets),
        )
    import bpy

    if path.suffix.lower() != ".blend" or "FINISHED" not in bpy.ops.wm.open_mainfile(
        filepath=str(path), load_ui=False, use_scripts=False
    ):
        raise ValueError("Expected a Blender scene")
    scene = bpy.context.scene
    if command == "inspect":
        return inventory(scene)
    if command == "compare-mesh":
        from operators.asset_guard import snapshot,compare
        target,name=rest
        baseline=snapshot(scene.objects[name])
        bpy.ops.wm.open_mainfile(filepath=str(Path(target).resolve(strict=True)),load_ui=False,use_scripts=False)
        return compare(baseline,snapshot(bpy.context.scene.objects[name]))
    return assemble(scene, *map(Path, rest))


if __name__ == "__main__":
    result = job(sys.argv[sys.argv.index("--") + 1 :])
    print("AW_RESULT " + json.dumps(result), flush=True)
