"""Disposable background Blender process only. Never saves the input scene."""

import argparse
import json
from pathlib import Path
import sys

import bpy
import numpy as np


def index_blocks(blocks):
    names = {}
    for i, obj in enumerate(sorted(blocks, key=lambda o: o.name_full), 1):
        if obj.library or i > 32767:
            raise ValueError(
                "pass IDs require editable local data and at most 32767 entries"
            )
        obj.pass_index = i
        names[obj.name_full] = i
    return names


def capture(directory, cameras, *, size=None, samples=None, hide=()):
    """One EXR per camera. In-memory scene changes last until Blender exits."""
    scene = bpy.context.scene
    r = scene.render
    layer = bpy.context.view_layer
    if not bpy.app.background or scene.render.engine != "CYCLES":
        raise ValueError("open a Cycles file in background Blender")
    if not cameras or len(set(cameras)) != len(cameras):
        raise ValueError("expected distinct camera names")
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise ValueError("use an empty observation directory")
    if size:
        if min(size) < 4:
            raise ValueError("invalid resolution")
        r.resolution_x, r.resolution_y = size
        r.resolution_percentage = 100
    if samples is not None:
        if samples < 1:
            raise ValueError("positive sample count required")
        scene.cycles.samples = samples
    width, height = [
        v * r.resolution_percentage // 100 for v in (r.resolution_x, r.resolution_y)
    ]
    for name in hide:
        scene.objects[name].hide_render = True
    objects = [o for o in scene.objects if o.type not in ("LIGHT", "CAMERA", "EMPTY")]
    materials = {s.material for o in objects for s in o.material_slots if s.material}
    info = dict(
        objects=index_blocks(objects),
        materials=index_blocks(materials),
        layer=layer.name,
        size=[width, height],
        hidden=list(hide),
        views={},
    )
    for key in (
        "combined",
        "z",
        "normal",
        "position",
        "object_index",
        "material_index",
        "diffuse_color",
        "diffuse_direct",
        "diffuse_indirect",
        "glossy_color",
        "glossy_direct",
        "glossy_indirect",
        "ambient_occlusion",
        "shadow",
    ):
        setattr(layer, "use_pass_" + key, True)
    for other in scene.view_layers:
        other.use = other == layer
    r.use_border = r.use_compositing = r.use_sequencer = r.use_multiview = False
    if hasattr(r.image_settings, "media_type"):
        r.image_settings.media_type = "MULTI_LAYER_IMAGE"
    r.image_settings.file_format = "OPEN_EXR_MULTILAYER"
    r.image_settings.color_depth = "32"
    r.image_settings.exr_codec = "ZIP"
    r.use_file_extension = True
    if scene.cycles.device == "GPU":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
            try:
                prefs.compute_device_type = kind
                prefs.get_devices()
            except (TypeError, RuntimeError):
                continue
            if any(dev.type == kind for dev in prefs.devices):
                for dev in prefs.devices:
                    dev.use = dev.type == kind
                break
    for i, name in enumerate(cameras):
        cam = scene.objects[name]
        if cam.type != "CAMERA" or cam.data.type not in ("PERSP", "ORTHO"):
            raise ValueError("expected pinhole or orthographic camera")
        scene.camera = cam
        layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        ev = cam.evaluated_get(dg)
        clip = np.array(
            ev.calc_matrix_camera(
                dg,
                x=width,
                y=height,
                scale_x=r.pixel_aspect_x,
                scale_y=r.pixel_aspect_y,
            )
            @ ev.matrix_world.normalized().inverted()
        )
        # Integer (0,0) is the centre of the top-left pixel.
        camera = (
            np.array(
                [
                    [width / 2, 0, 0, (width - 1) / 2],
                    [0, -height / 2, 0, (height - 1) / 2],
                    [0, 0, 0, 1],
                ]
            )
            @ clip
        )
        filename = f"view-{i:03d}.exr"
        r.filepath = str(directory / filename)
        bpy.ops.render.render(write_still=True)
        if not (directory / filename).is_file():
            raise RuntimeError("missing observation file")
        info["views"][name] = dict(file=filename, camera=camera.tolist())
    (directory / "layers.json").write_text(json.dumps(info, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    parser.add_argument("cameras", nargs="+")
    parser.add_argument("--size", nargs=2, type=int)
    parser.add_argument("--samples", type=int)
    parser.add_argument("--hide", nargs="*", default=[])
    capture(**vars(parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])))
