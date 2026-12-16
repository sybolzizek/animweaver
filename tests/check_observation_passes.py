"""Optional external Python check with OpenEXR and BLENDER on PATH or in env."""

import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

from operators.surface_edit import read_passes, summarize
from operators.surface_edit.projection import project_camera

setup = """
import bpy
scene = bpy.context.scene
scene.render.engine = 'CYCLES'
scene.cycles.device = 'CPU'
scene.cycles.use_denoising = False
cube = scene.objects['Cube']
cube.data.materials.clear()
cube.data.materials.append(bpy.data.materials.new('Test material'))
"""
script = (
    Path(__file__).resolve().parents[1] / "operators/surface_edit/blender_observe.py"
)
with TemporaryDirectory() as root:
    command = [
        os.environ.get("BLENDER", "blender"),
        "-b",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python-expr",
        setup,
        "-P",
        str(script),
        "--",
        root,
        "Camera",
        "--size",
        "80",
        "64",
        "--samples",
        "1",
    ]
    subprocess.run(command, check=True)
    names = [
        "Object Index",
        "Material Index",
        "Position",
        "Normal",
        "Depth",
        "Combined",
        "Diffuse Color",
        "Glossy Direct",
    ]
    full = read_passes(root, "Camera", names)
    roi = read_passes(root, "Camera", names, box=(30, 23, 50, 41))
    for key in names:
        np.testing.assert_array_equal(roi[key], full[key][23:41, 30:50])
    visible = roi["Object Index"] == roi["objects"]["Cube"]
    assert visible[9, 10]
    assert np.all(roi["Material Index"][visible] == roi["materials"]["Test material"])
    xy = np.column_stack(np.where(visible)[::-1])
    pixels = project_camera(roi["Position"][visible], roi["camera"])[0]
    assert np.max(abs(pixels - xy)) < 0.01
    summary = summarize(roi, visible)
    assert summary["objects"]["Cube"] == len(xy)
    assert summary["passes"]["Depth"][1] > 0
    second = subprocess.run(command, capture_output=True)
    assert (
        second.returncode != 0
        and b"empty observation directory" in second.stdout + second.stderr
    )
print("Blender observations, EXR channels, camera crop and overwrite guard passed")
