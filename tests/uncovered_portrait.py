"""Uncovered head asset export with full proxy restoration and tapered grooming."""

import bpy as b, sys, numpy as np
from mathutils import Vector, Matrix
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.mh_surface import core_points, fit_proxy, restore_proxy, feather_strands

s = b.context.scene
out = Path(b.path.abspath("//")) / "portrait"
out.mkdir(exist_ok=True)
src = out.parent.parent
d = src / "kinetic-assets"
raw, tr = core_points(
    d / "base.obj",
    [(f, 1) for f in sorted(d.glob("*.target"))],
    [v.co for v in s.objects["Body"].data.vertices],
)
p, f, _ = fit_proxy(raw, tr, next((src / "portrait-kit/assets").rglob("short02.mhclo")))
p -= np.array(s.objects["Skeleton"].data.bones["head"].head_local)
hair = s.objects["Hair"]
restore_proxy(hair.data, p, f)
hair.modifiers.new("Full crown", "SUBSURF").render_levels = 2
bs = hair.data.materials[0].node_tree.nodes.get("Principled BSDF")
bs.inputs["Roughness"].default_value = 0.68
bs.inputs["Specular IOR Level"].default_value = 0.15


def density(v):
    x = abs(v.x) * 1000
    z = v.z * 1000
    if z > 44:
        return 0.65
    sigmoid = lambda t: 1 / (1 + np.exp(-t))
    if z > -21 and x < 25:
        return 0.52 * sigmoid((x - 2) / 1.3) * sigmoid((23 - x) / 2)
    return (
        0.43
        * sigmoid((-z - 34 + 0.008 * x * x) / 3)
        * sigmoid((z + 45) / 2)
        * sigmoid((57 - x) / 3)
    )


feather_strands(s.objects["Brows and salt stubble"].data, 12, density, 41)
s.frame_set(90)
H = s.objects["Head"].matrix_world.copy()
cam = s.camera
for angle in [28, 0, 90]:
    target = H @ Vector((0, -0.02, 0.049))
    cam.location = target + H.to_3x3() @ Matrix.Rotation(
        np.radians(angle), 3, "Z"
    ) @ Vector((0, -0.855, 0.017))
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    s.render.filepath = str(out / f"{angle}.png")
    if angle == 28:
        b.ops.wm.save_as_mainfile(filepath=str(out / "Portrait.blend"), compress=True)
    b.ops.render.render(write_still=True)
