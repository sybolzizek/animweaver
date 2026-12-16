"""Build a separate static look from a packed portrait. No camera or facial edits."""

import sys
import json
from pathlib import Path
import bpy as b
import numpy as np

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here), str(here.parents[1])]
from portrait_groom import installed_surface, shader
from strand_sheet import ribbon, crown_envelope
from swept_hair import SWEEP, LOCKS, NAPE, DRAPE
from native_rig import check_rest


def color(name, fraction, shade):
    m = shader(name, 0.93, 0.46, 0.095)
    tree = m.node_tree
    std = tree.nodes["Principled BSDF"]
    std.inputs[0].default_value = (*shade, 1.0)
    std.inputs["Roughness"].default_value = 0.48
    std.inputs["Specular IOR Level"].default_value = 0.13
    if "Anisotropic IOR Level" in std.inputs:
        std.inputs["Anisotropic IOR Level"].default_value = 0.35
    mix = tree.nodes.new("ShaderNodeMixShader")
    hair = next(node for node in tree.nodes if node.type == "BSDF_HAIR_PRINCIPLED")
    mix.inputs[0].default_value = fraction
    tree.links.new(std.outputs[0], mix.inputs[1])
    tree.links.new(hair.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], tree.nodes["Material Output"].inputs[0])
    return m


def install(head, camera=None):
    from mathutils import Matrix

    surface = installed_surface(head)
    rng = np.random.default_rng(7822)
    m = color("Blue-black | body", 0.26, (0.012, 0.009, 0.014))
    accent = color("Plum | edge", 0.35, (0.022, 0.015, 0.019))
    group = b.data.collections.new("Swept hair")
    b.context.scene.collection.children.link(group)
    stats = {}

    def emit(name, x, r, mat):
        if not np.isfinite(x).all():
            raise ValueError("Bad hair")
        h = b.data.hair_curves.new(name)
        h.add_curves([x.shape[1]] * len(x))
        h.attributes["position"].data.foreach_set(
            "vector", np.ascontiguousarray(x, "f").ravel()
        )
        h.attributes.new("radius", "FLOAT", "POINT").data.foreach_set(
            "value", np.ascontiguousarray(r, "f").ravel()
        )
        h.materials.append(mat)
        h.surface = head
        h.surface_uv_map = "FLAME"
        ob = b.data.objects.new(name, h)
        ob.matrix_world = Matrix.Identity(4)
        ob.parent = head
        group.objects.link(ob)
        stats[name] = len(x)

    for sign in (-1, 1):
        for name, guide, count, steps, width, disp, cut, fade in [
            ("Crown", SWEEP, 26000, 64, 0.021, 0.113, (0.85, 1), 0.12),
            ("Crown veil", SWEEP, 6100, 61, 0.026, 0.13, (0.83, 1), 0.14),
            ("Nape", NAPE, 13500, 44, 0.047, 0.13, (0.86, 1), 0.15),
            ("Fringe", LOCKS, 2030, 49, 0.013, 0.058, (0.50, 0.98), 0.22),
            ("Filaments", LOCKS, 265, 47, 0.035, 0.082, (0.65, 1), 0.20),
            (
                "Shoulder",
                DRAPE,
                125 if sign == 1 else 72,
                45,
                0.016,
                0.115,
                (0.74, 1),
                0.17,
            ),
        ]:
            g = np.array(guide, float) * np.array([sign, 0.999, 1.0]) * 0.01
            front = name in ("Fringe", "Filaments")
            if name == "Shoulder":
                g[:, :4, :] = np.array(
                    [
                        [[61, -11, 50], [70, -4, 28], [74, 2, 6], [71, 3, -43]],
                        [[68, 1, 33], [73, 5, 19], [75, 11, -2], [75, 12, -52]],
                    ]
                ) * [0.01 * sign, 0.01, 0.01]
            if front:
                g[:, 1:5, 2] += np.array([0.03, 0.057, 0.04, 0.012])
                g[:, 2:7, 0] += sign * np.array([0.015, 0.025, 0.032, 0.016, 0.007])
            if front and sign < 0:
                g[1:, 0] -= 0.025
                g[1:, 1] += 0.025
                g[:, 2:6, 2] -= 0.034
            if name == "Crown veil":
                g[:, 1:6, 0] *= 1.025
                g[:, 1:7, 2] += 0.012
            if name == "Crown":
                # Densify the parting under the outer layers.
                g[0, :, 0] -= sign * 0.037
            x, r = ribbon(
                g,
                count,
                steps,
                rng,
                spread=width,
                loose=disp,
                cutoff=cut,
                packs=73 if name.startswith("Crown") else 24,
            )
            if front:
                r *= 0.75
                s = np.linspace(0, 1, steps)
                x[:, :, 0] += sign * 0.017 * np.sin(s * 7 + sign * 1.5)
            if name in ("Filaments", "Crown veil"):
                r *= 0.72
            x, _ = surface.rebind(x, fade=fade, clearance=-0.001)
            if name.startswith("Crown"):
                up = -camera[1, :3] if camera is not None else np.array([0, -1, 0])
                up = up[[0, 2, 1]] * [1, -1, 1]
                x = crown_envelope(x, surface.p, up)
            if name == "Shoulder":
                r *= 0.50
            emit(
                name + "." + str(sign),
                x,
                r,
                accent if name in ("Filaments", "Crown veil") else m,
            )
    return stats


def main(src, d):
    if d.exists():
        raise FileExistsError(d)
    cfg = json.loads((src / "input.json").read_text(encoding="utf8"))
    b.ops.wm.open_mainfile(
        filepath=str(src / "Portrait.blend"), load_ui=False, use_scripts=False
    )
    scene = b.context.scene
    head = scene.objects["Portrait"]
    v = np.load(src / "mesh.npz")["vertices"]
    expected = v[:, [0, 2, 1]] * [0.01, -0.01, 0.01]
    check_rest(head, expected)
    for obj in list(scene.objects):
        if obj.type == "CURVES" and not obj.name.startswith("Brow."):
            b.data.objects.remove(obj, do_unlink=True)
    b.context.view_layer.update()
    stats = install(head)
    check_rest(head, expected)
    prefs = b.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for dev in prefs.devices:
        dev.use = dev.type == "OPTIX"
    scene.cycles.device = "GPU" if any(dev.use for dev in prefs.devices) else "CPU"
    scene.render.use_persistent_data = True
    d.mkdir(parents=True)
    cfg["groom_revision"] = stats
    (d / "input.json").write_text(json.dumps(cfg, indent=2), encoding="utf8")
    b.ops.wm.save_as_mainfile(filepath=str(d / "Portrait.blend"), compress=True)
    print("PACKED", stats, flush=True)
    for key in ("Front", "Oblique", "Profile"):
        scene.camera = scene.objects[key]
        scene.render.filepath = str(d / (key + ".png"))
        b.ops.render.render(write_still=True)


if __name__ == "__main__":
    main(*[Path(a).resolve() for a in sys.argv[sys.argv.index("--") + 1 :]])
