"""Geometry regressions on the fitted scene, before any image processing."""

from pathlib import Path
import bpy
from mathutils import Vector
import numpy as np
from operators.masonry_blender import centre, extent, first_hit
from operators.pocket_prop import finish


def check(s, report):
    def parts(name):
        return [
            o
            for o in s.objects
            if o.name.partition(".")[0] == name and not o.hide_render
        ]

    eps = 2.0e-4
    x, z = report["arcade_x"], report["spring"]
    bearing = []
    for o in parts("Arch stone"):
        # Only horizontal spring cuts touch a seat. Measure the actual world vertices,
        # not a bounding box of the rotated stone or its design centreline.
        xyz = np.array([o.matrix_world @ v.co for v in o.data.vertices])
        line = xyz[np.abs(xyz[:, 2] - z) < eps]
        if not len(line):
            continue
        lo, hi = line.min(0), line.max(0)
        cap = min(
            parts("Abacus"), key=lambda ob: abs(centre(ob)[1] - line[:, 1].mean())
        )
        a, b = extent(cap)
        delta = float(lo[2] - b[2])
        depth = min(*(lo - a)[:2], *(b - hi)[:2])
        assert abs(delta) < eps and depth > 0.008, (o.name, delta, depth)
        bearing.append(
            dict(
                block=o.name,
                cap=cap.name,
                gap_mm=round(delta * 1e3, 3),
                edge_mm=round(depth * 1e3, 2),
            )
        )
    assert len(bearing) == 2 * len(report["openings"])
    report["measured_contacts"] = bearing
    layers = ["Footing", "Clustered shaft", "Necking", "Ovolo", "Abacus"]
    for y in report["stations"]:
        chain = [min(parts(k), key=lambda o: abs(centre(o)[1] - y)) for k in layers]
        assert all(np.linalg.norm(centre(o)[:2] - [x, y]) < eps for o in chain)
        for a, b in zip(chain, chain[1:]):
            assert abs(extent(a)[1, 2] - extent(b)[0, 2]) < eps
    assert len(parts("Lattice")) == sum(o["repeats"] for o in report["openings"])
    seats = []
    for o in parts("Tie iron"):
        for sign in (-1, 1):
            hit = first_hit(parts("Clustered shaft"), centre(o), (0, sign, 0))
            assert hit
            engagement = float(np.ptp(extent(o)[:, 1]) / 2 - hit[0])
            assert 0 < engagement < 0.023, (o.name, engagement)
            seats.append(round(engagement * 1e3, 2))
    report["rail_embed_mm"] = seats
    for name in ("Paving", "Standing water"):
        bounds = np.array([extent(o) for o in parts(name)])
        assert abs(bounds[:, 1, 0].max() - x - report["seat"] / 2) < eps
        assert (
            abs(bounds[:, 0, 1].min() - report["stations"][0] + report["seat"] / 2)
            < eps
        )
    for o in parts("Arch stone") + parts("Key") + parts("Lattice"):
        assert extent(o)[1, 1] < report["wall_y"]
    print("Actual contacts", bearing, seats)
    return report


def clay(s):
    s.world = s.world.copy()
    s.world.color = (0.26, 0.26, 0.26)
    s.view_settings.exposure = -0.18
    s.compositing_node_group = None
    bpy.data.collections["04  Sky and rain"].hide_render = True
    matte = finish("Warm limestone", (0.38, 0.36, 0.32), 0, 0.72)
    for o in s.objects:
        if o.type == "LIGHT":
            if o.data.name.startswith("Lantern glow"):
                o.hide_render = True
            o.data.color = (1, 1, 1)
        if o.name.startswith("Standing water"):
            o.hide_render = True
        if o.type in ("MESH", "CURVE") and not o.hide_render:
            for slot in o.material_slots:
                slot.material = matte


def shots(s, folder, width=1560, samples=32):
    # Independent witness cameras. No keys or optical parameters of either shot are changed.
    root = Path(folder)

    def render(name):
        s.render.filepath = str(root / (name + ".png"))
        bpy.ops.render.render(write_still=True)

    s.render.resolution_x = width
    s.render.resolution_y = width * 9 // 16
    s.render.resolution_percentage = 100
    s.cycles.samples = samples
    s.render.use_persistent_data = False
    s.render.threads_mode = "FIXED"
    s.render.threads = 3
    original = s.camera
    clay(s)
    render("Clay")
    from operators.surface_finish import softbox

    for ob in s.objects:
        if ob.type == "LIGHT":
            ob.hide_render = True
    s.world.color = (0.33, 0.34, 0.37)
    softbox("Key proof", (-6, -5, 9), (2.0, 1.0, 1.8), (8.0, 9.0), 1750)
    softbox("West proof", (0, 2, 6), (4.0, -2.0, 1.7), (4.0, 4.0), 380)
    cam = bpy.data.objects.new("Assembly camera", bpy.data.cameras.new("Assembly lens"))
    s.collection.objects.link(cam)
    s.camera = cam
    cam.data.type = "ORTHO"
    for label, target, angle, span in (
        ("Return", (0.0, -0.8, 2.55), (-0.84, -1.0, 0.58), 20.4),
        ("Elevation", (5.0, -0.8, 2.46), (-1.0, 0.0, 0.035), 11.75),
        ("Underpass", (3.05, 1.42, 2.77), (-0.88, -0.48, -0.085), 10.6),
    ):
        direction = Vector(angle).normalized()
        cam.location = Vector(target) + direction * 21
        cam.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
        cam.data.ortho_scale = span
        bpy.context.view_layer.update()
        render(label)
    s.camera = original
