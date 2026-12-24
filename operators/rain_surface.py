"""World-space ripples on a thin reflective surface, with matching streak velocity."""

import numpy as np
import bpy
from .portrait_relief import add_strands
from .pocket_prop import finish


def film(name, *, rate=1.35, pitch=0.24, height=0.00038, roughness=0.055, fps=24):
    """A thin-interface Fresnel approximation. Clip by intersecting actual displaced ground."""
    if (
        not np.isfinite([rate, pitch, height, fps, roughness]).all()
        or not min(rate, pitch, height, fps) > 0
        or not 0 <= roughness <= 1
    ):
        raise ValueError("positive wave parameters required")
    m = finish(name, (0.12, 0.18, 0.24), 0.0, roughness)
    t = m.node_tree
    t.nodes.remove(t.nodes.get("Principled BSDF"))

    def node(kind, x, y):
        n = t.nodes.new("ShaderNode" + kind)
        n.location = (x, y)
        return n

    def link(a, b):
        t.links.new(a, b)

    def math2(op, a, b, x, y, clamp=False):
        n = node("Math", x, y)
        n.operation = op
        n.use_clamp = clamp
        for i, val in enumerate((a, b)):
            if hasattr(val, "node"):
                link(val, n.inputs[i])
            else:
                n.inputs[i].default_value = val
        return n.outputs[0]

    geo = node("NewGeometry", -2460, 450)
    clock = node("Value", -1890, -280)
    clock.outputs[0].driver_add(
        "default_value"
    ).driver.expression = f"frame*{rate / fps:.9f}"
    waves = []
    for index, k in enumerate((1.0, 1.61)):
        y = 560 - 760 * index
        pool = node("TexVoronoi", -2190, y)
        pool.voronoi_dimensions = "2D"
        pool.inputs["Scale"].default_value = k / pitch
        link(geo.outputs["Position"], pool.inputs[0])
        phase = math2("ADD", pool.outputs["Color"], clock.outputs[0], -1900, y)
        phase = math2("FRACT", phase, 0, -1720, y)
        dist = math2("MULTIPLY", pool.outputs[0], k**-0.5, -1900, y - 160)
        # The ring front expands to 0.34 cells. Fade well before a full period elapses.
        radius = math2("MULTIPLY", phase, 0.34, -1540, y)
        delta = math2("SUBTRACT", dist, radius, -1360, y)
        carrier = math2("MULTIPLY", delta, 108, -1180, y + 100)
        wave = math2("SINE", carrier, 0, -1000, y + 100)
        falloff = math2("MULTIPLY", delta, 13, -1180, y - 95)
        envelope = math2("MULTIPLY", falloff, falloff, -1000, y - 95, True)
        gate = math2("SUBTRACT", 1.0, envelope, -840, y - 95)
        decay = math2("SUBTRACT", 1.0, phase, -1000, y - 280)
        amp = math2("MULTIPLY", gate, decay, -655, y - 110)
        waves.append(math2("MULTIPLY", wave, amp, -475, y))
    bump = node("Bump", -80, 350)
    bump.inputs["Distance"].default_value = height
    link(math2("ADD", waves[0], waves[1], -250, 380), bump.inputs["Height"])
    glossy = node("BsdfAnisotropic", 160, 90)
    glossy.inputs["Roughness"].default_value = roughness
    glossy.inputs["Color"].default_value = (0.81, 0.905, 1, 1)
    transparent = node("BsdfTransparent", 160, 300)
    transparent.inputs[0].default_value = (0.83, 0.9, 0.91, 1)
    mix = node("MixShader", 410, 300)
    fresnel = node("Fresnel", 160, 470)
    fresnel.inputs["IOR"].default_value = 1.333
    link(bump.outputs[0], fresnel.inputs["Normal"])
    link(bump.outputs[0], glossy.inputs["Normal"])
    link(fresnel.outputs[0], mix.inputs[0])
    link(transparent.outputs[0], mix.inputs[1])
    link(glossy.outputs[0], mix.inputs[2])
    t.nodes.get("Material Output").location = (640, 290)
    link(mix.outputs[0], t.nodes.get("Material Output").inputs[0])
    return m


def rainfall(
    col,
    bounds,
    material,
    *,
    density,
    velocity,
    shutter,
    fps=24,
    seed=41,
    radius=0.00021,
    near_fade=None,
):
    """Periodic linked rain columns with time in seconds, width in metres."""
    bounds = np.asarray(bounds, float)
    speed = np.asarray(velocity, float)
    if (
        bounds.shape != (2, 3)
        or speed.shape != (3,)
        or not np.isfinite(bounds).all()
        or not np.isfinite([*speed, density, shutter, fps, radius]).all()
    ):
        raise ValueError("expected finite box and velocity")
    lo, hi = bounds
    if speed[2] >= 0 or min(*(hi - lo), density, shutter, fps, radius) <= 0:
        raise ValueError("invalid bounds, rate or downward velocity")
    rng = np.random.default_rng(seed)
    # Shift lower rows downwind so the far boundary meets the translated neighbor.
    span = (hi[2] - lo[2]) / (-speed[2])
    count = max(1, int(np.prod(hi - lo) * density))
    p = rng.uniform(lo, hi, (count, 3))
    p[:, :2] += speed[:2] * (hi[2] - p[:, 2, None]) / (-speed[2])
    # A random exposure fraction represents drops entering partway through the shutter.
    d = (speed * shutter) * rng.uniform(0.48, 1.04, (count, 1))
    d[:, :2] += rng.normal(0, 0.022, (count, 2)) * abs(d[:, 2, None])
    streaks = np.stack([p, p + d], axis=1)
    if near_fade is not None:
        start, end = near_fade
        if not 0 <= start < end:
            raise ValueError("distance fade must be increasing")
        material = material.copy()
        t = material.node_tree

        def node(kind, x, y):
            n = t.nodes.new("ShaderNode" + kind)
            n.location = (x, y)
            return n

        output = next(
            n for n in t.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output
        )
        source = output.inputs["Surface"].links[0].from_socket
        v = node("CameraData", -460, 510)
        fade = node("MapRange", -240, 540)
        fade.inputs["From Min"].default_value = start
        fade.inputs["From Max"].default_value = end
        fade.clamp = True
        blend = node("MixShader", 480, 350)
        output.location = (720, 350)
        t.links.new(v.outputs["View Distance"], fade.inputs[0])
        t.links.new(fade.outputs[0], blend.inputs[0])
        t.links.new(node("BsdfTransparent", 160, 400).outputs[0], blend.inputs[1])
        t.links.new(source, blend.inputs[2])
        t.links.new(blend.outputs[0], output.inputs["Surface"])
    radii = rng.uniform(0.55, 1.3, (count, 1)) * np.array([1.0, 0.21]) * radius
    obj = add_strands("Rain", streaks, radii, material, col)
    for i in (-1, 0, 1):
        layer = obj if i == -1 else bpy.data.objects.new("Rain sky", obj.data)
        if layer != obj:
            col.objects.link(layer)
        layer["aw_part"] = "rain"
        layer.visible_shadow = False
        for axis, v in enumerate(speed):
            f = layer.driver_add("location", axis)
            f.driver.expression = (
                f"{v:.8f}*((frame/{fps:.8f})%{span:.9f}+({i})*{span:.9f})"
            )
    return obj
