"""Centred part and free-swept mane fitted directly to a full-body armature.

For a three-view sheet with dark hair, lighter surroundings and the nose to
the left in profile. Units are the fitting mesh's local units, Z up, -Y
forward. Unlike a curtain cut, the part rolls up from the forehead, tucks
above the ears, then fans out only after it has cleared the shoulders.
The guide construction, attachment and profile fitting do not need SciPy.
"""

import numpy as np
from .hair_locks import lock_bundle
from .animated_socket import ramp
from .costume_bind import attach
from .portrait_relief import add_strands
from .portrait_run.curves import shader
from .portrait_run.portrait_groom import SurfaceSampler


def _read(filepath):
    import bpy

    image = bpy.data.images.load(str(filepath), check_existing=False)
    try:
        w, h = image.size
        px = np.empty(h * w * 4, "f")
        image.pixels.foreach_get(px)
        rgb = px.reshape(h, w, 4)[::-1, :, :3]
        if not image.is_float:
            rgb = np.where(rgb < 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
        return rgb
    finally:
        bpy.data.images.remove(image)


def _smooth(x, half=4):
    kernel = np.hanning(half * 2 + 3)[1:-1]
    return np.convolve(np.pad(x, half, mode="edge"), kernel / kernel.sum(), "valid")


class Silhouette:
    """Infer long-lock envelope, part height, crown and profile from a sheet."""

    def __init__(self, sheet, height):
        h, w = sheet.shape[:2]
        mask = sheet.mean(axis=2) < 0.047
        # Locate the three crania independently, without fixed crop coordinates.
        n = max(2, round(h * 0.118))
        strip = _smooth(mask[:n].sum(axis=0), max(2, round(0.007 * w)))
        left = np.where(np.diff(np.r_[False, strip > 0.19 * n, False].astype(int)))[
            0
        ].reshape(-1, 2)
        if len(left) < 3:
            raise ValueError("Cannot isolate three hair silhouettes")
        spans = left[np.sort(np.argsort(np.diff(left, axis=1).ravel())[-3:])]
        centers = spans.mean(axis=1)
        limits = np.r_[0, (centers[:-1] + centers[1:]) / 2, w].astype(int)
        rows = np.where(mask.sum(1) > w * 0.008)[0]
        top = rows[0]
        scale = height / (rows[-1] - top)
        # Use the central forehead opening as the landmark to register all views.
        fore = sheet[:n, int(centers[0] - 0.012 * h) : int(centers[0] + 0.012 * h)]
        skin = (fore[:, :, 0] > 0.18) & (fore[:, :, 0] > 1.4 * fore[:, :, 2])
        line = np.where(skin.mean(axis=1) > 0.45)[0]
        hairline = line[0] if len(line) > 0 else top + 0.045 * h
        self.lift = (hairline - top) * scale
        eye = hairline + 0.037 * h
        self.z = (np.arange(h) - eye) * scale
        extent = []
        for i, c in enumerate(centers):
            x = np.arange(limits[i], limits[i + 1]) - c
            m = mask[:, limits[i] : limits[i + 1]]
            # Soft interior and outer support. Preserve the large open spaces
            # left by escaping locks instead of dilating the entire silhouette.
            dx = x if i == 1 else abs(x)
            edges = []
            for quantile in (0.82, 0.991):
                levels = []
                values = []
                for j in range(top, int(0.50 * h)):
                    samples = dx[m[j]]
                    if len(samples) > 8:
                        levels.append(j)
                        values.append(np.quantile(samples, quantile))
                a = np.interp(np.arange(h), levels, values)
                edges.append(_smooth(a, max(4, round(0.027 * h))) * scale)
            extent.append(np.asarray(edges))
        self.front, self.depth, self.back = extent
        self.core = self.back[0] * 0.84 + self.front[0] * 0.16
        self.outer = np.maximum(self.back[1], self.front[1])
        # Separate the tail from dark trousers or accessories in the other views.
        tail = np.where(mask[: int(0.50 * h), limits[2] :].sum(1) > w * 0.006)[0]
        self.length = self.z[tail[-1]]

    def widths(self, drop):
        return (
            np.interp(drop, self.z, v) for v in (self.core, self.outer, *self.depth)
        )


class Scalp:
    """Local angular chart measured at the rig's eye height, on evaluated skin."""

    def __init__(self, body, rig, eyes, *, to_rig=False):
        import bpy

        ob = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mesh = ob.to_mesh()
        try:
            mesh.calc_loop_triangles()
            p = np.empty((len(mesh.vertices), 3), "f")
            f = np.empty((len(mesh.loop_triangles), 3), "i")
            mesh.vertices.foreach_get("co", p.ravel())
            mesh.loop_triangles.foreach_get("vertices", f.ravel())
        finally:
            ob.to_mesh_clear()
        if to_rig:
            # Unified render skin can carry the rig's scale in its evaluated
            # vertices. Native head curves and eye joints remain in bind space.
            m = np.asarray(rig.matrix_world.inverted() @ ob.matrix_world)
            p = p @ m[:3, :3].T + m[:3, 3]
        eye = np.mean([rig.data.bones[n].head_local[:] for n in eyes], axis=0)
        height = np.ptp(p[:, 2])
        self.height = height
        self.eye = eye
        hi = p[:, 2].max()
        u = hi - eye[2]
        if not 0.03 * height < u < 0.10 * height:
            raise ValueError("No cranial surface above eye bones")
        self.unit = u
        forehead = p[(p[:, 2] > eye[2] + 0.18 * u) & (p[:, 2] < eye[2] + 0.58 * u)]
        low, high = np.percentile(forehead, [0.5, 99.5], axis=0)
        self.center = (low + high) / 2
        self.center[2] = eye[2]
        self.radii = (high - low) / 2
        self.radii[2] = u
        # Keep the face as one continuous collider. Avoid skin material assumptions.
        tri = f[(p[f, 2] > eye[2] - u).all(1)]
        indices, inv = np.unique(tri, return_inverse=True)
        self.surface = SurfaceSampler(p[indices], inv.reshape(-1, 3))
        self.nx, self.ny = 171, 171
        x, y = np.meshgrid(
            np.linspace(-1.5, 1.5, self.nx), np.linspace(-1.43, 2.31, self.ny)
        )
        d = self.direction(x, y) * self.radii
        # Cast from the inside so the ear cannot become the root of the fade.
        tree = self.surface.tree
        r = []
        for v in d.reshape(-1, 3):
            hit = tree.ray_cast(self.center, v)[0]
            r.append(
                np.linalg.norm(np.array(hit) - self.center) / np.linalg.norm(v)
                if hit
                else 1.0
            )
        self.chart = np.array(r).reshape(self.ny, self.nx).clip(0.7, 1.25)
        for _ in range(2):
            a = self.chart
            a[1:-1, 1:-1] = (
                a[1:-1, 1:-1] * 4
                + a[2:, 1:-1]
                + a[:-2, 1:-1]
                + a[1:-1, :-2]
                + a[1:-1, 2:]
            ) / 8

    @staticmethod
    def direction(x, y):
        x, y = np.broadcast_arrays(x, y)
        return np.stack(
            (np.sin(x), np.sin(y) * np.cos(x), np.cos(y) * np.cos(x)), axis=-1
        )

    def trace(self, x, y, volume=0):
        a = self.chart
        i = np.clip((x + 1.5) / 3, 0, 0.99999) * (self.nx - 1)
        j = np.clip((y + 1.43) / 3.74, 0, 0.99999) * (self.ny - 1)
        b = i.astype(int)
        c = j.astype(int)
        t = i - b
        s = j - c
        r = (a[c, b] * (1 - t) + a[c, b + 1] * t) * (1 - s) + (
            a[c + 1, b] * (1 - t) + a[c + 1, b + 1] * t
        ) * s
        return self.center + self.direction(x, y) * (
            r[..., None] * self.radii + np.expand_dims(volume, -1)
        )


def _fade(cap, entry, rng, n):
    """Irregular short hairs under the sweep and a separate clipped temple band."""
    a = rng.random((n, 1))
    sign = rng.choice([-1.0, 1.0], (n, 1))
    seam = rng.uniform(-entry, 1.95, (n, 1))
    edge = 1.28 - 0.48 * ramp((-seam - 0.27) / 0.65) + 0.07 * ramp((seam - 0.45) / 0.75)
    x = sign * edge * (a**1.08 - 0.047 - 0.23 * ramp((seam - 0.15) / 1.22))
    y = seam - 0.15 * a**2 + rng.normal(0, 0.014, (n, 1))
    short = ramp((abs(x) - 0.87) / 0.29)
    t = np.linspace(0, 1, 10)[None, :]
    z = t * (1 - 0.82 * short) * rng.uniform(0.23, 0.51, (n, 1))
    y = y + z * (0.96 + 0.15 * np.sin(x * 7)) + t * rng.normal(0, 0.015, (n, 1))
    x = x + sign * z * (0.57 - a * 0.66)
    v = np.sin(2.88 * t) * rng.uniform(0.016, 0.090, (n, 1)) * (1 - 0.70 * short)
    paths = cap.trace(x, y, (v - 0.002) * cap.unit)
    radii = (
        rng.uniform(0.00083, 0.00134, (n, 1))
        * cap.unit
        * (1 - 0.91 * t**2.9)
        * (1 - short * 0.19)
    )
    return paths, radii


def _clip_temples(cap, rng, n):
    """Clip a fade into the swept side and leave an open arc for each ear."""
    az = rng.uniform(0.84, 2.54, (n, 1))
    u = rng.uniform(0, 1, (n, 1))
    side = rng.choice([-1.0, 1.0], (n, 1))
    t = np.linspace(0, 1, 6)[None, :]
    ear = np.exp(-(((az - 1.52) / 0.41) ** 4))
    lower = -0.141 + 0.204 * ear + 0.29 * ramp((1.24 - az) / 0.39)
    v = lower + u * (0.575 - lower)
    # Filter out a thin random boundary so the cut graduates softly.
    keep = (rng.random((n, 1)) < ramp(u / 0.49) * ramp((az - 0.84) / 0.27))[:, 0]
    az = az[keep] + t * rng.uniform(0.038, 0.106, (sum(keep), 1))
    v = v[keep] + t * rng.uniform(-0.023, 0.023, (sum(keep), 1))
    pitch = np.arctan2(-np.cos(az), v)
    tilt = side[keep] * np.arctan2(np.sin(az), np.hypot(np.cos(az), v))
    lift = np.sin(t * 1.74) * cap.unit * (0.009 + 0.032 * u[keep])
    p = cap.trace(tilt, pitch, lift)
    r = cap.unit * rng.uniform(0.00111, 0.00165, (sum(keep), 1)) * (1 - 0.94 * t**2)
    return p, r


def _part(cap, entry, rng, n):
    """Interleave the roots across the crown. Fine growth borders the part."""
    t = np.linspace(0, 1, 18)[None, :]
    sign = rng.choice([-1.0, 1.0], (n, 1))
    v = rng.random((n, 1))
    edge = rng.random((n, 1)) < 0.42
    a = np.where(edge, v * 0.91, rng.uniform(0, 0.52, (n, 1)))
    y = np.where(edge, -entry - 0.044 - 0.14 * a * a, -entry + v * 2.64)
    y += rng.normal(0, 0.019, (n, 1))
    seam = ramp((y + 0.67) / 1.92)
    x = sign * (
        a
        - 0.067
        - 0.24 * seam
        + t * rng.uniform(0.26, 0.67, (n, 1)) * (1 - 0.60 * seam) * (1 - 0.60 * a)
    )
    y = y + t * rng.uniform(0.12, 0.55, (n, 1))
    v = np.sin(2.60 * t) ** 0.8 * rng.uniform(0.025, 0.165, (n, 1))
    p = cap.trace(x, y, v * cap.unit)
    r = cap.unit * rng.uniform(0.0009, 0.00146, (n, 1)) * (1 - 0.97 * t**2)
    return p, r


def _guide(cap, ref, entry, sign, rank, layer, rng, *, fan, wave, travel, loose):
    """A scalp meridian rolls into an arcing free section. Visibility is
    measured independently in elevation and profile, with back support
    overriding the silhouette when the garment envelope would intersect."""
    u = cap.unit
    t = np.linspace(0, 1, 23)
    s = rank
    start = -entry + s * 2.57
    side = 0.008 + 0.65 * (1 - layer) ** 1.7 + rng.uniform(0, 0.046)
    side *= 1 - 0.65 * rank**2
    side -= 0.065 + 0.25 * ramp((rank - 0.34) / 0.54)
    # The part opens transversely before the pitch rolls behind the ears.
    exit_angle = 1.04 * (1 - s**1.40) + 0.04
    exit_angle += rng.uniform(-0.058, 0.058)
    release = 1.61 - 0.65 * layer**2 - 0.19 * loose
    pitch = start + (release - start) * t**1.72
    tilt = side + (exit_angle - side) * np.sin(np.pi * 0.5 * t)
    tilt += 0.17 * (1 - s) * np.sin(np.pi * t)
    roll = np.minimum(ref.lift / u * 0.57, 0.49) * (0.24 + 0.84 * layer)
    lift = roll * (1 - np.exp(-t * 8)) * (1 - 0.44 * t) * (0.99 - 0.23 * s)
    lift += (0.17 * (1 - s) + 0.25 * layer + 0.15 * loose) * ramp((t - 0.36) / 0.57)
    contour = cap.trace(sign * tilt, pitch, lift * u)
    # Limit gross asymmetry from very thick hair or perspective in the sheet.
    contour[:, 2] = np.minimum(contour[:, 2], cap.eye[2] + 1.35 * u)
    # At the shoulder, use the measured outermost tufts only for loose locks.
    end = ref.length * travel * rng.uniform(0.831, 1.04) * (1 - 0.25 * (1 - s) ** 3)
    if loose:
        end *= rng.uniform(0.60, 1.11)
    t = np.linspace(0, 1, 39)
    a = contour[-1]
    z = a[2] + (cap.eye[2] - end - a[2]) * t
    drop = cap.eye[2] - z
    core, outer, depth, edge = ref.widths(drop)
    c = np.clip(core / u, 0.78, 1.88)
    f = np.clip(outer / u, 1.06, 3.55)
    # A soft fan with wind torque; changing phase across layers produces
    # overlapping, nested S-bends, instead of concentric copies of a wave.
    bias = rng.normal(0, 0.124)
    m = ramp(t / rng.uniform(0.43, 0.65))
    width = (c * (0.94 + 0.21 * layer) * (1 - s**1.45) + bias) * fan
    if loose:
        m = ramp(t / rng.uniform(0.37, 0.88))
        width = f * rng.uniform(0.50, 0.78) * fan
    phase = rng.uniform(-0.70, 0.70) + layer * 4.27 + 2.82 * s + sign * 0.83
    turns = 2 * np.pi * rng.uniform(1.00, 1.60)
    curls = phase + turns * t
    if loose:
        width *= 0.80 + 0.17 * np.sin(np.pi * t)
    curl = (wave + (0.31 if loose else 0)) * np.sin(curls)
    wind = 0.14 * np.sin(np.pi * t) ** 2 + 0.34 * np.cos(7 * t + layer)
    x = a[0] + (sign * u * width - a[0]) * m
    x += u * ramp(t / 0.46) * (curl + wind)
    if loose:
        x += sign * u * 0.58 * np.sin(t * 5.35) * ramp(t / 0.31)
    # Smooth saturating head-to-shoulder clearance. The broad underlayer
    # carries over the collar, while the near layers retain their own depth.
    room = np.clip((edge + depth) * 0.5 / u, 0.96, 3.45)
    arc = room * (0.21 + 0.23 * s + 0.41 * layer)
    fill = np.maximum(arc, 1.43 + 0.56 * layer + 0.14 * s)
    if loose:
        fill += rng.uniform(0.0, 0.55)
    y = a[1] + (u * fill + cap.center[1] - a[1]) * ramp(t / 0.44)
    y += (
        u
        * ramp(t / 0.32)
        * (0.29 * np.cos(curls) + 0.44 * np.sin(np.pi * t) + 0.28 * layer)
    )
    # Analytic rounded shoulder support with a soft minimum distance.
    if loose:
        y += u * 0.38 * ramp(t / 0.23) * np.sin(np.pi * t * 1.81 + phase)
    guard = cap.center[1] + u * (
        0.65
        + 1.47 * ramp((drop / u - 0.02) / 1.36)
        - 0.65 * ramp((drop / u - 2.12) / 0.97)
    )
    guard -= u * 0.49 * ramp((abs(x) / u - 1.05) / 1.21)
    y = guard + u * 0.18 * np.logaddexp(0, (y - guard) / (0.18 * u))
    tail = np.column_stack((x, y, z))
    curve = np.concatenate((contour, tail[1:]))
    for _ in range(11):
        curve[1:-1] = (curve[2:] + curve[1:-1] * 2 + curve[:-2]) * 0.25
    return curve


def _crown(cap, ref, rank, layer, sign, rng, travel, wave):
    """Overlapping longitudinal locks bridge the seam behind the vertex."""
    a = cap.unit
    t = np.linspace(0, 1, 22)
    start = rng.uniform(-0.61, 0.05)
    pitch = start + (1.23 - start) * t
    tilt = sign * (rank * 0.51 - 0.13 + 0.086 * np.sin(np.pi * t))
    height = (0.043 + 0.145 * layer) * a * np.sin(t * 1.93) ** 0.63
    p = cap.trace(tilt, pitch, height)
    t = np.linspace(0, 1, 36)
    end = ref.length * rng.uniform(0.72, 1.04) * travel
    z = p[-1, 2] + t * (cap.eye[2] - end - p[-1, 2])
    phase = rank * 3.65 + sign * 0.76 + rng.uniform(-0.43, 0.43)
    x = p[-1, 0] + a * (
        sign * rank * 0.71 + wave * np.sin(t * 9 + phase) + 0.43 * np.sin(5 * t)
    ) * ramp(t / 0.55)
    spread = (
        0.431 + 0.227 * np.sin(t * 7 + phase) + 0.43 * layer + 0.581 * np.sin(t * np.pi)
    )
    y = p[-1, 1] + a * (spread + 0.49) * ramp(t / 0.49)
    y = np.maximum(
        y,
        cap.center[1]
        + a * (1.0 + 1.24 * ramp((cap.eye[2] - z) / a / 1.36) - 0.49 * t**4),
    )
    q = np.concatenate((p, np.column_stack((x, y, z))[1:]))
    for _ in range(10):
        q[1:-1] = (q[2:] + q[1:-1] * 2 + q[:-2]) * 0.25
    return q


def _fringe(cap, entry, sign, rng, length, fly):
    """Free temple lock from the part over the brow, with asymmetric length."""
    t = np.linspace(0, 1, 21)
    u = cap.unit
    width = rng.uniform(0.76, 0.84) + 0.042 * fly
    angle = sign * (0.083 + width * np.sin(t * np.pi * 0.56))
    pitch = -entry - (1.64 - entry) * t**1.9
    lift = (1 - np.exp(-t * 8)) * (0.255 - 0.18 * t) + 0.081 * t**4
    p = cap.trace(angle, pitch, lift * u)
    start = p[-1]
    t = np.linspace(0, 1, 24)
    z = start[2] - t * u * length
    f = ramp(length / 1.81)
    x = start[0] + sign * u * (
        (0.01 + 0.16 * fly) * t + 0.124 * f * np.sin(t * 4.75) - 0.13 * t**4
    )
    y = start[1] - u * (
        (0.345 + 0.101 * fly) * ramp(t / 0.73)
        + 0.054 * f * np.sin(t * 4.69)
        + 0.187 * f * t
    )
    y -= u * 0.065 * f * ramp(t / 0.50)
    y += u * (1 - f) * (0.040 + 0.291 * fly) * ramp(t / 0.56)
    path = np.concatenate((p, np.column_stack((x, y, z))[1:]))
    for _ in range(2):
        path[1:-1] = (path[2:] + path[1:-1] * 2 + path[:-2]) * 0.25
    return path


def sweep(
    body,
    rig,
    sheet,
    *,
    seed=42,
    fan=1.0,
    wave=0.45,
    travel=0.905,
    pigment=0.90,
    locks=48,
    density=1.0,
    fringe=1.0,
    eyes=("eye.L", "eye.R"),
    head="head",
):
    """Fit a three-view full-length study and return the bound native curves."""
    import bpy

    if min(fan, travel, density) <= 0 or locks < 6 or wave < 0 or not 0 < pigment < 1:
        raise ValueError("Invalid mane dimensions")
    bpy.context.view_layer.update()
    cap = Scalp(body, rig, eyes)
    ref = Silhouette(_read(sheet), cap.height)
    rng = np.random.default_rng(seed)
    u = cap.unit
    entry = np.clip(
        np.arccos(np.clip((1.24 * u - ref.lift) / u, 0.25, 0.84)), 0.85, 1.08
    )
    ref.length = np.clip(ref.length, 2.3 * u, 7.2 * u)
    print("Mane fit: crown, length, forehead", ref.lift, ref.length, entry, flush=True)
    collection = bpy.data.collections.new("Hair | Centre part")
    bpy.context.scene.collection.children.link(collection)
    result = []

    def layer(label, p, r, melanin, roughness):
        # Shading by filament and by layer rather than a single uniform tint.
        material = shader(
            label,
            melanin,
            roughness,
            red=0.11,
            radial=0.47,
            random_color=0.104,
            random_roughness=0.122,
        )
        material.diffuse_color = (0.036, 0.019, 0.017, 1)
        q = cap.surface.rebind(p, fade=0.086, clearance=-u * 0.004)[0]
        obj = add_strands(label, q, r, material, collection)
        obj.matrix_world = body.matrix_world
        bpy.context.view_layer.update()
        attach(obj, rig, head)
        result.append(obj)

    layer(
        "Short crop",
        *_fade(cap, entry, rng, round(26500 * density)),
        min(0.99, pigment + 0.04),
        0.415,
    )
    layer(
        "Part growth", *_part(cap, entry, rng, round(16400 * density)), pigment, 0.392
    )
    layer(
        "Temple fade", *_clip_temples(cap, rng, round(19200 * density)), pigment, 0.435
    )
    extra = np.random.default_rng(seed * 127 + 2)
    layer(
        "Side graduation",
        *_clip_temples(cap, extra, round(14000 * density)),
        pigment,
        0.452,
    )
    containers = {}

    def scatter(guide, count, width, label, *, samples=65):
        n = max(8, round(count * density))
        pack = lock_bundle(
            guide,
            n,
            width * u,
            samples=samples,
            clusters=max(4, n // 52),
            flyaway=0.027,
            tip_spread=0.082,
            seed=int(rng.integers(2**30)),
            waves=[(u * 0.98, u * 0.012, u * 0.17), (u * 0.33, u * 0.004, u * 0.12)],
            wave_start=0.04,
            wave_rise=0.33,
            root_radius=u * 0.00131,
            tip_ratio=0.078,
        )
        p = pack["paths"]
        # Reduce the fuzz at the lock's silhouette. Scatter near the scalp
        # stays broad so the roots remain distributed, particularly at the part.
        g = pack["guide"]
        p = (
            g
            + (p - g)
            * (0.71 + 0.20 * np.exp(-np.linspace(0, 1, samples) * 17))[None, :, None]
        )
        containers.setdefault(label, []).append(
            (p.astype("f"), pack["radii"].astype("f"))
        )

    for sign in (-1, 1):
        for j in range(locks):
            level = (j % 3) / 2.0
            layer_rank = 0.12 + 0.75 * level + rng.uniform(-0.097, 0.097)
            rank = (j + rng.random()) / locks
            guide = _guide(
                cap,
                ref,
                entry,
                sign,
                rank,
                layer_rank,
                rng,
                fan=fan,
                wave=wave,
                travel=travel,
                loose=False,
            )
            scatter(
                guide,
                348,
                0.182 if level < 0.9 else 0.15,
                "Silk" if level > 0.8 else "Mantle",
            )
        for j in range(max(3, locks // 6)):
            guide = _guide(
                cap,
                ref,
                entry,
                sign,
                rng.uniform(0.02, 0.49),
                rng.uniform(0.49, 0.87),
                rng,
                fan=fan,
                wave=wave,
                travel=travel,
                loose=True,
            )
            scatter(
                guide, rng.integers(32, 126), rng.uniform(0.037, 0.09), "Loose arcs"
            )
        if fringe > 0:
            for short in (False, True):
                distance = (3.08 if sign > 0 else 0.52) * fringe
                guide = _fringe(
                    cap, entry, sign, rng, distance * (0.79 if short else 1), short
                )
                scatter(
                    guide,
                    94 if short else 452,
                    0.034 if short else 0.097,
                    "Temple",
                    samples=49,
                )
    for j in range(max(8, locks // 3)):
        rank = (j + 1) / max(8, locks // 3)
        guide = _crown(
            cap, ref, rank, rng.uniform(0.42, 0.86), (-1.0) ** j, rng, travel, wave
        )
        scatter(guide, 290, 0.168, "Crown")
    for name, items in containers.items():
        p, r = (np.concatenate(y) for y in zip(*items))
        highlight = name in ("Silk", "Temple")
        layer(name, p, r, pigment - 0.028 * highlight, 0.35 if highlight else 0.384)
    bpy.context.view_layer.update()
    return result
