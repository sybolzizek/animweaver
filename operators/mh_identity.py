"""Register an HM08 rest body to a front / profile portrait without replacing its rig.

The heavy solve runs outside Blender with the portrait-kit Python environment.
All stored displacements are relative to the exact core mesh with macro targets.
"""

from pathlib import Path
import sys
import numpy as np
from . import mh_surface, mh_core


def _band(x):
    s = np.clip(x, 0, 1)
    return s * s * (3 - 2 * s)


def _brow_field(image, pts, distance):
    """Fit two brow bands in frontal metric units with robust column samples."""
    from scipy.ndimage import gaussian_filter1d

    left, right = pts[[468, 473], :2]
    center = 0.5 * (left + right)
    vector = right - left
    basis = np.array([vector, [-vector[1], vector[0]]]) / distance
    curves = []
    for side, ids in [
        (-1, [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]),
        (1, [336, 296, 334, 293, 300, 276, 283, 282, 295, 285]),
    ]:
        xy = (pts[ids, :2] - center) @ np.linalg.inv(basis)
        xy[:, 0] *= side
        knots = xy[:5]
        knots = knots[knots[:, 0].argsort()]
        x = np.linspace(max(6, knots[0, 0] - 4), min(53, knots[-1, 0] + 1), 64)
        h = np.interp(x, *knots.T) + 1
        scan = np.linspace(-6, 8, 64)
        pixels = (
            center
            + np.stack(
                np.broadcast_arrays(x[:, None] * side, h[:, None] + scan), axis=-1
            )
            @ basis
        )
        i, j = np.rint(pixels).astype(int).transpose(2, 0, 1)
        signal = image[j.clip(0, len(image) - 1), i.clip(0, image.shape[1] - 1)].astype(
            float
        )
        # Match pigmented fibers, rejecting warm skin shadows.
        shade = signal[:, :, 0] * 0.72 + signal[:, :, 1] * 0.28
        sel = (shade < np.clip(np.percentile(shade, 30) * 1.4, 48, 91)) & (
            signal[:, :, 0] < 1.78 * (signal[:, :, 2] + 5)
        )
        centerline = []
        width = []
        for column in sel:
            occupied = scan[column]
            if len(occupied) > 3:
                lo, hi = np.percentile(occupied, [4, 96])
                centerline.append(0.5 * (lo + hi))
                width.append(0.5 * (hi - lo))
            else:
                centerline.append(0)
                width.append(0)
        curves.append(
            np.column_stack(
                (x, h + gaussian_filter1d(centerline, 2), gaussian_filter1d(width, 2))
            )
        )
    # Pool measurements from both sides. The far tail can be occluded by bangs.
    left_curve, right_curve = curves
    x = 0.5 * (left_curve[:, 0] + right_curve[:, 0])
    tilt = np.mean([s[:, 1] for s in curves], axis=0)
    radius = np.clip(np.median([s[:, 2] for s in curves], axis=0), 1.2, 4.0)
    radius *= np.minimum(
        _band(np.arange(len(x)) / 6) ** 0.4, _band(np.arange(len(x))[::-1] / 16) ** 0.5
    )
    return np.column_stack((x, tilt, radius))


def solve(
    kit,
    core,
    targets,
    reference,
    out,
    *,
    front=None,
    profile=None,
    face_gain=1.0,
    definition=0.9,
):
    """Use the kit's calibrated landmark indices as topology correspondences only.

    Jaw anchors are sampled on the target body's own silhouette. Camera magnification
    is determined by the armature's interocular distance. The side outline supplies
    depth independently of the front view. Exclude the upper cranium and shoulders.
    """
    import json
    from scipy.spatial import cKDTree
    from scipy.ndimage import median_filter

    kit = Path(kit)
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    sys.path.insert(0, str(kit.resolve()))
    from geometry import neutral, eye, assets
    import fit
    import skin
    from morph import morph, library

    p, faces, bones, _ = mh_core.read_core(core, targets)
    src, shift = mh_surface.core_points(
        Path(core) / "base.obj", [(Path(core) / file, w) for file, w in targets], p
    )
    ipd = np.linalg.norm(bones["eye.L"][1] - bones["eye.R"][1]) * 1000
    origin = (bones["eye.L"][1] + bones["eye.R"][1]) * 0.5
    P = (p - origin)[:, [0, 2, 1]] * [1000, -1000, -1000]
    valid = np.arange(len(p))
    nominal = (neutral[: len(p)] - eye) * [100, -100, 100]
    base = fit.detect(kit / "calibration/0.png")
    photo, lm = fit.detect(reference, front, True)
    ref = fit.detect(reference, front) * (ipd / 57.7)
    if abs(ref[1, 0]) > ipd * 0.20 or not 1.1 < ref[152, 1] / ipd < 2.2:
        raise ValueError("Need a near frontal reference")
    # Preserve material correspondence through shared HM08 topology.
    active = valid[(nominal[:, 2] > -60) & (nominal[:, 1] < 120)]
    ids = active[
        cKDTree(nominal[active] * [1, 1, 0.115]).query(
            np.column_stack([base[:468, :2], np.full(468, 4.8)])
        )[1]
    ]
    diff = ref[:468] - base[:468]
    target = P[ids].copy()
    target[:, :2] += diff[:, :2] - (P[ids, :2] - nominal[ids, :2]) * 0.85
    # Use the outer jaw, avoiding neck / ear vertices, for lower silhouette.
    for ix in [148, 176, 149, 150, 136, 172, 58, 288, 397, 365, 379, 378, 400, 377]:
        x, y = ref[ix, :2]
        cand = valid[(abs(P[:, 1] - y) < 5) & (P[:, 2] > -48) & (P[:, 0] * x > 0)]
        if len(cand) and y > 35:
            j = cand[np.argmax(abs(P[cand, 0]) - 0.3 * (P[cand, 1] - y) ** 2)]
            ids[ix] = j
            target[ix] = [x, P[j, 1], P[j, 2]]
    a = P[ids]
    r = (target - a).clip([-10, -10, -5], [10, 10, 5])
    r *= (0.3 + 0.7 * _band((a[:, 1] + 40) / 36))[:, None]
    r[:, 1] *= 0.75 + 0.25 * _band((44 - abs(a[:, 0])) / 20)
    mirror = np.array([-1, 1, 1])

    def smooth(q, A, R, reg):
        return fit.solve(q, np.vstack([A, A * mirror]), np.vstack([R, R * mirror]), reg)

    macro, coeff = morph(ids, r)
    q = P + macro[: len(P)] + smooth(P, a, r - macro[ids], 1.0)
    report = {"ipd_mm": ipd, "landmarks": int(len(ids)), "morphs": coeff}
    if profile:
        trace = fit.profile_target(reference, profile, ref[152, 1])
        clean = trace[:, 1]
        smooth_z = median_filter(clean, 5)
        good = (abs(clean - smooth_z) < 6) & (abs(clean - np.median(clean)) < 26)
        trace = trace[good]

        def correspond(coords):
            vi = []
            dz = []
            for y, z in trace:
                cand = valid[(abs(coords[:, 1] - y) < 3) & (abs(coords[:, 0]) < 24)]
                if len(cand):
                    k = cand[
                        np.argmax(coords[cand, 2] - 0.42 * (coords[cand, 1] - y) ** 2)
                    ]
                    vi.append(k)
                    dz.append(z - coords[k, 2])
            return np.array(vi), np.array(dz)

        idx, err = correspond(q)
        shift_z = np.median(err)
        for _ in range(3):
            idx, err = correspond(q)
            residual = np.zeros((len(idx), 3))
            residual[:, 2] = np.clip(err - shift_z, -6, 6) * 0.68
            clear = a[abs(a[:, 0]) > 21][::4]
            q += smooth(
                q, np.vstack([q[idx], clear]), np.vstack([residual, clear * 0]), 0.38
            )
        report["profile_samples"] = len(idx)
    # Convert lip slant and canthus slope residuals to registered muscle directions.
    bank = library()
    rise = ref[13, 1] - ref[[61, 291], 1]
    drive = np.interp(P[:, 0], [-22, 22], np.clip(rise / 5.0 - 0.34, 0, 1))
    q += bank["mouth-angles-up"][: len(q)] * drive[:, None]
    q += bank["mouth-scale-horiz-incr"][: len(q)] * 0.31
    q += bank["eye-corner1-up"][: len(q)] * 0.77
    q += bank["eye-height2-incr"][: len(q)] * 0.32
    influence = (
        _band((P[:, 1] + 61) / 44)
        * _band((132 - P[:, 1]) / 21)
        * _band((P[:, 2] + 62) / 42)
    )
    # Retain the bony orbit center and the scalp silhouette used by attachments.
    influence *= _band((73 - abs(P[:, 0])) / 19)
    D = (q - P) * influence[:, None] * face_gain
    tri = np.array([f[:3] for f in faces])

    def normal(v):
        a, b, c = v[tri].transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    normals = normal(P)
    for gain in [1.0, 0.9, 0.8, 0.68, 0.55, 0.4, 0.25]:
        if np.all((normal(P + D * gain) * normals).sum(1) >= 0):
            break
    else:
        raise ValueError("HM08 registration inverted a face")
    report["accepted_gain"] = gain
    D *= gain
    fitted = src.copy()
    fitted[: len(P)] += D * [0.01, -0.01, 0.01]
    delta = D[:, [0, 2, 1]] * [0.001, -0.001, -0.001]
    np.savez_compressed(
        out / "registered.npz",
        delta=delta,
        base=p,
        source=fitted,
        shift=shift,
        brows=_brow_field(photo, lm, ipd),
        center=origin,
        torso=rectus(p, bones) * definition,
    )
    report["texture"] = skin.bake(reference, front, 2, out)
    _registered_maps(out, assets, p, bones, definition)
    (out / "measurements.json").write_text(json.dumps(report, indent=2))
    return report


def rectus(p, bones):
    """Bilateral abdominal bellies, with tendon breaks scaled to lumbar length."""
    hip = bones["spine04"][1]
    chest = bones["spine01"][1]
    height = chest[2] - hip[2]
    x, y, z = ((p - hip) / height).T
    side = 0.5 + 0.5 * np.tanh(x * 12)
    x = abs(x)
    w = _band((-y - 0.30) * 7) * _band((0.47 - x) * 7)
    t = z - 0.10 * x * x - 0.013 * side
    bulk = np.exp(-(((x - 0.136) / 0.111) ** 2))
    muscle = sum(
        (np.exp(-(((t - h) / 0.088) ** 2)) for h in [0.22, 0.425, 0.63, 0.805])
    )
    tendon = np.exp(-((x / 0.029) ** 2)) * _band((z - 0.08) * 8) * _band((0.88 - z) * 7)
    lateral = (
        np.exp(-(((x - 0.276 - 0.055 * z) / 0.07) ** 2))
        * _band(z * 6)
        * _band((0.86 - z) * 6)
    )
    disp = np.zeros_like(p)
    disp[:, 1] = height * w * (0.007 * tendon - 0.042 * bulk * muscle + 0.009 * lateral)
    return disp


def _pigment(name, rgb, roughness, *, image=None, alpha=False):
    import bpy

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.diffuse_color = (*rgb, 1.0)
    tree = mat.node_tree
    p = tree.nodes.get("Principled BSDF")
    p.inputs["Base Color"].default_value = mat.diffuse_color
    p.inputs["Roughness"].default_value = roughness
    if image:
        tex = tree.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(str(image), check_existing=True)
        if not tex.image.packed_file:
            tex.image.pack()
        tex.location = (-830, 310)
        tree.links.new(tex.outputs["Color"], p.inputs["Base Color"])
        if alpha:
            tree.links.new(tex.outputs["Alpha"], p.inputs["Alpha"])
    return mat, p


def _skin(mesh, path, tint):
    import bpy

    material, p = _pigment(
        "Skin · warm portrait", (0.43, 0.195, 0.108), 0.4, image=path
    )
    tree = material.node_tree
    link = tree.links.new
    p.inputs["Subsurface Weight"].default_value = 0.16
    p.inputs["Subsurface Scale"].default_value = 0.0028
    p.inputs["Specular IOR Level"].default_value = 0.29
    # Rest-space detail will not swim over the skin when the character bends.
    attr = mesh.attributes.get("Dermis rest") or mesh.attributes.new(
        "Dermis rest", "FLOAT_VECTOR", "POINT"
    )
    coords = np.empty(3 * len(mesh.vertices), "f")
    mesh.vertices.foreach_get("co", coords)
    attr.data.foreach_set("vector", coords)
    tex = tree.nodes.new("ShaderNodeAttribute")
    tex.attribute_name = attr.name
    tex.location = (-1060, -180)
    pores = tree.nodes.new("ShaderNodeTexNoise")
    pores.location = (-805, -180)
    link(tex.outputs["Vector"], pores.inputs["Vector"])
    pores.inputs["Scale"].default_value = 1075.0
    pores.inputs["Detail"].default_value = 2.2
    pores.inputs["Roughness"].default_value = 0.61
    bump = tree.nodes.new("ShaderNodeBump")
    bump.location = (-290, -195)
    bump.inputs["Strength"].default_value = 0.375
    bump.inputs["Distance"].default_value = 0.000138
    link(pores.outputs["Fac"], bump.inputs["Height"])
    relief = tree.nodes.new("ShaderNodeTexImage")
    relief.location = (-1070, -545)
    relief.image = bpy.data.images.load(str(path.parent / "Tissue.png"))
    relief.image.colorspace_settings.name = "Non-Color"
    relief.image.pack()
    tissue = tree.nodes.new("ShaderNodeBump")
    tissue.location = (-570, -490)
    tissue.inputs["Distance"].default_value = 0.008
    tissue.inputs["Strength"].default_value = 0.85
    link(relief.outputs["Color"], tissue.inputs["Height"])
    link(tissue.outputs["Normal"], bump.inputs["Normal"])
    link(bump.outputs["Normal"], p.inputs["Normal"])
    gain = tree.nodes.new("ShaderNodeMixRGB")
    gain.location = (-375, 290)
    gain.blend_type = "MULTIPLY"
    gain.inputs[0].default_value = 1
    gain.inputs[2].default_value = (*tint, 1.0)
    link(p.inputs["Base Color"].links[0].from_socket, gain.inputs[1])
    pigment = tree.nodes.new("ShaderNodeTexNoise")
    pigment.location = (-1100, 625)
    pigment.inputs["Scale"].default_value = 129.0
    pigment.inputs["Detail"].default_value = 4.4
    pigment.inputs["Roughness"].default_value = 0.75
    link(tex.outputs["Vector"], pigment.inputs["Vector"])
    freckle = tree.nodes.new("ShaderNodeMapRange")
    freckle.location = (-810, 625)
    freckle.inputs["To Min"].default_value = 0.68
    freckle.inputs["To Max"].default_value = 1.28
    link(pigment.outputs["Fac"], freckle.inputs["Value"])
    vary = tree.nodes.new("ShaderNodeMixRGB")
    vary.location = (-155, 450)
    vary.blend_type = "MULTIPLY"
    vary.inputs[0].default_value = 0.89
    link(gain.outputs[0], vary.inputs[1])
    link(freckle.outputs[0], vary.inputs[2])
    link(vary.outputs[0], p.inputs["Base Color"])
    rough = tree.nodes.new("ShaderNodeMapRange")
    rough.location = (-510, -40)
    rough.inputs["To Min"].default_value = 0.25
    rough.inputs["To Max"].default_value = 0.76
    contrast = tree.nodes.new("ShaderNodeMixRGB")
    contrast.inputs[0].default_value = 0.47
    contrast.location = (-610, 200)
    link(pores.outputs["Fac"], contrast.inputs[1])
    link(pigment.outputs["Fac"], contrast.inputs[2])
    link(contrast.outputs[0], rough.inputs["Value"])
    link(rough.outputs[0], p.inputs["Roughness"])
    if not len(mesh.materials):
        mesh.materials.append(material)
    for i in range(len(mesh.materials)):
        mesh.materials[i] = material


def _new_mesh(label, points, faces, mat, rig, bone, *, uv=None, sub=0):
    import bpy
    from .costume_bind import attach

    data = bpy.data.meshes.new(label)
    data.from_pydata(np.asarray(points).tolist(), [], faces)
    data.update()
    data.polygons.foreach_set("use_smooth", np.ones(len(faces), bool))
    obj = bpy.data.objects.new(label, data)
    rig.users_collection[0].objects.link(obj)
    data.materials.append(mat)
    if uv is not None:
        mh_surface.transfer(data, faces, uv)
    if sub:
        m = obj.modifiers.new("Optical smoothing", "SUBSURF")
        m.levels = m.render_levels = sub
    obj.matrix_world = rig.matrix_world
    bpy.context.view_layer.update()
    attach(obj, rig, bone)
    return obj


def _eyes(rig, assets, fit):
    import bpy

    mat, p = _pigment(
        "Iris · umber",
        (0.12, 0.061, 0.023),
        0.29,
        image=assets / "eyes/materials/brown_eye.png",
        alpha=True,
    )
    p.inputs["Specular IOR Level"].default_value = 0.09
    gain = mat.node_tree.nodes.new("ShaderNodeMixRGB")
    gain.blend_type = "MULTIPLY"
    gain.inputs[0].default_value = 1.0
    gain.inputs[2].default_value = (0.58, 0.55, 0.51, 1.0)
    gain.location = (-370, 190)
    mat.node_tree.links.new(p.inputs["Base Color"].links[0].from_socket, gain.inputs[1])
    mat.node_tree.links.new(gain.outputs[0], p.inputs["Base Color"])
    p.inputs["Coat Weight"].default_value = 0.075
    p.inputs["Coat Roughness"].default_value = 0.17
    points, faces, uv = mh_surface.fit_proxy(
        fit["source"], fit["shift"], assets / "eyes/high-poly/high-poly.mhclo"
    )
    faces = np.array(faces)
    uv = uv.reshape(len(faces), -1, 2)
    for side, sign in [("L", 1), ("R", -1)]:
        old = bpy.data.objects.get("Eye | " + side)
        if old:
            old.hide_render = old.hide_viewport = True
        mask = points[faces, 0].mean(axis=1) * sign > 0
        used, order = np.unique(faces[mask], return_inverse=True)
        _new_mesh(
            "Iris | " + side,
            points[used],
            order.reshape(-1, faces.shape[1]).tolist(),
            mat,
            rig,
            "eye." + side,
            uv=uv[mask].reshape(-1, 2),
            sub=2,
        )


def _arc(bvh, center, brows, rig, side, mat, hair, *, density=200, thickness=1.0):
    import bpy
    from .costume_bind import attach

    sign = 1 if side == "L" else -1

    def seat(x, d, u):
        offset = np.array([x * sign, -80, -d]) * 0.001
        hit, n, *_ = bvh.ray_cast(center + offset, (0, 1, 0), 0.145)
        if hit is None:
            raise ValueError("Brow outside the fitted head")
        return np.array(hit) + np.array(n) * u * 0.001

    x, d, r = brows.T
    r = r * thickness
    rings = 9
    strip = []
    faces = []
    for i in range(len(x)):
        for j, t in enumerate(np.linspace(-1, 1, rings)):
            strip.append(
                seat(x[i], d[i] + t * max(0.03, r[i]), 0.08 + 0.21 * (1 - t**2))
            )
            if i > 0 and j > 0:
                k = len(strip) - 1
                quad = [k - rings - 1, k - rings, k, k - 1]
                faces.append(quad if sign < 0 else quad[::-1])
    ribbon = _new_mesh("Frontal arch | " + side, strip, faces, mat, rig, "head", sub=1)
    mod = ribbon.modifiers.new("Follicle bed", "SOLIDIFY")
    mod.thickness = 0.00016
    # Follow the planes of the underlying brow bone rather than a flat decal.
    rng = np.random.default_rng(78 + sign)
    curve = bpy.data.curves.new("Brow fibers | " + side, type="CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = 0.000092
    curve.bevel_resolution = 1
    curve.materials.append(hair)
    x0 = x[0]
    x1 = x[-1]
    span = x1 - x0
    for _ in range(density):
        xi = rng.uniform(x0, x1 - 2)
        xf = min(x1, xi + rng.uniform(3, 8))
        t = np.linspace(0, 1, 7)
        xx = xi + (xf - xi) * t
        z = rng.uniform(-0.48, 1.16) - (1.05 - 0.65 * (xi - x0) / span) * t**0.7
        dd = np.interp(xx, x, d) + z * np.interp(xx, x, r)
        sp = curve.splines.new("POLY")
        sp.points.add(len(xx) - 1)
        for pt, a, b, h in zip(sp.points, xx, dd, t):
            pt.co = (*seat(a, b, 0.25 + 0.38 * np.sin(h * np.pi)), 1.0)
            pt.radius = 0.09 + 1.45 * (1.0 - h) ** 0.6
    obj = bpy.data.objects.new(curve.name, curve)
    rig.users_collection[0].objects.link(obj)
    obj.matrix_world = rig.matrix_world
    bpy.context.view_layer.update()
    attach(obj, rig, "head")


def _stud(bvh, center, coords, rig, side, mat, radius):
    import bpy
    from .costume_bind import attach

    sign = 1 if side == "L" else -1
    # Infer earlobe from the low, outer part of the pinna in rest space.
    x, y, z = ((coords - center) * 1000).T
    local = (z < 0) & (z > -57) & (y > 42) & (y < 98) & (x * sign > 0)
    reach = (x[local] * sign).max()
    on_ear = local & (x * sign > 0.825 * reach)
    q = coords[on_ear]
    low = np.min(q[:, 2])
    site = np.median(q[q[:, 2] < low + radius * 3.1], axis=0)
    site[0] -= sign * 0.8 * radius
    site[2] += 0.8 * radius
    hit, n, *_ = bvh.ray_cast(
        site + np.array([0.028 * sign, -0.024, 0]), (-0.8 * sign, 0.65, 0), 0.075
    )
    if hit is None:
        raise ValueError("Cannot locate lobule")
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=radius)
    bead = bpy.context.object
    bead.name = "Stud | " + side
    bead.data.materials.append(mat)
    bead.data.polygons.foreach_set("use_smooth", np.ones(len(bead.data.polygons), bool))
    bead.matrix_world = rig.matrix_world.copy()
    bead.location = rig.matrix_world @ (hit + 0.32 * radius * n)
    bpy.context.view_layer.update()
    attach(bead, rig, "head")


def install(
    body,
    rig,
    kit,
    folder,
    *,
    tint=(0.69, 0.51, 0.31),
    stud_radius=0.0032,
    brow_volume=1.0,
):
    """Install non-destructive shape keys and pack all image maps."""
    import bpy
    from mathutils.bvhtree import BVHTree

    data = body.data
    fit = np.load(Path(folder) / "registered.npz")
    assets = Path(kit) / "assets"
    p = np.asarray([v.co[:] for v in data.vertices])
    if p.shape != fit["base"].shape or np.max(abs(p - fit["base"])) > 1.0e-5:
        raise ValueError("Portrait field requires the calibrated HM08 basis mesh")
    if not data.shape_keys:
        body.shape_key_add(name="Basis")
    for name, slot in [
        ("Registered identity", "delta"),
        ("Athletic definition", "torso"),
    ]:
        k = body.shape_key_add(name=name, from_mix=False)
        k.data.foreach_set("co", (p + fit[slot]).astype("f").ravel())
        k.value = 1.0
    data.update()
    mh_surface.transfer(data, *mh_surface.uvdata(assets / "base.obj", "body"))
    _skin(data, Path(folder) / "portrait-skin.png", tint)
    _eyes(rig, assets, fit)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    bvh = BVHTree.FromObject(body, dg)
    base, _ = _pigment("Brow · volume", (0.009, 0.003, 0.002), 0.78)
    fiber, _ = _pigment("Brow · chestnut fiber", (0.029, 0.009, 0.005), 0.65)
    silver, shader = _pigment("Antique silver", (0.69, 0.60, 0.5), 0.21)
    shader.inputs["Metallic"].default_value = 0.91
    for side in "LR":
        _arc(
            bvh,
            fit["center"],
            fit["brows"],
            rig,
            side,
            base,
            fiber,
            thickness=brow_volume,
        )
        if stud_radius > 0:
            _stud(bvh, fit["center"], p + fit["delta"], rig, side, silver, stud_radius)
    bpy.context.view_layer.update()
    return body


def _registered_maps(folder, assets, p, bones, definition):
    """Recover atlas confidence with the same canonical UV chart used by the fit.
    Mask discolored side strands and reconstruct a pose-stable abdominal relief.
    """
    import cv2
    from PIL import Image
    import skin

    image_path = folder / "portrait-skin.png"
    tex = np.asarray(Image.open(image_path)).astype("f")
    h, w = tex.shape[:2]
    stock = np.array(
        Image.open(
            assets
            / "skins/young_caucasian_female2/young_lightskinned_female_diffuse2.png"
        ).convert("RGB"),
        dtype="f",
    )
    coverage = np.asarray(Image.open(folder / "coverage.png")) > 0
    unseen = (~coverage) & (stock[:, :, 0] > 100)
    gain = np.median(tex[unseen] / np.maximum(stock[unseen], 1), axis=0)
    clean = stock * gain
    xyz = skin.raster(w, h)
    u, v, _ = xyz[coverage].T
    # Exclude the cheeks' outer strip and skin picked up inside the eyebrow/hair regions.
    reliability = _band((48 - abs(u)) / 17) * _band((v + 10) / 11)
    reliability *= 0.60 + 0.32 * _band((34 - abs(u)) / 12)
    tex[coverage] = clean[coverage] + reliability[:, None] * (
        tex[coverage] - clean[coverage]
    )
    del stock, clean, xyz
    faces, uv = mh_surface.uvdata(assets / "base.obj", "body")
    uv = uv * [w, -h] + [-0.5, h - 0.5]
    hip = bones["spine04"][1]
    H = bones["spine01"][1][2] - hip[2]
    local = (p - hip) / H
    height = np.zeros((h, w), "f")
    albedo = np.ones((h, w), "f")
    covered = np.zeros((h, w), np.uint8)
    start = 0
    for ids in faces:
        st = uv[start : start + len(ids)]
        start += len(ids)
        q = local[ids]
        if (
            q[:, 1].min() > -0.25
            or q[:, 2].min() > 1.51
            or q[:, 2].max() < -0.1
            or abs(q[:, 0]).min() > 0.59
        ):
            continue
        for j in range(1, len(ids) - 1):
            i = [0, j, j + 1]
            a, b, c = st[i]
            m = np.array([b - a, c - a])
            if abs(np.linalg.det(m)) < 1e-7:
                continue
            x0, y0 = np.floor(st[i].min(0)).astype(int)
            x1, y1 = np.ceil(st[i].max(0)).astype(int)
            Y, X = np.mgrid[max(y0, 0) : min(y1 + 1, h), max(x0, 0) : min(x1 + 1, w)]
            s, t = ((np.stack([X, Y], axis=-1) - a) @ np.linalg.inv(m)).transpose(
                2, 0, 1
            )
            ok = (s >= 0) & (t >= 0) & (s + t <= 1)
            if not ok.any():
                continue
            x, y, z = (np.column_stack([1 - s[ok] - t[ok], s[ok], t[ok]]) @ q[i]).T
            side = 0.5 + 0.5 * np.tanh(x * 11)
            x = abs(x)
            k = (
                _band((-y - 0.32) * 10)
                * _band((0.5 - x) * 10)
                * _band(z * 9)
                * _band((1.46 - z) * 5)
            )
            center = np.exp(-(((x - 0.141) / 0.109) ** 2))
            off = z - 0.034 * side + 0.09 * x + 0.16 * x * x
            belly = sum(
                np.exp(-(((off - u) / 0.093) ** 2)) for u in [0.231, 0.451, 0.668]
            )
            linea = (
                np.exp(-((x / 0.046) ** 2))
                * _band((z - 0.08) * 7)
                * _band((1.11 - z) * 3.6)
            )
            flank = np.exp(-(((x - 0.245 - 0.06 * z) / 0.036) ** 2)) * _band(
                (0.85 - z) * 6
            )
            definition_field = 0.72 * center * belly - 0.20 * linea - 0.18 * flank
            chest = np.exp(
                -(((z - 0.815 - 0.45 * (x - 0.19) ** 2) / 0.037) ** 2)
            ) * _band((0.52 - x) * 7)
            covered[Y[ok], X[ok]] = 1
            height[Y[ok], X[ok]] = definition * k * (definition_field - 0.25 * chest)
            albedo[Y[ok], X[ok]] = 1 + definition * k * (
                0.26 * definition_field - 0.065 - 0.094 * chest
            )
    # Extrapolate UV borders before filtering. Do not dilute displacement at an island edge.
    if covered.any():
        distance, labels = cv2.distanceTransformWithLabels(
            1 - covered, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        pad = (distance > 0) & (distance < 5)
        ids = labels[pad] - 1
        for a in [height, albedo]:
            a[pad] = a[covered != 0][ids]
    tex *= cv2.GaussianBlur(albedo, (0, 0), 1.6)[:, :, None]
    Image.fromarray(tex.clip(0, 255).astype("uint8")).save(image_path)
    hm = cv2.GaussianBlur(height, (0, 0), 1.5)
    Image.fromarray(((hm + 0.5) * 65535).clip(0, 65535).astype("uint16")).save(
        folder / "Tissue.png"
    )
