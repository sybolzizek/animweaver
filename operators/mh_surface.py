"""Core MakeHuman garment correspondence and per-loop UV transfer."""

from pathlib import Path
import numpy as np


def core_points(base, targets, body):
    p = np.asarray(
        [
            [float(x) for x in line.split()[1:4]]
            for line in Path(base).read_text(encoding="utf8").splitlines()
            if line.startswith("v ")
        ]
    )
    for file, w in targets:
        a = np.loadtxt(file, ndmin=2)
        p[a[:, 0].astype(int)] += w * a[:, 1:]
    ref = np.asarray(body, float)
    mapped = p[:, [0, 2, 1]] * [0.1, -0.1, 0.1]
    tr = np.median(ref - mapped[: len(ref)], axis=0)
    if np.max(abs(mapped[: len(ref)] + tr - ref)) > 1e-5:
        raise ValueError("base/targets do not match body order")
    return p, tr


def uvdata(obj, group=None):
    vt = []
    faces = []
    uv = []
    current = None
    for line in Path(obj).read_text(encoding="utf8").splitlines():
        if line.startswith("vt "):
            vt.append([float(x) for x in line.split()[1:3]])
        if line.startswith("g "):
            current = line.split()[1]
        if line.startswith("f ") and (group is None or group == current):
            f = [x.split("/") for x in line.split()[1:]]
            faces.append([int(x[0]) - 1 for x in f])
            uv.extend([int(x[1]) - 1 for x in f])
    return faces, np.array(vt)[uv]


def transfer(mesh, faces, uv):
    ids = np.empty(len(mesh.loops), "i")
    mesh.loops.foreach_get("vertex_index", ids)
    if not np.array_equal(ids, np.concatenate(faces)) or len(ids) != len(uv):
        raise ValueError("UV topology mismatch")
    layer = mesh.uv_layers.new(name="Core UV")
    layer.data.foreach_set("uv", np.asarray(uv, "f").ravel())
    mesh.uv_layers.active = layer


def fit_proxy(base, tr, filename):
    filename = Path(filename)
    scale = np.ones(3)
    start = False
    rows = []
    for line in filename.read_text(encoding="utf8").splitlines():
        w = line.split()
        if not w or w[0].startswith("#"):
            continue
        if w[0].endswith("_scale"):
            i = "xyz".index(w[0][0])
            scale[i] = abs(base[int(w[1]), i] - base[int(w[2]), i]) / float(w[3])
        elif w[0] == "obj_file":
            obj = filename.parent / w[1]
        elif w[0] == "verts":
            start = True
        elif start and w[0].isdigit():
            if len(w) == 1:
                rows.append(base[int(w[0])])
            elif len(w) == 9:
                rows.append(
                    np.array(w[3:6], float) @ base[np.array(w[:3], int)]
                    + scale * np.array(w[6:], float)
                )
            else:
                raise ValueError("unsupported mapping")
        elif rows:
            break
    f, uv = uvdata(obj)
    if not rows or np.max(np.concatenate(f)) >= len(rows):
        raise ValueError("proxy correspondence incomplete")
    return np.array(rows)[:, [0, 2, 1]] * [0.1, -0.1, 0.1] + tr, f, uv


def split_overlay(mesh, uv, image, *, threshold=0.5):
    """Identify the transparent UV island of a layered asset by source alpha."""
    import numpy as np

    width, height = image.size
    if width < 1 or height < 1 or image.channels != 4:
        raise ValueError("RGBA texture required")
    pixels = np.empty(width * height * 4, "f")
    image.pixels.foreach_get(pixels)
    indices = np.array([p.loop_start for p in mesh.polygons])
    centers = (
        np.add.reduceat(np.asarray(uv), indices, axis=0)
        / np.diff(np.r_[indices, len(uv)])[:, None]
    )
    x, y = np.floor(np.clip(centers, 0, 1) * [width - 1, height - 1]).astype(int).T
    return pixels.reshape(height, width, 4)[y, x, 3] < threshold


def clear_film(name, *, reflection=0.065, roughness=0.08):
    """Thin specular overlay without a refracting solid volume."""
    import bpy

    m = bpy.data.materials.new(name)
    m.use_nodes = True
    tree = m.node_tree
    nodes = tree.nodes
    nodes.clear()
    clear = nodes.new("ShaderNodeBsdfTransparent")
    gloss = nodes.new("ShaderNodeBsdfAnisotropic")
    gloss.inputs["Roughness"].default_value = roughness
    mix = nodes.new("ShaderNodeMixShader")
    mix.inputs[0].default_value = reflection
    out = nodes.new("ShaderNodeOutputMaterial")
    clear.location = (-450, 200)
    gloss.location = (-450, -50)
    mix.location = (-100, 100)
    out.location = (140, 100)
    for a, c in [
        (clear.outputs[0], mix.inputs[1]),
        (gloss.outputs[0], mix.inputs[2]),
        (mix.outputs[0], out.inputs[0]),
    ]:
        tree.links.new(a, c)
    return m


def restore_proxy(mesh, points, faces):
    """Restore original volume only when the proxy topology still agrees."""
    points = np.asarray(points, float)
    if points.shape != (len(mesh.vertices), 3) or not np.isfinite(points).all():
        raise ValueError("Proxy point mismatch")
    idx = np.empty(len(mesh.loops), "i")
    mesh.loops.foreach_get("vertex_index", idx)
    if len(mesh.polygons) != len(faces) or not np.array_equal(
        idx, np.concatenate(faces)
    ):
        raise ValueError("Proxy topology mismatch")
    mesh.vertices.foreach_set("co", points.astype("f").ravel())
    mesh.update()


def feather_strands(mesh, stride, density, seed=0):
    """Thin disjoint fixed-resolution strands by root density without severing tips."""
    import bmesh

    if len(mesh.vertices) % stride or any(
        e.vertices[0] // stride != e.vertices[1] // stride for e in mesh.edges
    ):
        raise ValueError("Strands must be contiguous and independent")
    rng = np.random.default_rng(seed)
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        points = list(bm.verts)
        remove = []
        for i in range(0, len(points), stride):
            if rng.random() >= density(points[i].co):
                remove.extend(points[i : i + stride])
        bmesh.ops.delete(bm, geom=remove, context="VERTS")
        bm.to_mesh(mesh)
        mesh.update()
    finally:
        bm.free()
