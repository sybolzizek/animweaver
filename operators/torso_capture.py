"""Register an orthographic front/back/profile study to a posed torso."""

from pathlib import Path
import numpy as np


def capture(sheet, output):
    from PIL import Image
    from scipy.ndimage import label
    from .portrait_run.surface_pass import session, model_paths
    from .surface_edit.relief import moge_geometry

    rgb = np.asarray(Image.open(sheet).convert("RGB"))
    components, count = label(rgb.mean(2) > 12)
    if count < 3:
        raise ValueError("Expected three separated silhouettes on black")
    ids = np.argsort(np.bincount(components.ravel())[1:])[-3:] + 1
    masks = sorted([components == i for i in ids], key=lambda m: np.where(m)[1].mean())
    model = session(model_paths()[0])
    for name, mask in zip(("front", "back", "profile"), masks):
        x = np.where(mask)[1]
        roi = slice(max(0, x.min() - 10), x.max() + 11)
        mask = mask[:, roi]
        im = np.where(mask[..., None], rgb[:, roi], 0)
        obs = moge_geometry(model, im, tokens=1450, mirror=True)
        print(name, im.shape, np.median(obs["confidence"][mask]), flush=True)
        np.savez_compressed(Path(output) / (name + ".npz"), mask=mask, **obs)


def snapshot(obj, rig, path):
    """Export the evaluated neutral carrier. Rigify, metres, Z-up, facing -Y."""
    import bpy

    graph = bpy.context.evaluated_depsgraph_get()
    mesh = obj.evaluated_get(graph).data
    mesh.calc_loop_triangles()
    p = np.array([v.co[:] for v in mesh.vertices])
    f = np.array([t.vertices[:] for t in mesh.loop_triangles])

    def joint(name):
        return np.array(
            (
                obj.matrix_world.inverted()
                @ rig.matrix_world
                @ rig.pose.bones["DEF-" + name].head
            )[:]
        )

    shoulder = joint("upper_arm.L")
    center = (shoulder + joint("upper_arm.R")) / 2
    base, neck = joint("spine.001"), joint("spine.005")
    radius = abs(shoulder[0] - center[0])

    def ramp(x):
        t = np.clip(x, 0, 1)
        return t * t * (3 - 2 * t)

    z = p[:, 2]
    upper = {g.index for g in obj.vertex_groups if g.name.startswith("DEF-upper_arm")}
    trunk = {
        g.index
        for g in obj.vertex_groups
        if g.name.startswith(("DEF-spine", "DEF-shoulder"))
    }
    support = np.array(
        [sum(g.weight for g in v.groups if g.group in trunk) for v in mesh.vertices]
    )
    arm = np.array(
        [sum(g.weight for g in v.groups if g.group in upper) for v in mesh.vertices]
    )
    mobility = ramp((z - base[2]) / radius * 2) * ramp((neck[2] - z) / radius * 3)
    mobility *= np.clip(support + arm * ramp((z - center[2]) / radius + 0.8), 0, 1)
    np.savez(path, p=p, f=f, mobility=mobility, center=center, radius=radius)


def register(p, center, radius, views):
    """Calibrate by shoulder span and superior border, using the same vertical scale in profile."""
    from .reference_shape import Observation, View

    span = np.ptp(p[abs(p[:, 2] - center[2]) < radius * 0.08, 0])
    top = p[abs(abs(p[:, 0] - center[0]) - radius) < radius * 0.035, 2].max()
    estimates = []
    result = []
    for sign, data in zip((1, -1, 0), views):
        mask = data["mask"]
        y, x = np.where(mask)
        if sign:
            cx = np.median(x[y - y.min() < mask.shape[0] * 0.05])
            width = mask.sum(1)
            scale = np.percentile(width, 95) / span
            edge = abs(abs(x - cx) - radius * scale) < scale * radius * 0.035
            cy = y[edge].min() + top * scale
            estimates.append((scale, cy))
            cam = [
                [sign * scale, 0, 0, cx - sign * scale * center[0]],
                [0, 0, -scale, cy],
            ]
        else:
            scale, cy = np.mean(estimates, axis=0)
            row = np.where(mask[round(cy - center[2] * scale)])[0]
            section = p[
                (abs(p[:, 2] - center[2]) < radius * 0.06)
                & (abs(p[:, 0] - center[0]) < radius * 0.68),
                1,
            ]
            offset = (
                row.min() + row.max() - scale * (section.min() + section.max())
            ) * 0.5
            cam = [[0, scale, 0, offset], [0, 0, -scale, cy]]
        result.append(
            Observation(
                View(mask, cam),
                data["depth"],
                data["normals"],
                data["confidence"],
                1 if sign else 0.35,
            )
        )
    return result


def detail_normals(normal, mask, sigma):
    """Recover local slope contrast without sharpening the outer silhouette."""
    from scipy.ndimage import gaussian_filter

    weight = gaussian_filter(mask.astype(float), sigma)
    mean = gaussian_filter(normal * mask[..., None], (sigma, sigma, 0)) / np.maximum(
        weight[..., None], 1e-6
    )
    residual = normal - mean
    gain = np.clip((weight - 0.8) * 5, 0, 1)
    length = np.linalg.norm(residual, axis=2)
    result = (
        normal
        + residual
        * (gain * np.minimum(0.75, 0.17 / np.maximum(length, 1e-6)))[..., None]
    )
    return result / np.maximum(1e-8, np.linalg.norm(result, axis=2, keepdims=True))


def solve(folder, output="relief.npy"):
    from .reference_shape import fit, normals

    folder = Path(folder)
    a = np.load(folder / "carrier.npz")
    p, f, m = a["p"], a["f"], a["mobility"]
    views = register(
        p,
        a["center"],
        float(a["radius"]),
        [np.load(folder / (v + ".npz")) for v in ("front", "back", "profile")],
    )
    for obs in views:
        obs.normals = detail_normals(
            obs.normals, obs.view.mask, float(a["radius"]) * obs.view.scale[0] * 0.16
        )
        # Discard the unreliable border of cropped studies.
        t = np.minimum(np.arange(len(obs.depth)), np.arange(len(obs.depth))[::-1])
        obs.confidence *= np.clip(t[:, None] / (0.14 * len(t)), 0, 1)
    # Work only on the active surface and a fixed boundary ring.
    faces = f[(m[f] > 0).any(1)]
    ids, local = np.unique(faces.ravel(), return_inverse=True)
    local = local.reshape(-1, 3)
    origin = p[ids]
    n = normals(origin, local)
    q = origin.copy()
    for limit in (0.024, 0.013, 0.007):
        candidate, report = fit(
            q,
            local,
            views,
            mobility=m[ids],
            limit=limit,
            depth_weight=0.006,
            smoothing=0.12,
        )
        print(report)
        d = ((candidate - origin) * n).sum(1)
        q = origin + d[:, None] * n
    delta = np.zeros(len(p))
    delta[ids] = d
    np.save(folder / output, delta)


def attach(obj, delta):
    """Transport the solved height on live normals after deformation and subdivision."""
    import bpy

    if not np.isfinite(delta).all() or delta.shape != (
        len(obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices),
    ):
        raise ValueError("Relief requires the same evaluated topology")
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    sums = np.zeros(len(delta))
    counts = np.zeros(len(delta))
    for poly in evaluated.polygons:
        idx = np.array(poly.vertices[:])
        sums[idx] += poly.area
        counts[idx] += 1
    rest_area = sums / np.maximum(counts, 1)
    mesh = bpy.data.meshes.new("Surface offsets")
    mesh.vertices.add(len(delta))
    mesh.vertices.foreach_set(
        "co",
        np.column_stack([delta, rest_area, np.zeros(len(delta))]).astype("f").ravel(),
    )
    mesh.update()
    store = bpy.data.objects.new(mesh.name, mesh)
    bpy.context.scene.collection.objects.link(store)
    store.hide_render = True
    store.hide_set(True)
    tree = bpy.data.node_groups.new("Captured surface", "GeometryNodeTree")
    for io in ("INPUT", "OUTPUT"):
        tree.interface.new_socket(
            name="Geometry", in_out=io, socket_type="NodeSocketGeometry"
        )

    def node(name, x, y):
        v = tree.nodes.new(name)
        v.location = (x, y)
        return v

    link = tree.links.new
    info = node("GeometryNodeObjectInfo", -840, 0)
    info.inputs["Object"].default_value = store
    sample = node("GeometryNodeSampleIndex", -590, 0)
    sample.data_type = "FLOAT_VECTOR"
    link(info.outputs["Geometry"], sample.inputs["Geometry"])
    link(
        node("GeometryNodeInputPosition", -840, -280).outputs[0], sample.inputs["Value"]
    )
    link(node("GeometryNodeInputIndex", -840, -370).outputs[0], sample.inputs["Index"])
    xyz = node("ShaderNodeSeparateXYZ", -380, 0)
    link(sample.outputs["Value"], xyz.inputs[0])
    scale = node("ShaderNodeVectorMath", -160, 100)
    scale.operation = "SCALE"
    # Distribute each positive volume over its current support area.
    face = node("GeometryNodeInputMeshFaceArea", -380, -240)
    point = node("GeometryNodeFieldOnDomain", -170, -240)
    point.data_type = "FLOAT"
    point.domain = "POINT"
    link(face.outputs[0], point.inputs["Value"])

    def math_node(op, a, b, x, y):
        v = node("ShaderNodeMath", x, y)
        v.operation = op
        link(a, v.inputs[0])
        if isinstance(b, float):
            v.inputs[1].default_value = b
        else:
            link(b, v.inputs[1])
        return v.outputs[0]

    ratio = math_node("DIVIDE", xyz.outputs[1], point.outputs["Value"], 40, -240)
    atten = math_node("MINIMUM", ratio, 1.0, 240, -240)
    factor = math_node("MULTIPLY", xyz.outputs[0], atten, 440, -160)
    scale.location = (660, 80)
    link(factor, scale.inputs["Scale"])
    link(node("GeometryNodeInputNormal", -380, 120).outputs[0], scale.inputs[0])
    move = node("GeometryNodeSetPosition", 870, 250)
    link(node("NodeGroupInput", -160, 320).outputs[0], move.inputs[0])
    link(scale.outputs[0], move.inputs["Offset"])
    link(move.outputs[0], node("NodeGroupOutput", 1090, 250).inputs[0])
    mod = obj.modifiers.new("Thorax relief", "NODES")
    mod.node_group = tree
    return mod
