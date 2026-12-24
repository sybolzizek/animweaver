"""Mitsuba projective path replay for shared UV fields and normal displacement."""

import numpy as np
from scipy.ndimage import gaussian_filter


def skin_layer(mi, fields):
    """Raw linear bitmaps. Convention: v=0 is image row zero."""

    def texture(data):
        return dict(
            type="bitmap",
            bitmap=mi.Bitmap(np.ascontiguousarray(data, dtype="f")),
            raw=True,
            wrap_mode="clamp",
        )

    return mi.load_dict(
        dict(
            type="normalmap",
            normalmap=texture(fields["normal"]),
            bsdf=dict(
                type="blendbsdf",
                weight=texture(fields["specular"]),
                a=dict(type="diffuse", reflectance=texture(fields["color"])),
                b=dict(
                    type="roughconductor",
                    distribution="ggx",
                    alpha=texture(fields["alpha"]),
                ),
            ),
        )
    )


def mesh_object(mi, p, f, uv, bsdf):
    props = mi.Properties()
    props["bsdf"] = bsdf
    mesh = mi.Mesh(
        "surface",
        len(p),
        len(f),
        props,
        has_vertex_normals=True,
        has_vertex_texcoords=True,
    )
    params = mi.traverse(mesh)
    params["faces"] = mi.UInt(np.ascontiguousarray(f.ravel(), dtype="uint32"))
    params["vertex_texcoords"] = mi.Float(np.ascontiguousarray(uv.ravel(), dtype="f"))
    params["vertex_positions"] = mi.Float(np.ascontiguousarray(p.ravel(), dtype="f"))
    params.update()
    return mesh


def uv_matrix(uv, height, width):
    """Sparse bilinear sampling, also used as an adjoint for displacement."""
    from scipy.sparse import csr_matrix

    if not np.isfinite(uv).all() or min(height, width) < 2:
        raise ValueError("invalid uv grid")
    a, b = (uv * [width, height] - 0.5).T
    x, y = np.floor(a).astype(int), np.floor(b).astype(int)
    i = np.arange(len(x))
    return sum(
        csr_matrix(
            (wx * wy, (i, Y.clip(0, height - 1) * width + X.clip(0, width - 1))),
            shape=(len(i), height * width),
        )
        for X, wx in [(x, 1 - a + x), (x + 1, a - x)]
        for Y, wy in [(y, 1 - b + y), (y + 1, b - y)]
    )


def path_fit(
    mi,
    scene,
    views,
    fields,
    axis,
    uv,
    *,
    iterations=10,
    spp=4,
    seed=83,
    depth=4,
    displacement_limit=0.0005,
    shape="head",
    lights=(),
    phases=None,
    target_mode="log_delta",
):
    """views are (sensor, desired log-radiance change, weight). axis is Nx3.
    With target_mode="linear", supply registered linear RGB radiance instead.
    Physical units of displacement match the input mesh. Uses primary and
    indirect visibility gradients through Mitsuba's projective integrator.
    Optional phases replace iterations with (steps, groups) pairs. Groups are
    geometry, material and light. Each phase retains the previous scene value
    but resets optimizer momentum; inactive parameters receive no updates.
    """
    import drjit as dr

    if target_mode not in ("log_delta", "linear"):
        raise ValueError("unknown target mode")
    if target_mode == "linear":
        for sensor, image, mask in views:
            w0, h0 = map(int, sensor.film().crop_size())
            if (
                image.shape != (h0, w0, 3)
                or mask.shape != (h0, w0)
                or image.min() < 0
                or not np.issubdtype(image.dtype, np.floating)
            ):
                raise ValueError(
                    "expected nonnegative float linear RGB and aligned mask"
                )

    if min(iterations, spp) < 1 or depth < 3 or not views or displacement_limit <= 0:
        raise ValueError("invalid sampling settings")
    integrator = mi.load_dict(
        dict(type="prb_projective", max_depth=depth, guiding="none")
    )
    params = mi.traverse(scene)
    names = {
        "color": "nested_bsdf.bsdf_0.reflectance.data",
        "alpha": "nested_bsdf.bsdf_1.alpha.data",
        "specular": "nested_bsdf.weight.data",
        "normal": "normalmap.data",
    }
    keys = {k: shape + ".bsdf." + v for k, v in names.items()}
    pos = shape + ".vertex_positions"
    p = np.array(params[pos]).reshape(-1, 3).copy()
    h, w = fields["color"].shape[:2]
    U = uv_matrix(uv, h, w)
    if axis.shape != p.shape or len(uv) != len(p):
        raise ValueError("incompatible positions")
    keys["height"] = pos
    ref = {k: np.array(v, dtype="f").copy() for k, v in fields.items()}
    ref["height"] = np.zeros((h, w, 1), "f")
    scales = dict(
        color=ref["color"] * 0.40,
        alpha=0.095,
        specular=0.023,
        normal=0.032,
        height=displacement_limit,
    )
    for i, key in enumerate(lights):
        name = f"light{i}"
        keys[name] = key
        ref[name] = np.array(params[key]).copy()
        scales[name] = ref[name] * 0.25
    groups = dict(
        geometry={"height"},
        material=set(names),
        light={k for k in keys if k.startswith("light")},
    )
    if phases is None:
        phases = [(iterations, tuple(groups))]
    schedule = []
    for count, active in phases:
        if (
            not isinstance(count, int)
            or count < 1
            or not active
            or not set(active) <= groups.keys()
        ):
            raise ValueError("invalid path fitting phase")
        mask = set().union(*(groups[k] for k in active))
        if not mask:
            raise ValueError("phase has no parameters")
        schedule.extend((step, mask) for step in range(1, count + 1))
    if not schedule:
        raise ValueError("empty schedule")
    params.keep(list(keys.values()))
    # Filter the gradient in atlas space and retain the original high frequencies.
    state = {k: np.zeros_like(v) for k, v in ref.items()}
    first = {k: v.copy() for k, v in state.items()}
    second = {k: v.copy() for k, v in state.items()}

    def apply():
        result = {k: v + state[k] * scales[k] for k, v in ref.items()}
        n = result["normal"] * 2 - 1
        result["normal"] = 0.5 + 0.5 * n / np.maximum(
            1e-6, np.linalg.norm(n, axis=2, keepdims=True)
        )
        result["points"] = p + axis * (U @ result["height"].ravel())[:, None]
        for k, key in keys.items():
            if k == "height":
                val = mi.Float(result["points"].astype("f").ravel())
            elif k.startswith("light"):
                val = mi.Color3f(*result[k].ravel().tolist())
            else:
                val = mi.TensorXf(result[k])
            dr.enable_grad(val)
            params[key] = val
        params.update()
        return result

    base = []
    for sensor, _, weight in views:
        y, x = np.nonzero(weight > 0)
        if not len(x):
            raise ValueError("empty sampling region")
        h0, w0 = weight.shape
        ix = np.linspace(0, len(x) - 1, min(256, len(x))).astype(int)
        ray, _ = sensor.sample_ray(
            0,
            0.5,
            mi.Point2f(mi.Float((x[ix] + 0.5) / w0), mi.Float((y[ix] + 0.5) / h0)),
            [0.5, 0.5],
        )
        if np.mean(np.array(scene.ray_test(ray))) < 0.5:
            raise ValueError("camera misses fitting region")
    for i, (sensor, delta, weight) in enumerate(views):
        if (
            not np.isfinite(delta).all()
            or not np.isfinite(weight).all()
            or weight.min() < 0
            or not weight.sum() > 0
        ):
            raise ValueError("invalid reference mask")
        if target_mode == "linear":
            base.append(mi.TensorXf(np.log(delta.astype("f") + 0.025)))
            continue
        img = mi.render(
            scene, integrator=integrator, sensor=sensor, seed=seed + i, spp=max(16, spp)
        )
        base.append(
            mi.TensorXf(
                np.log(np.maximum(np.array(img), 0) + 0.025) + delta.astype("f")
            )
        )
    history = []
    for it, (age, active) in enumerate(schedule):
        if age == 1:
            for k in state:
                first[k].fill(0)
                second[k].fill(0)
        apply()
        total = {k: np.zeros_like(v) for k, v in state.items()}
        losses = []
        for i, (sensor, _, weight) in enumerate(views):
            for key in keys.values():
                dr.clear_grad(params[key])
            img = mi.render(
                scene,
                params=params,
                integrator=integrator,
                sensor=sensor,
                spp=spp,
                seed=seed + 17 * (it + 1) + i,
            )
            diff = dr.log(dr.maximum(img, 0) + 0.025) - base[i]
            loss = (
                dr.sum(
                    dr.sqrt(diff * diff + 0.0064)
                    * mi.TensorXf((weight / weight.sum()).astype("f")[..., None])
                )
                / 3
            )
            dr.backward(loss)
            losses.append(float(loss.array[0]))
            for k, key in keys.items():
                if k not in active:
                    continue
                g = np.array(dr.grad(params[key]))
                if k == "height":
                    g = (U.T @ np.sum(g.reshape(-1, 3) * axis, axis=1)).reshape(h, w, 1)
                total[k] += g.reshape(ref[k].shape) * scales[k]
        report = {}
        for k, g in total.items():
            if k not in active:
                continue
            if not np.isfinite(g).all():
                raise ArithmeticError("nonfinite gradient " + k)
            report[k] = float(np.linalg.norm(g))
            if g.ndim == 3:
                g = gaussian_filter(g, (1.4 if k == "height" else 0.75,) * 2 + (0,))
            first[k] = 0.85 * first[k] + 0.15 * g
            second[k] = 0.98 * second[k] + 0.02 * g * g
            step = (
                first[k]
                / (1 - 0.85**age)
                / (np.sqrt(second[k] / (1 - 0.98**age)) + 1e-6)
            )
            if k.startswith("light"):
                step = np.full_like(step, step.mean())
            state[k] = np.clip(state[k] * 0.975 - 0.095 * step, -1, 1)
            if state[k].ndim == 3:
                state[k] = gaussian_filter(
                    state[k], (0.65 if k == "height" else 0.4,) * 2 + (0,)
                )
        history.append(losses)
        print("PRB", it, np.round(losses, 5), report, flush=True)
    return apply(), history
