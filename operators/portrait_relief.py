"""Object-space relief fields and root-attached tapered hair paths."""

import numpy as np


def groove(x, center, width, bank=0.3):
    u = (x - center) / width
    return np.exp(-u * u) - bank * np.exp(-(((np.abs(u) - 1.9) / 1.15) ** 2))


def add_strands(
    name, paths, radii, material, collection, surface=None, *, uv_map="FLAME"
):
    """Build Blender strands in local units, optionally on a portrait surface."""
    import bpy as b

    p = np.ascontiguousarray(paths, "f")
    r = np.ascontiguousarray(np.broadcast_to(radii, p.shape[:2]), "f")
    if (
        p.ndim != 3
        or p.shape[-1] != 3
        or p.shape[1] < 2
        or not np.isfinite(p).all()
        or not np.isfinite(r).all()
        or (r < 0).any()
    ):
        raise ValueError("Invalid strand")
    h = b.data.hair_curves.new(name)
    h.add_curves([p.shape[1]] * len(p))
    h.attributes["position"].data.foreach_set("vector", p.ravel())
    h.attributes.new("radius", "FLOAT", "POINT").data.foreach_set("value", r.ravel())
    ob = b.data.objects.new(name, h)
    collection.objects.link(ob)
    h.materials.append(material)
    if surface is not None:
        ob.parent = h.surface = surface
        h.surface_uv_map = uv_map
        # A later grooming pass may be replacing a packed portrait's hair.
        for group in surface.users_collection:
            if group.get("aw_portrait") and group != collection:
                group.objects.link(ob)
    ob["aw_part"] = "groom"
    return ob


def fibers(name, paths, radii, material):
    """Legacy millimetre input, using the same geometry as portrait strands."""
    import bpy

    return add_strands(
        name,
        np.asarray(paths, "f") * 0.001,
        np.asarray(radii, "f") * 0.001,
        material,
        bpy.context.scene.collection,
    )


def coverage_gaps(points, roots, radius):
    """Return uncovered scalp samples in object space, excluding any intentional part."""
    from mathutils.kdtree import KDTree

    if radius <= 0 or not len(roots):
        raise ValueError("Need root locations and positive search radius")
    tree = KDTree(len(roots))
    for i, p in enumerate(roots):
        tree.insert(p, i)
    tree.balance()
    return [
        (i, tree.find(p)[2]) for i, p in enumerate(points) if tree.find(p)[2] > radius
    ]


def guide_bundle(guide, offsets, *, samples=36):
    """Sample a bundle of offset Catmull-Rom guides with shared knot times.

    guide is (K,3), offsets is (N,K,3). End points interpolate exactly.
    Units and local frame are supplied by the caller.
    """
    base = np.asarray(guide, float)
    delta = np.asarray(offsets, float)
    if (
        base.ndim != 2
        or base.shape[1:] != (3,)
        or len(base) < 2
        or delta.ndim != 3
        or delta.shape[1:] != base.shape
        or not len(delta)
        or not isinstance(samples, int)
        or samples < 2
        or not np.isfinite(base).all()
        or not np.isfinite(delta).all()
    ):
        raise ValueError(
            "Expected finite Kx3 guides, NxKx3 offsets and at least two samples"
        )
    knots = base + delta
    tangent = np.gradient(knots, axis=1)
    u = np.linspace(0, len(base) - 1, samples)
    i = np.minimum(u.astype(int), len(base) - 2)
    t = (u - i)[None, :, None]
    return (
        knots[:, i] * ((1 + 2 * t) * (1 - t) ** 2)
        + knots[:, i + 1] * (t**2 * (3 - 2 * t))
        + tangent[:, i] * (t * (1 - t) ** 2)
        - tangent[:, i + 1] * (t**2 * (1 - t))
    )


def surface_fibers(roots, normals, flow, lengths, lift, *, samples=7, project=None):
    """Grow along the tangent plane with outward lift in radians.

    Optional project(points) returns nearest points and outward normals on
    the support surface in the same coordinate frame. Roots stay fixed.
    """
    p = np.asarray(roots, float)
    if p.ndim != 2 or p.shape[1] != 3 or not len(p) or samples < 2:
        raise ValueError("Expected Nx3 roots and at least two samples")

    def normalized(v):
        v = np.broadcast_to(np.asarray(v, float), p.shape)
        size = np.linalg.norm(v, axis=1, keepdims=True)
        if np.any(size < 1e-10) or not np.isfinite(size).all():
            raise ValueError("Undefined fiber frame")
        return v / size

    n = normalized(normals)
    d = normalized(flow)
    tangent = normalized(d - (d * n).sum(1, keepdims=True) * n)
    length = np.broadcast_to(lengths, (len(p),))[:, None, None]
    angle = np.broadcast_to(lift, (len(p),))[:, None, None]
    if np.any(length <= 0) or np.any(abs(angle) > np.pi / 2):
        raise ValueError("Invalid length or lift")
    t = np.linspace(0, 1, samples)[None, :, None]
    result = p[:, None] + length * t * (
        np.cos(angle) * tangent[:, None]
        + np.sin(angle) * (1.45 - 0.45 * t) * n[:, None]
    )
    if project is not None:
        for i in range(1, samples):
            q = result[:, i]
            near, outward = project(q.copy())
            axis = normalized(outward)
            depth = ((q - near) * axis).sum(1, keepdims=True)
            q += axis * np.maximum(
                0, 0.15 * length[:, 0] * t[:, i] * np.sin(angle[:, 0]) - depth
            )
    if not np.isfinite(result).all():
        raise ValueError("Non-finite strand")
    return result


def meridian_sheet(profiles, abscissa, stations, lift):
    """Interpolate sampled surface profiles and offset along their normals.

    Profiles have shape (sections, stations, 6), xyz then outward normal.
    abscissa selects a fractional section per fiber, stations and lift are
    broadcast to (fibers, samples). Both indices use zero-based knot units.
    """
    p = np.asarray(profiles, float)
    x = np.asarray(abscissa, float)
    if p.ndim != 3 or p.shape[-1] != 6 or min(p.shape[:2]) < 2 or x.ndim != 1:
        raise ValueError("Invalid profiles")
    x, y, h = np.broadcast_arrays(x[:, None], stations, lift)
    if (
        y.ndim != 2
        or not np.isfinite(x + y + h).all()
        or np.any((x < 0) | (x > len(p) - 1) | (y < 0) | (y > p.shape[1] - 1))
    ):
        raise ValueError("Outside sampled profile")
    i = np.minimum(x.astype(int), len(p) - 2)
    j = np.minimum(y.astype(int), p.shape[1] - 2)
    u, v = (x - i)[..., None], (y - j)[..., None]
    q = (1 - u) * ((1 - v) * p[i, j] + v * p[i, j + 1]) + u * (
        (1 - v) * p[i + 1, j] + v * p[i + 1, j + 1]
    )
    n = q[..., 3:]
    length = np.linalg.norm(n, axis=-1, keepdims=True)
    if not np.isfinite(q).all() or np.any(length < 1e-9):
        raise ValueError("Invalid surface frame")
    return q[..., :3] + h[..., None] * n / length


def surface_flow(roots, field, project, length, *, steps=24):
    """Trace a tangent field with midpoint reprojection. Return points and normals.

    project(points) returns corresponding surface positions and normals.
    field(points, progress) returns world-space vectors, before tangent projection.
    """
    p = np.asarray(roots, float)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or not len(p)
        or not isinstance(steps, int)
        or steps < 1
    ):
        raise ValueError("Expected Nx3 roots and positive step count")
    ds = np.broadcast_to(np.asarray(length, float), (len(p),))[:, None] / steps
    if not np.isfinite(ds).all() or np.any(ds <= 0):
        raise ValueError("Expected positive finite lengths")

    def unit(v):
        n = np.linalg.norm(v, axis=1, keepdims=True)
        if not np.isfinite(n).all() or np.any(n < 1e-10):
            raise ValueError("Degenerate tangent or normal")
        return v / n

    def sample(q):
        x, n = project(q)
        x = np.asarray(x, float)
        if x.shape != p.shape or not np.isfinite(x).all():
            raise ValueError("Invalid projection")
        return x, unit(np.broadcast_to(n, p.shape))

    def direction(x, n, t):
        v = np.broadcast_to(field(x, t), p.shape)
        return unit(v - n * (v * n).sum(1, keepdims=True))

    x, n = sample(p)
    points = [x]
    normals = [n]
    for i in range(steps):
        m, k = sample(x + 0.5 * ds * direction(x, n, i / steps))
        x, n = sample(x + ds * direction(m, k, (i + 0.5) / steps))
        points.append(x)
        normals.append(n)
    return np.stack(points, 1), np.stack(normals, 1)


def attach_roots(paths, project, *, fraction=0.18, inset=0.0):
    """Snap branched roots to the support, smoothly exhausting correction by fraction."""
    p = np.asarray(paths, float)
    if p.ndim != 3 or p.shape[2] != 3 or p.shape[1] < 2 or not 0 < fraction <= 1:
        raise ValueError("Expected NxKx3 paths and positive blend fraction up to one")
    x, n = project(p[:, 0].copy())
    n = np.broadcast_to(n, p[:, 0].shape)
    size = np.linalg.norm(n, axis=1, keepdims=True)
    if np.any(size < 1e-10):
        raise ValueError("Invalid surface normal")
    delta = x - inset * n / size - p[:, 0]
    t = np.minimum(1, np.linspace(0, 1, p.shape[1]) / fraction)
    result = p + delta[:, None] * ((1 - t) ** 2 * (1 + 2 * t))[None, :, None]
    if not np.isfinite(result).all():
        raise ValueError("Invalid projected paths")
    return result


def drape(paths, release, length, gravity, *, steps=24, falloff=30.0):
    """Continue each sampled guide from its own release index in caller units.

    Blend incoming tangent toward gravity over arc length, with no step at
    the junction. Returned tails include their initial attachment point.
    """
    p = np.asarray(paths, float)
    i = np.broadcast_to(release, (len(p),))
    if (
        p.ndim != 3
        or p.shape[-1] != 3
        or not np.issubdtype(i.dtype, np.integer)
        or np.any((i < 1) | (i >= p.shape[1]))
        or steps < 1
        or falloff <= 0
    ):
        raise ValueError("Invalid path release")
    rows = np.arange(len(p))
    start = p[rows, i]

    def normalize(v):
        n = np.linalg.norm(v, axis=-1, keepdims=True)
        if np.any(n < 1e-9):
            raise ValueError("Degenerate direction")
        return v / n

    incoming = normalize(start - p[rows, i - 1])
    down = normalize(np.broadcast_to(np.asarray(gravity, float), start.shape))
    ds = np.broadcast_to(np.asarray(length, float), (len(p),))[:, None, None] / steps
    u = np.exp(-np.arange(steps)[None, :, None] * ds / falloff)
    delta = normalize(u * incoming[:, None] + (1 - u) * down[:, None]) * ds
    result = np.concatenate([start[:, None], start[:, None] + delta.cumsum(1)], axis=1)
    if np.any(ds <= 0) or not np.isfinite(result).all():
        raise ValueError("Invalid length or path")
    return result


def comb_rails(rails, positions, lifts, *, samples=36):
    """Interpolate matched root-to-tip 3D guides, offset along sheet normals.
    Positions are normalized across the guide set. Guide order controls lift sign.
    Returns sampled fibers and the smooth reference surface for attachment.
    """
    rails=np.asarray(rails,float)
    t=np.asarray(positions,float)
    if rails.ndim!=3 or rails.shape[-1]!=3 or min(rails.shape[:2])<2 or t.ndim!=1 or not len(t) or not np.isfinite(t).all() or np.any((t<0)|(t>1)):
        raise ValueError("Expected corresponding 3D rails and normalized positions")
    along=guide_bundle(rails[0],rails-rails[0],samples=samples)
    across=along.transpose(1,0,2)
    width=max(48,8*len(rails))
    surface=guide_bundle(across[0],across-across[0],samples=width).transpose(1,0,2)
    n=np.cross(*np.gradient(surface,axis=(0,1)))
    lengths=np.linalg.norm(n,axis=-1,keepdims=True)
    if (lengths<1e-12).any():
        raise ValueError("Degenerate guide frame; separate coincident knots")
    frames=np.concatenate((surface,n/lengths),axis=-1)
    return meridian_sheet(frames,t*(width-1),np.arange(samples)[None,:],lifts),surface
