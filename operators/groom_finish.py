"""Non-destructive density grading and peripheral fibers on native Curves."""
import numpy as np
from operators.portrait_relief import add_strands, guide_bundle


def read_uniform(obj):
    h=obj.data
    n=len(h.curves)
    if n == 0 or len(h.points) % n:
        raise ValueError("Require uniform nonempty strands")
    offsets=np.empty(n+1,'i')
    h.curve_offset_data.foreach_get('value',offsets)
    if np.ptp(np.diff(offsets)):
        raise ValueError("Variable length curves")
    p=np.empty((len(h.points),3),'f')
    r=np.empty(len(h.points),'f')
    h.attributes['position'].data.foreach_get('vector',p.ravel())
    h.attributes['radius'].data.foreach_get('value',r)
    return p.reshape(n,-1,3),r.reshape(n,-1)


def thin(obj,keep,scale,seed=1):
    """Grade density in place while preserving each surviving follicle."""
    p,r=read_uniform(obj)
    rng=np.random.default_rng(seed)
    visible=rng.random(len(r))<np.clip(keep(p[:,0]),0,1)
    r*=visible[:,None]*np.clip(scale(p[:,0]),.0,2.)[:,None]
    obj.data.attributes['radius'].data.foreach_set('value',r.ravel())
    obj.data.update_tag()


def wisps(obj,center,collection,count=1500,seed=18):
    """Grow short broken filaments along the outer radial envelope.
    Preserve the source rest roots and stop above hanging contact zones.
    """
    p,r=read_uniform(obj)
    rng=np.random.default_rng(seed)
    ii=rng.choice(len(p),size=count,replace=False)
    t=np.linspace(0,1,p.shape[1])[None,:]
    u=t*rng.uniform(.23,.63,(count,1))*(p.shape[1]-1)
    i=u.astype(int)
    base=p[ii[:,None],i]*(1-u+i)[...,None]+p[ii[:,None],i+1]*(u-i)[...,None]
    n=base-center
    n/=np.maximum(1e-7,np.linalg.norm(n,axis=-1,keepdims=True))
    curl=np.cross(n,np.gradient(base,axis=1))
    curl/=np.maximum(1e-7,np.linalg.norm(curl,axis=-1,keepdims=True))
    bulge=np.sin(t*2.76)*rng.gamma(2,.021,(count,1))
    drift=t*np.sin(t*rng.uniform(5,12,(count,1)))*rng.normal(0,.033,(count,1))
    q=base+n*bulge[...,None]+curl*drift[...,None]
    return add_strands('Peripheral hairs',q,r[ii]*.76,obj.data.materials[0],collection)


def _card_rows(points, quads):
    """Trace opposite quad edges from open boundaries, retaining both rails.

    Prefer the longer family of strips on a shared sheet. Split a sheet
    draped over the crown where its two hanging tails meet.
    """
    edges = {}
    for face, quad in enumerate(quads):
        for j in range(4):
            edge = tuple(sorted((quad[j], quad[(j + 1) % 4])))
            edges.setdefault(edge, []).append((face, j))
    if any(len(pair) > 2 for pair in edges.values()):
        raise ValueError("Card edges must be manifold")
    visited, runs = set(), []
    for edge, pair in sorted(edges.items()):
        if len(pair) != 1 or edge in visited:
            continue
        rows, faces = [edge], []
        while edge not in visited:
            visited.add(edge)
            face, j = pair[0]
            faces.append(face)
            quad = quads[face]
            ends = (quad[(j - 1) % 4], quad[(j + 2) % 4])
            rows.append(ends if quad[j] == rows[-1][0] else ends[::-1])
            edge = tuple(sorted(ends))
            pair = [side for side in edges[edge] if side[0] != face]
            if not pair:
                visited.add(edge)
                break
        rows = np.asarray(rows)
        center = points[rows].mean(axis=1)
        length = np.linalg.norm(np.diff(center, axis=0), axis=1).sum()
        if length > 1e-8:
            runs.append((length, faces, rows, center))
    assigned = set()
    for _, faces, rows, center in sorted(runs, key=lambda r: -r[0]):
        # A change in grid direction at the part can use the same faces
        # twice. Keep the remaining contiguous sections of the shorter run.
        if assigned.issuperset(faces):
            continue
        free = np.array([i not in assigned for i in faces])
        cuts = np.flatnonzero(np.diff(np.r_[False, free, False]))
        assigned.update(faces)
        for begin, end in cuts.reshape(-1, 2):
            strip = rows[begin : end + 1]
            line = center[begin : end + 1]
            length = np.linalg.norm(np.diff(line, axis=0), axis=1).sum()
            if length <= 1e-8:
                continue
            z = line[:, 2]
            apex = z.argmax()
            if z[apex] - max(z[0], z[-1]) > 0.12 * length:
                yield strip[apex::-1]
                yield strip[apex:]
            else:
                yield strip if z[0] >= z[-1] else strip[::-1]


def _card_paths(points, normals, quads, count, seed):
    """Sample the card width, coherent waves and tip breaks in local metres."""
    rails = list(_card_rows(points, quads))
    widths = np.array(
        [
            np.mean(np.linalg.norm(points[q[:, 1]] - points[q[:, 0]], axis=1))
            for q in rails
        ]
    )
    if not widths.sum() > 0:
        raise ValueError("No open hair strips with nonzero width and length")
    rng = np.random.default_rng(seed)
    allocation = rng.multinomial(count, widths / widths.sum())
    samples = 64
    paths = np.empty((count, samples, 3), "f")
    offset = 0
    for q, width, n in zip(rails, widths, allocation):
        if not n:
            continue
        center = points[q].mean(axis=1)
        u = np.linspace(0.0, 1.0, len(q))[None, :, None]
        across = points[q[:, 1]] - points[q[:, 0]]
        # Stratification covers the sheet without setting roots beyond its edge.
        fraction = ((np.arange(n) + rng.random(n)) / n)[:, None, None]
        normal = normals[q[:, 0]] + fraction * (normals[q[:, 1]] - normals[q[:, 0]])
        normal /= np.maximum(1e-8, np.linalg.norm(normal, axis=2, keepdims=True))
        phase = rng.uniform(0, 2 * np.pi, (n, 1, 1))
        wave = np.sin(phase + u * rng.uniform(7.0, 18.0, (n, 1, 1)))
        spread = rng.uniform(0.25, 1.0, (n, 1, 1))
        spread[rng.random(n) < 0.04] *= 3.5
        growth = (1 - np.exp(-u * 16.0)) * spread
        delta = (fraction - 0.5 + growth * wave * 0.065) * across
        lift = min(width * 0.27, 0.0021) * growth * (0.82 + 0.25 * wave)
        delta += lift * normal
        # Uneven sampling around a shoulder must not leave long straight
        # segments. Resample on common arc stations before trimming the tips.
        fine = max(2 * samples, 4 * len(q))
        bundle = guide_bundle(center, delta, samples=fine)
        mid = bundle.mean(axis=0)
        arc = np.r_[0.0, np.linalg.norm(np.diff(mid, axis=0), axis=1).cumsum()]
        stations = rng.uniform(0.88, 1.0, (n, 1)) * np.linspace(0.0, arc[-1], samples)
        index = np.interp(stations, arc, np.arange(fine))
        index[:, 0] = 0.0
        k = np.minimum(index.astype(int), fine - 2)
        row = np.arange(n)[:, None]
        paths[offset : offset + n] = bundle[row, k] + (index - k)[..., None] * (
            bundle[row, k + 1] - bundle[row, k]
        )
        offset += n
    radius = rng.uniform(0.000037, 0.000068, (count, 1))
    taper = 1 - 0.89 * np.linspace(0, 1, samples) ** 2.6
    return paths, radius * taper


def card_fibres(obj, collection, *, count=16000, seed=11, material=None):
    """Trace long, open quad hair sheets at the current frame into Cycles hair.

    Use metre-scale cards, local +Z up and outward normals. The new object
    inherits rigid transforms and the source pass index. Supply a Blender
    material to override the default chestnut hair shader. Regenerate after
    deformations or pose changes.
    Keep the original cards as the lining. This is a surface finish, with no
    scalp projection or collision solve.
    """
    import bpy
    from .portrait_run.curves import shader

    if obj.type != "MESH" or not isinstance(count, int) or count < 1:
        raise ValueError("Expected hair card mesh and positive integer count")
    bpy.context.view_layer.update()
    mesh = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    if not mesh.polygons or any(len(face.vertices) != 4 for face in mesh.polygons):
        raise ValueError("Expected nonempty quad hair cards")
    points = np.asarray([v.co[:] for v in mesh.vertices])
    normals = np.asarray([v.normal[:] for v in mesh.vertices])
    quads = np.asarray([f.vertices[:] for f in mesh.polygons])
    paths, radii = _card_paths(points, normals, quads, count, seed)
    if material is None:
        material = shader(
            "Chestnut fibres",
            0.81,
            0.36,
            0.25,
            radial=0.41,
            random_color=0.14,
            random_roughness=0.17,
        )
        material.diffuse_color = (0.036, 0.014, 0.009, 1.0)
    result = add_strands(obj.name + " | Fibres", paths, radii, material, collection)
    result.parent = obj
    result.pass_index = obj.pass_index
    return result
