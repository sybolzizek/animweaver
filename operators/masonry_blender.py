"""Re-seat measured wall, arcade and deck assemblies in linked Blender shots.

World Z up, wall faces -Y, arcade faces -X. Inputs are surveyed, evaluated
objects, grouped by role. The source geometry remains available in the prior file.
"""

from dataclasses import dataclass
from math import pi
import bpy
import bmesh
import numpy as np
from mathutils import Matrix, Vector

from . import masonry_layout as layout, relief_blender as rb
from .asset_structure import solid, turn
from .freeform import loft


def extent(o):
    p = np.array([o.matrix_world @ Vector(x) for x in o.bound_box], float)
    return np.array([p.min(0), p.max(0)])


def centre(o):
    return extent(o).mean(0)


def group(name, scenes):
    c = bpy.data.collections.new(name)
    for s in scenes:
        s.collection.children.link(c)
    return c


def adopt(o, col):
    for c in list(o.users_collection):
        c.objects.unlink(o)
    col.objects.link(o)
    return o


def instance(o, col, name, at, scale=(1, 1, 1)):
    clone = o.copy()
    clone.name = name
    col.objects.link(clone)
    clone.hide_render = clone.hide_viewport = False
    transform = o.matrix_world @ Matrix.Diagonal((*scale, 1.0))
    transform.translation += Vector(at) - transform @ Vector(
        np.mean(o.bound_box, axis=0)
    )
    clone.matrix_world = transform
    return clone


def block(col, name, mat, lo, hi, bevel=0.006):
    lo, hi = np.array(lo), np.array(hi)
    if np.min(hi - lo) <= 0:
        raise ValueError(f"{name} has no volume")
    x, y, z = (hi - lo) / 2
    p, f = loft(
        [[(a, b, k) for a, b in [(-x, -y), (x, -y), (x, y), (-x, y)]] for k in (-z, z)],
        cap=True,
    )
    o = adopt(
        solid(name, p.tolist(), f, mat, radius=min(bevel, 0.32 * min(hi - lo))), col
    )
    o.location = (lo + hi) / 2
    return o


def retire(o):
    o.hide_render = o.hide_viewport = True


def trim_deck(o, limits):
    """Clip a linked relief or rain film in world space, preserving loops and UVs."""
    a, b = extent(o)
    if any(a[k] >= hi - 1e-5 or b[k] <= lo + 1e-5 for k, (lo, hi) in enumerate(limits)):
        retire(o)
        return
    inv = o.matrix_world.inverted()
    bm = None
    for k, (lo, hi) in enumerate(limits):
        for sign, bound in ((-1, lo), (1, hi)):
            if (b[k] - bound if sign > 0 else bound - a[k]) <= 1e-5:
                continue
            axis = Vector((0.0, 0.0, 0.0))
            axis[k] = 1
            if bm is None:
                o.data = o.data.copy()
                bm = bmesh.new()
                bm.from_mesh(o.data)
            normal = (o.matrix_world.to_3x3().transposed() @ (axis * sign)).normalized()
            bmesh.ops.bisect_plane(
                bm,
                geom=list(bm.verts) + list(bm.edges) + list(bm.faces),
                plane_co=inv @ (axis * bound),
                plane_no=normal,
                dist=1e-6,
                clear_outer=True,
            )
    if bm is not None:
        bm.to_mesh(o.data)
        bm.free()
        o.data.update()


def backing_strip(col, mesh, low, high, front, *, flip=False):
    """Crop the flat stone margins of a measured relief. Retain displacement and real UVs."""
    # low and high are points in the wall plane (x,z), front is a Y coordinate.
    a, b = np.array(low), np.array(high)
    me = mesh.copy()
    me.name = "Dressed return"
    # Both margins have the same nominal width. Never include the central carving.
    xyz = np.empty(len(me.vertices) * 3, "f")
    me.vertices.foreach_get("co", xyz)
    xyz = xyz.reshape(-1, 3)
    u, v = xyz.min(0), xyz.max(0)
    left, r = u[0] + 0.012 * (v[0] - u[0]), u[0] + 0.228 * (v[0] - u[0])
    if flip:
        left, r = -r, -left
    bm = bmesh.new()
    bm.from_mesh(me)
    # Source panels can include a fan on the back. Only preserve the observed side.
    bmesh.ops.delete(bm, geom=[x for x in bm.verts if x.co.z < 0.0], context="VERTS")
    for edge, direction in [(left, -1), (r, 1)]:
        bmesh.ops.bisect_plane(
            bm,
            geom=list(bm.verts) + list(bm.edges) + list(bm.faces),
            plane_co=(edge, 0, 0),
            plane_no=(direction, 0, 0),
            dist=1e-6,
            clear_outer=True,
        )
    # Turn the two fresh cuts into the bedding plane. Without a return,
    # oblique rays see through the topography at the end of each strip.
    seams = [
        e
        for e in bm.edges
        if e.is_boundary
        and any(all(abs(v.co.x - x) < 1e-5 for v in e.verts) for x in (left, r))
    ]
    new = bmesh.ops.extrude_edge_only(bm, edges=seams)
    for vertex in new["geom"]:
        if isinstance(vertex, bmesh.types.BMVert):
            vertex.co.z = 0.0
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    me.update()
    if not me.polygons:
        raise ValueError("empty stone margin")
    sx, sz = (b - a) / (r - left, v[1] - u[1])
    x, z = (a + b) / 2
    return rb.place(
        col,
        me,
        (x - (r + left) * 0.5 * sx, front, z - (v[1] + u[1]) * 0.5 * sz),
        (0, -1, 0),
        (0, 0, 1),
        (sx, sz, 1),
        name="Carved return",
    )


@dataclass(frozen=True)
class Run:
    x: float
    y: float
    left: float
    right: float
    end: float
    spring: float
    seat: float
    foot: float
    depth: float
    bays: list
    crown: float

    @property
    def stations(self):
        return [self.bays[0].start] + [p.end for p in self.bays]

    @property
    def front(self):
        return self.stations[0] - self.seat / 2


def measure(roles):
    sills = roles["sill"]
    x = float(np.median([centre(o)[0] for o in sills]))
    y = float(np.median([o.matrix_world.translation.y for o in roles["wall"]]))
    width = float(np.ptp(extent(roles["elevation"][0])[:, 0]))
    depth = float(np.ptp(extent(roles["arch"][0])[:, 0]))
    spring = min(extent(o)[0, 2] for o in roles["arch"])
    repeat = np.ptp(extent(roles["panel"][0])[:, 1])
    seat, foot = width * 1.16, width * 1.08
    bays = layout.spans(
        [extent(o)[:, 1] for o in sills],
        y,
        seat=seat,
        ring=width * 0.44,
        plinth=foot,
        repeat=repeat,
        edge=width * 0.052,
    )
    rear = max(extent(o)[1, 1] for o in roles["back"])
    left = min(extent(o)[0, 0] for o in roles["wall"])
    crown = spring + max(b.radius + b.ring for b in bays) + width * 0.24
    return Run(x, y, left, x + seat / 2, rear, spring, seat, foot, depth, bays, crown)


def masonry(cols, R, data, roles, stone, report):
    walls, piers, arches, bars, deck = cols
    X, Y, W, Z, T = R.x, R.y, R.seat, R.spring, R.crown
    floor = min(extent(o)[0, 2] for o in roles["floor"])
    # Keep complete tracery panels only. Build a continuous wall past the corner pier.
    retained = []
    for o in roles["wall"]:
        a, b = extent(o)
        if a[2] < 0.001 and b[0] <= X - W / 2:
            retained.append(o)
        else:
            retire(o)
    end = max(extent(o)[1, 0] for o in retained)
    z = max(extent(o)[1, 2] for o in retained)
    panel = retained[0]
    relief = float(panel.data["relief"])
    grain = relief * 0.49
    front = Y - grain
    if not R.stations[-1] <= front < R.stations[-1] + W / 2:
        raise ValueError("wall finish misses the stop or intrudes into the opening")
    # Bridge the old air gap behind the closed relief; return to a solid corner at the spring.
    block(
        walls,
        "Bonded wall",
        stone[0],
        (R.left, Y - 0.01, floor),
        (R.right, R.end, T),
        0.002,
    )
    block(
        walls,
        "Recess bed",
        stone[0],
        (end, front + 0.023, floor),
        (R.right, Y, z),
        0.002,
    )
    length = X - end
    n = max(1, round(length / (0.216 * np.ptp(extent(panel)[:, 0]))))
    edges = np.linspace(end, X, n + 1)
    for i, (left, r) in enumerate(zip(edges, edges[1:])):
        retained.append(
            backing_strip(walls, panel.data, (left, 0), (r, z), Y, flip=bool(i % 2))
        )
    # A plain upper wall in staggered bond, not a second row of cropped window relief.
    block(
        walls,
        "Lime joints",
        stone[0],
        (R.left, front + 0.019, z),
        (R.right, Y, T),
        0.002,
    )
    for i, (left, r, u, v) in enumerate(
        layout.courses(R.left, R.right, z, T, pitch=W * 0.79, rise=W * 0.32)
    ):
        block(
            walls,
            "Ashlar",
            stone[i % len(stone)],
            (left + 0.002, front + (i % 5) * 0.001, u + 0.002),
            (r - 0.002, Y - 0.008, v - 0.002),
            0.004,
        )
    block(
        walls,
        "String course",
        stone[1],
        (R.left, front - grain * 0.52, z - 0.007),
        (X, Y, z + 0.051),
        0.007,
    )
    # Continuous coping on both walls with a butt joint at the corner.
    block(
        walls,
        "Coping return",
        stone[2],
        (R.left, front - grain, T),
        (R.right, R.end + 0.046, T + 0.103),
        0.013,
    )
    block(
        walls,
        "Coping run",
        stone[2],
        (X - R.depth * 0.61, R.front, T),
        (X + R.depth * 0.61, front - grain, T + 0.103),
        0.013,
    )
    block(
        arches,
        "Quoin",
        stone[1],
        (X - R.depth * 0.45, R.stations[-1], Z),
        (X + R.depth * 0.45, front + 0.028, T),
    )
    block(
        arches,
        "Stop",
        stone[1],
        (X - R.depth * 0.45, R.front, Z),
        (X + R.depth * 0.45, R.stations[0], T),
    )
    mesh = rb.triangles(
        "Clustered shaft",
        data["p"],
        data["f"],
        data["uv"],
        roles["elevation"][0].active_material,
    )
    env = data["envelope"]
    base = W * 0.081
    cap = W * 0.146
    height = Z - base - cap
    scale = height / env[-1, 0]

    def reach(level):
        return float(np.interp((level - base) / scale, env[:, 0], env[:, 1]))

    supports = []
    for y in R.stations:

        def pad(name, size, bot, top, mat):
            return block(
                piers,
                name,
                mat,
                (X - size / 2, y - size / 2, bot),
                (X + size / 2, y + size / 2, top),
                0.008,
            )

        pad("Footing", R.foot, floor, base, stone[1])
        supports.append(rb.place(piers, mesh, (X, y, base), scale=(1, 1, scale)))
        pad("Necking", W * 0.884, Z - cap, Z - cap * 0.73, stone[0])
        pad("Ovolo", W * 0.944, Z - cap * 0.73, Z - cap * 0.4, stone[2])
        supports.append(pad("Abacus", W, Z - cap * 0.4, Z, stone[1]))
    report["shaft_count"] = len(R.stations)
    report["bearing"] = []
    iron = roles["rail"][0].active_material
    panel, stile, tip, sill = [roles[k][0] for k in ("panel", "stile", "tip", "sill")]
    width = np.ptp(extent(panel)[:, 1])
    sz = extent(sill)[:, 2]
    levels = sorted({round(centre(o)[2], 5) for o in roles["rail"]})
    if len(levels) != 2:
        raise ValueError("expected two iron rail levels")
    gap = min(levels) - sz[1]
    for span in R.bays:
        for e, y in zip(span.seat_edges, (span.start, span.end)):
            coverage = layout.bearing_fraction(e, (y - W / 2, y + W / 2))
            if coverage < 0.9999:
                raise ValueError("unsupported impost")
            report["bearing"].append(coverage)
        # Solid stone above the arch extrados. Match its chord divisions to each wedge.
        n = max(7, round(pi * (span.radius + span.ring * 0.5) / (0.31 * W)) | 1)
        outline = layout.spandrel(span, T - Z, subdivisions=n * 6)
        p, f = loft(
            [
                np.c_[np.full(len(outline), a), outline]
                for a in (-R.depth * 0.45, R.depth * 0.45)
            ],
            cap=True,
        )
        o = adopt(solid("Spandrel", p.tolist(), f, stone[1]), arches)
        o.location = X, span.axis, Z
        section = layout.reveal(span, depth=R.depth, lip=W * 0.053)
        for i in range(n):
            key = i == n // 2
            profile = section.copy()
            if key:
                profile[:, 1] *= 1.074
            o = adopt(
                turn(
                    "Key" if key else "Arch stone",
                    profile,
                    stone[(i + i // 3) % len(stone)],
                    start=i * pi / n,
                    span=pi / n,
                    segments=6,
                    radius=0.0045,
                ),
                arches,
            )
            o.matrix_world = Matrix(
                ((0, 0, 1, X), (1, 0, 0, span.axis), (0, 1, 0, Z), (0, 0, 0, 1))
            )
        # The sill butts into the bases. Rail ends continue into shallow sockets on the shafts.
        left, r = span.clear
        half = np.ptp(extent(sill)[:, 0]) / 2
        block(
            bars, "Curb", stone[1], (X - half, left, floor), (X + half, r, sz[1]), 0.011
        )
        for u in levels:
            inset = reach(u) - 0.008
            block(
                bars,
                "Tie iron",
                iron,
                (X - 0.0375, span.start + inset, u - 0.0185),
                (X + 0.0375, span.end - inset, u + 0.0185),
            )
        for a, b in zip(span.grid, span.grid[1:]):
            instance(
                panel,
                bars,
                "Lattice",
                (X, (a + b) / 2, centre(panel)[2]),
                ((b - a) / width, 1, 1),
            )
        for y in span.grid:
            instance(stile, bars, "Baluster", (X, y, centre(stile)[2]))
            instance(tip, bars, "Finial", (X, y, centre(tip)[2]))
            block(
                bars,
                "Shoe",
                iron,
                (X - gap * 0.74, y - gap * 0.74, sz[1] - 0.004),
                (X + gap * 0.74, y + gap * 0.74, sz[1] + gap * 0.51),
                0.004,
            )
        report.setdefault("openings", []).append(
            dict(
                centres=[span.start, span.end],
                clear=span.clear,
                repeats=span.panels,
                panel_width=(r - left) / span.panels,
            )
        )
    # Trim the paving and rain surface before the drop. Continue one mirrored course
    # from the last full row to the outer edge of the terminal bearing.
    bounds = [(R.left, R.right), (R.front, R.end)]
    tiles = list(roles["floor"])
    edge = min(extent(o)[0, 1] for o in tiles)
    if R.front < edge:
        for tile in roles["floor"]:
            if abs(extent(tile)[0, 1] - edge) < 0.001:
                dupe = tile.copy()
                deck.objects.link(dupe)
                mirror = Matrix.Diagonal((1.0, -1.0, 1.0, 1.0))
                mirror.translation.y = 2 * edge
                dupe.matrix_world = mirror @ tile.matrix_world
                tiles.append(dupe)
    bpy.context.view_layer.update()
    for tile in tiles:
        trim_deck(tile, bounds)
    for o in roles["film"]:
        a, b = extent(o)
        if R.front < a[1]:
            # Extend the film footprint, leaving world-mapped ripple frequency intact.
            ratio = (b[1] - R.front) / (b[1] - a[1])
            transform = Matrix.Diagonal((1.0, ratio, 1.0, 1.0))
            transform.translation.y = b[1] * (1 - ratio)
            o.matrix_world = transform @ o.matrix_world
        trim_deck(o, bounds)
    block(
        deck,
        "Terrace bed",
        stone[1],
        (R.left, R.front, floor - R.depth * 0.5),
        (R.right, R.end, floor + 0.0001),
        0.004,
    )
    for k in (
        "sill",
        "rail",
        "arch",
        "elevation",
        "pier",
        "back",
        "panel",
        "stile",
        "tip",
        "replaced",
    ):
        for o in roles[k]:
            retire(o)
    bpy.context.view_layer.update()
    return retained, supports


def first_hit(objects, origin, direction):
    """Nearest physical mount surface along a ray; ignore foliage, light and invisible proxies."""
    origin = Vector(origin)
    direction = Vector(direction).normalized()
    best = None
    for ob in objects:
        if ob.type != "MESH" or ob.hide_render:
            continue
        inv = ob.matrix_world.inverted()
        ok, p, _, _ = ob.ray_cast(inv @ origin, inv.to_3x3() @ direction)
        if ok:
            dist = (ob.matrix_world @ p - origin).dot(direction)
            if dist >= 0 and (best is None or dist < best[0]):
                best = (dist, ob.name)
    return best


def seat_runners(leaves, stems, surfaces, *, clearance):
    """Keep each leaf spray and its centreline together. Anchor the root on the solid."""
    lines = stems.data.splines
    if len(leaves) != len(lines) or any(q.type != "POLY" for q in lines):
        raise ValueError("need a corresponding polyline per spray")
    world, local = stems.matrix_world, stems.matrix_world.inverted()
    observed = []
    for ob, line in zip(leaves, lines, strict=True):
        points = line.points
        tip = world @ points[1].co.xyz
        n = world @ points[0].co.xyz - tip
        n.normalize()
        # The inherited lead segment identifies the supporting wall or pier.
        hit = first_hit(surfaces, tip, n)
        if hit is None:
            # Off a pier edge: find the closest physical return, not a virtual plane.
            hits = []
            for obj in surfaces:
                inv = obj.matrix_world.inverted()
                valid, p, _, _ = obj.closest_point_on_mesh(inv @ tip)
                if valid:
                    v = obj.matrix_world @ p - tip
                    hits.append((v.length, obj.name, v.normalized()))
            if hits:
                length, name, n = min(hits, key=lambda item: item[0])
                hit = length, name
        if hit is None:
            raise ValueError("no support for " + ob.name)
        dist, name = hit
        offset = n * (dist - clearance)
        ob.matrix_world = Matrix.Translation(offset) @ ob.matrix_world
        for p in list(points)[1:]:
            p.co = (local @ (world @ p.co.xyz + offset)).to_4d()
        points[0].co = (local @ (tip + n * (dist + 0.003))).to_4d()
        observed.append(dict(object=ob.name, support=name, travel=round(dist, 4)))
    return observed


def fittings(col, R, roles, walls, supports, report):
    """Rebind measured spout, hanger and lights to their respective wall and post."""
    iron = roles["rail"][0].active_material
    pipe = roles["pipe"][0]
    bench = roles["bench"][0]
    lead = pipe.active_material
    # Move the complete bracket assembly outside the bench and its seat overhang.
    lo, hi = extent(pipe)
    diameter = hi[0] - lo[0]
    lip = extent(bench)[0, 0]
    delta = Vector((lip - 1.9 * diameter - centre(pipe)[0], 0, 0))
    for o in [pipe, *roles["clamps"]]:
        o.matrix_world = Matrix.Translation(delta) @ o.matrix_world
    pipe.data = pipe.data.copy()
    # Repeat complete clamp assemblies at the established pitch above the string course.
    levels = sorted({round(centre(o)[2], 3) for o in roles["clamps"]})
    if len(levels) > 1:
        step = float(np.median(np.diff(levels)))
        upper = [o for o in roles["clamps"] if abs(centre(o)[2] - levels[-1]) < 0.002]
        for z in np.arange(levels[-1] + step, R.crown - diameter * 2, step):
            for o in upper:
                instance(o, col, "Drain collar", centre(o) + (0, 0, z - levels[-1]))
    for curve in pipe.data.splines:
        point = max(curve.points, key=lambda p: (pipe.matrix_world @ p.co.xyz).z)
        p = pipe.matrix_world @ point.co.xyz
        p.z = R.crown - diameter * 0.7
        point.co = (pipe.matrix_world.inverted() @ p).to_4d()
        d = diameter
        # Hollow receiving hopper with a folded rim under the drip edge.
        form = d * np.array(
            [
                [0.44, -0.4],
                [0.58, -0.4],
                [0.6, -0.12],
                [1.08, 0.23],
                [1.08, 0.51],
                [1.18, 0.51],
                [1.18, 0.63],
                [0.97, 0.63],
                [0.97, 0.29],
                [0.46, -0.09],
            ]
        )
        hopper = adopt(
            turn("Rain head", form, lead, segments=40, radius=d * 0.014), col
        )
        hopper.location = p
        block(
            col,
            "Scupper",
            lead,
            (p.x - d * 0.65, p.y - d * 0.26, p.z + 0.47 * d),
            (p.x + d * 0.65, R.y, R.crown + 0.01),
            0.005,
        )
    report["spout_to_bench"] = float(lip - (hi[0] + delta.x))
    lamps = sorted(roles["lamps"], key=lambda o: centre(o)[1])
    pier, wall = lamps
    # Preserve luminous centre and framing. Carry the load at the top, attach the
    # back of the scrollwork to a recessed wall plate and add the hanging link.
    scroll = roles["hanger"][0]
    a, b = extent(scroll)
    x, y, z = centre(wall)
    d = (b[0] - a[0]) * 0.5
    top = extent(wall)[1, 2]
    point = (x, y, top)
    depth = first_hit(walls, point, (0, 1, 0))
    if depth is None:
        # Upper ashlar is backed by the wall.
        raise ValueError("no material for the lamp hanger")
    mount = y + depth[0]
    beam = b[2] - (b[2] - top) * 0.42
    block(
        col,
        "Backplate",
        iron,
        (x - 3 * d, mount - 2 * d, a[2]),
        (x + 3 * d, R.y, b[2]),
        0.006,
    )
    block(
        col,
        "Hanger bar",
        iron,
        (x - d, y - d, beam - d),
        (x + d, mount, beam + d),
        0.004,
    )
    block(
        col,
        "Pendant",
        iron,
        (x - d * 0.62, y - d * 0.62, top - d),
        (x + d * 0.62, y + d * 0.62, beam),
        0.004,
    )
    x, y, z = centre(pier)
    height = centre(roles["arm"][0])[2]
    hit = first_hit(supports, (x, y, height), (1, 0, 0))
    if not hit:
        raise ValueError("no material for the pier lamp")
    dist, name = hit
    mount = x + dist
    block(
        col,
        "Pier strap",
        iron,
        (mount - 2 * d, y - 4 * d, height - 0.36),
        (mount + 4 * d, y + 4 * d, height + 0.073),
    )
    # The old brace and bar were dimensioned to the pillar axis. Stop at the strap.
    for rod in (*roles["arm"], *roles["brace"]):
        a, b = extent(rod)
        target = mount + d * 0.5
        if a[0] >= target:
            raise ValueError("arm starts inside pier")
        # Construct a straight tie or diagonal between the measured outer end
        # and its bearing. Do not nonuniformly scale the rotated section.
        c = centre(rod)
        ends = [Vector((a[0], c[1], c[2])), Vector((target, c[1], c[2]))]
        if rod in roles["brace"]:
            ends[0].z = height
            ends[1].z = height - min(height - a[2], (target - a[0]) * 0.85)
        vec = ends[1] - ends[0]
        obj = block(
            col,
            "Forged tie",
            iron,
            (-d, -d, -vec.length / 2),
            (d, d, vec.length / 2),
            0.003,
        )
        obj.rotation_euler = vec.to_track_quat("Z", "Y").to_euler()
        obj.location = sum(ends, Vector()) * 0.5
        retire(rod)
    report["lantern_anchors"] = [depth[1], name]
    report["runners"] = seat_runners(
        roles["sprays"],
        roles["stems"][0],
        surfaces=[*walls, *supports],
        clearance=R.seat * 0.058,
    )


def fit_return(scenes, roles, data, stone):
    """Replace unregistered elevations with a shared connected return. Scene order is immaterial."""
    R = measure(roles)
    cols = [
        group(name, scenes)
        for name in [
            "Return wall",
            "Piers and bearings",
            "Arches and infill",
            "Railing",
            "Slab and apron",
        ]
    ]
    report = dict(
        arcade_x=R.x,
        wall_y=R.y,
        stations=R.stations,
        crown=R.crown,
        spring=R.spring,
        end_clearance=R.y - R.stations[-1],
        seat=R.seat,
        common_base=True,
    )
    faces, supports = masonry(cols, R, data, roles, stone, report)
    surfaces = [
        *faces,
        *[o for o in cols[0].objects if not o.name.startswith("Carved return")],
    ]
    fittings(
        group("Wall and pier mounts", scenes), R, roles, surfaces, supports, report
    )
    bpy.context.view_layer.update()
    report["solids"] = sum(len(c.objects) for c in cols)
    return report
