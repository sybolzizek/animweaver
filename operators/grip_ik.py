"""Two-link reach with a rest-space bend plane and a target hand orientation."""

from mathutils import Vector, Matrix
import math


def basis(forward, normal):
    z = Vector(forward).normalized()
    x = Vector(normal).cross(z)
    if x.length < 1e-7:
        raise ValueError("parallel frame axes")
    x.normalize()
    return Matrix([x, z.cross(x), z]).transposed().to_quaternion()


def reach(upper, fore, target, pole, hand):
    """Displacements in a common parent frame. Return local deltas and reach residual."""
    a, b, d, k = map(Vector, (upper, fore, target, pole))
    l1, l2 = a.length, b.length
    if min(l1, l2, d.length) < 1e-7 or a.cross(b).length < 1e-8:
        raise ValueError("undefined rest plane")
    axis = d.normalized()
    k -= axis * k.dot(axis)
    if k.length < 1e-7:
        raise ValueError("undefined elbow pole")
    length = max(abs(l1 - l2) + 1e-6, min(l1 + l2 - 1e-6, d.length))
    along = (length**2 + l1 * l1 - l2 * l2) / (2 * length)
    elbow = axis * along + k.normalized() * math.sqrt(max(l1 * l1 - along**2, 0))
    second = axis * length - elbow
    q = basis(elbow, elbow.cross(second)) @ basis(a, a.cross(b)).inverted()
    r = b.rotation_difference(q.inverted() @ second)
    return q, r, (q @ r).inverted() @ hand, abs(d.length - length)


def contact_travel(samples, surface, approach, *, reach=0.07, gap=0.0008):
    """Signed rigid travel from a sampled pad to its first external contact.
    Samples and BVH must share coordinates. Approach points into the prop.
    A negative result indicates penetration. None means no ray met the object.
    """
    n = Vector(approach)
    if n.length < 1e-9 or not 0 <= gap < reach:
        raise ValueError("invalid probe")
    n.normalize()
    hits = []
    for point in samples:
        hit = surface.ray_cast(Vector(point) - reach * n, n, 2 * reach)
        if hit[0] is not None:
            hits.append(hit[3] - reach - gap)
    return min(hits, default=None)


def safe_curl(clearance, *, low=0.0, high=1.0, steps=24, subdivisions=16):
    """Return the first contact fraction on an ordered finger-closing path.
    clearance must return signed distances or None when outside the footprint.
    """
    if not 0 <= low < high <= 1 or subdivisions < 1 or steps < 1:
        raise ValueError("invalid search range")

    def blocked(t):
        d = clearance(t)
        if d is not None and not math.isfinite(d):
            raise ValueError("nonfinite distance")
        return d is not None and d < 0

    if blocked(low):
        raise ValueError("open pose already intersects; back off the wrist first")
    left = low
    for i in range(1, subdivisions + 1):
        right = low + (high - low) * i / subdivisions
        if blocked(right):
            for _ in range(steps):
                mid = (left + right) * 0.5
                if blocked(mid):
                    right = mid
                else:
                    left = mid
            return left
        left = right
    return high


class GripProbe:
    """Probe evaluated hand vertices against all rigid prop pieces in a reference frame."""

    def __init__(self, objects, frame):
        import bpy
        from mathutils.bvhtree import BVHTree

        self.frame = frame.copy()
        deps = bpy.context.evaluated_depsgraph_get()
        p = []
        f = []
        for ob in objects:
            ev = ob.evaluated_get(deps)
            transform = self.frame.inverted() @ ev.matrix_world
            offset = len(p)
            p.extend(transform @ v.co for v in ev.data.vertices)
            f.extend([offset + i for i in poly.vertices] for poly in ev.data.polygons)
        self.surface = BVHTree.FromPolygons(p, f)
        self.cache = {}

    def samples(self, body, prefixes, side):
        import bpy

        ev = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
        key = (body.name, tuple(prefixes), side, len(ev.data.vertices))
        if key not in self.cache:
            ids = {
                g.index
                for g in body.vertex_groups
                if g.name.endswith(side) and g.name.startswith(tuple(prefixes))
            }
            self.cache[key] = [
                v.index
                for v in ev.data.vertices
                if any(g.group in ids and g.weight > 0.2 for g in v.groups)
            ]
        xform = self.frame.inverted() @ ev.matrix_world
        return [xform @ ev.data.vertices[i].co for i in self.cache[key]]

    def solve(self, body, side, pose, digits, approach, *, gap=0.001, reach=0.09):
        """pose(offset,curls) updates the open hand and per-digit flexion in prop space."""
        curls = {i: 0.0 for i in digits}
        pose(0.0, curls)
        pads = self.samples(body, ("finger", "metacarpal", "wrist"), side)
        margin = contact_travel(pads, self.surface, approach, reach=reach, gap=gap)
        if margin is None:
            raise ValueError("no prop along approach axis")
        offset = margin - 0.002
        for i in digits:

            def clearance(t):
                curls[i] = t
                pose(offset, curls)
                pad = self.samples(body, (f"finger{i}-",), side)
                return contact_travel(pad, self.surface, approach, reach=reach, gap=gap)

            curls[i] = safe_curl(clearance, steps=12, subdivisions=7)
        pose(offset, curls)
        return offset, curls

    def digit_gaps(self, body, side, digits=range(1, 6)):
        """Minimum sampled skin distance per digit, in frame units. Not a force estimate."""
        gaps = {}
        for digit in digits:
            points = self.samples(body, (f"finger{digit}-",), side)
            if not points:
                raise ValueError(f"No skinned vertices for digit {digit}{side}")
            gaps[digit] = min(self.surface.find_nearest(v)[3] for v in points)
        return gaps


def opposing_contact(gaps, *, thumb=1, fingers=(2, 3, 4, 5), tolerance=0.002):
    """Necessary proximity test only. Does not certify force closure or normals."""
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Invalid contact tolerance")
    if thumb in fingers:
        raise ValueError("Thumb cannot oppose itself")
    return 0 <= gaps[thumb] <= tolerance and any(
        0 <= gaps[d] <= tolerance for d in fingers
    )
