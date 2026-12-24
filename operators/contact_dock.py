"""Find a visible crease and move a gripped asset by a marked point.

Distances in the section are in the reference object's coordinates. Grip
targets are world positions. Does not assume the artist used metre units.
"""

import math
import bpy
import numpy as np
from mathutils import Matrix, Vector, Quaternion
from . import hand_reach
from .grip_ik import reach


def crease(surface, reference, region, fraction, *, resolution=81):
    """Intersect evaluated skin in a rest landmark frame (+Y inward, Z up).
    Use the valley bracketed by two ridges, ignoring hits beyond the patch.
    """
    p = np.asarray(region, float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 6 or resolution < 9:
        raise ValueError("Expected a nonempty XYZ patch and at least 9 probes")
    if not 0 < fraction < 1 or not np.isfinite(p).all():
        raise ValueError("Need an interior section")
    lo, hi = p.min(0), p.max(0)
    span = hi - lo
    if min(span[0], span[2]) <= 0:
        raise ValueError("No cross-section")
    on = surface.evaluated_get(bpy.context.evaluated_depsgraph_get())
    T = on.matrix_world.inverted() @ reference.matrix_world
    inv = T.inverted()
    axis = T.to_3x3() @ Vector((0, 1, 0))
    x = lo[0] + fraction * span[0]
    rows = np.linspace(lo[2], hi[2], resolution)
    sections = []
    for dx in (-0.018, 0.0, 0.018):
        hit_y = []
        for z in rows:
            a = Vector((x + dx * span[0], lo[1] - 0.5 * span[2], z))
            ok, point, _, _ = on.ray_cast(T @ a, axis)
            depth = (inv @ point).y
            hit_y.append(depth if ok and depth < hi[1] + 0.25 * span[2] else np.nan)
        sections.append(hit_y)
    raw = np.array(sections)
    coverage = np.isfinite(raw).all(0)
    if coverage.sum() < 0.7 * resolution:
        raise ValueError("Insufficient visible surface")
    y = np.interp(rows, rows[coverage], np.median(raw[:, coverage], axis=0))
    depth = np.minimum(
        y - np.minimum.accumulate(y), y - np.minimum.accumulate(y[::-1])[::-1]
    )
    depth[~coverage] = 0
    i = int(np.argmax(depth))
    if depth[i] < 0.005 * span[2]:
        raise ValueError("No recessed seam between two ridges")
    return Vector((x, raw[1, i], rows[i])), float(depth[i])


def orientation(rig, data, side):
    bone = rig.pose.bones[side + "2"]
    return (bone.matrix @ bone.bone.matrix_local.inverted()).to_quaternion() @ Matrix(
        data[side + "basis"]
    ).to_quaternion()


def aim_held(
    rig,
    data,
    side,
    prop,
    contact,
    world_point,
    pole,
    *,
    frame=None,
    clearance=0.0,
    samples=41,
    max_tilt=24.0,
    obstacles=(),
):
    """Maintain the captured palm/prop offset while meeting a tip target.

    Search axially about the held item's Z axis and bound its inclination.
    Obstacles are (world point, world safety radius) for the palm capsule.
    """
    if samples < 3 or not 0 <= max_tilt < 90 or clearance < 0:
        raise ValueError("Invalid angular search or clearance")
    W = rig.matrix_world
    size = W.to_scale()
    if min(size) <= 0 or max(size) / min(size) > 1.0001:
        raise ValueError("Arm space must have a uniform positive scale")

    def local(point):
        return W.inverted() @ Vector(point)

    old = W.inverted() @ prop.matrix_world
    tip = old.inverted() @ local(contact)
    Q = old.to_quaternion()
    palm = orientation(rig, data, side)
    delta = Q.inverted() @ palm
    wrist = rig.pose.bones[side + "2"].head.copy()
    offset = old.inverted() @ wrist
    a, b, c = map(Vector, data[side + "joints"])
    H = Matrix(data[side + "basis"]).to_quaternion().inverted()
    goal = local(world_point)
    avoid = [(local(x), (r + clearance) / size.x) for x, r in obstacles]
    forward = Q @ Vector((1, 0, 0))
    best = None
    for lean in np.linspace(-max_tilt, max_tilt, 9):
        for yaw in np.linspace(-math.pi, math.pi, samples, endpoint=False):
            turn = (
                Q
                @ Quaternion((0, 0, 1), yaw)
                @ Quaternion((0, 1, 0), math.radians(lean))
            )
            grasp = turn @ delta
            base = goal - turn @ tip
            w = base + turn @ offset
            try:
                qa, _, _, miss = reach(b - a, c - b, w - a, pole, grasp @ H)
            except ValueError:
                continue
            elbow = a + qa @ (b - a)
            u = (w - elbow).normalized()
            hand = grasp @ Vector((1, 0, 0))
            flex = math.pi - (a - elbow).angle(w - elbow)
            cost = (1 - u.dot(hand)) * 1.35 + max(0.0, flex - 2.41) ** 2 * 5
            cost += (
                12000 * (miss * size.x) ** 2
                + 0.38 * (1 - forward.dot(hand))
                + 0.001 * lean**2
            )
            for x, r in avoid:
                dist = min(
                    (w.lerp(base, float(t)) - x).length for t in (0, 0.3, 0.65, 1)
                )
                cost += (size.x * max(0, r - dist)) ** 2 * 5000
            if best is None or cost < best[0]:
                best = (
                    cost,
                    w,
                    grasp,
                    base,
                    turn,
                    math.degrees(flex),
                    math.degrees(u.angle(hand)),
                )
    if best is None:
        raise ValueError("No valid wrist pose for this prop")
    _, w, grasp, base, turn, flex, bend = best
    hand_reach.pose(rig, data, side, frame, w, pole, grasp)
    prop.matrix_world = W @ Matrix.LocRotScale(base, turn, old.to_scale())
    if frame is not None:
        rotation = {
            "QUATERNION": "rotation_quaternion",
            "AXIS_ANGLE": "rotation_axis_angle",
        }.get(prop.rotation_mode, "rotation_euler")
        for key in ("location", rotation):
            prop.keyframe_insert(key, frame=frame)
    bpy.context.view_layer.update()
    return dict(
        residual_mm=1000 * ((prop.matrix_world @ tip) - Vector(world_point)).length,
        elbow_flex=flex,
        wrist_bend=bend,
    )


def aim_support(
    rig, data, side, world_point, pole, *, finger=1, frame=None, rotation=None
):
    """Place the actual curled distal pad centroid, not the straight rest finger tip."""
    points = data["rest"]
    weights = data[side + "finger"][finger, -1]
    if not np.any(weights > 0.35):
        raise ValueError("No fingertip influence")
    pivot = np.average(points, axis=0, weights=weights**3)
    local = Matrix(data[side + "basis"]).inverted() @ Vector(
        pivot - data[side + "joints"][2]
    )
    q = rotation if rotation is not None else orientation(rig, data, side)
    wrist = rig.matrix_world.inverted() @ Vector(world_point) - q @ local
    return hand_reach.pose(rig, data, side, frame, wrist, pole, q)

class GraspTransfer:
    """Lift a captured grip off a socket towards an animated source wrist.
    Chase the source in world coordinates, keeping the original wrist/prop transform.
    All actions are written on the destination, never on the motion donor.
    """
    def __init__(self,rig,data,side,prop=None):
        self.rig,self.data,self.side=rig,data,side
        self.prop=prop
        self.origin,self.elbow,self.wrist=[rig.pose.bones[side+str(i)].head.copy() for i in range(3)]
        self.pole=self.elbow-self.origin
        self.limit=self.pole.length+(self.wrist-self.elbow).length
        self.palm=orientation(rig,data,side)
        self.grip=None
        if prop is not None:
            self.grip=(rig.matrix_world@self._seat()).inverted()@prop.matrix_world
            prop.rotation_mode='QUATERNION'

    def _seat(self):
        b=self.rig.pose.bones[self.side+'2']
        return b.matrix@b.bone.matrix_local.inverted()

    def follow(self,world_target,weight,frame):
        if not 0<=weight<=1:raise ValueError("Invalid release")
        arm=self.rig
        goal=arm.matrix_world.inverted()@Vector(world_target)
        wrist=self.wrist.lerp(goal,float(weight))
        delta=wrist-self.origin
        if delta.length>self.limit*.98:
            wrist=self.origin+delta.normalized()*self.limit*.98
        guide=(self.wrist-self.origin).rotation_difference(wrist-self.origin)
        hand=guide@self.palm
        hand_reach.pose(arm,self.data,self.side,frame,wrist,guide@self.pole,hand)
        bpy.context.view_layer.update()
        self.seat_prop(frame)

    def seat_prop(self,frame):
        """Reapply the saved local grip after an independent IK pass."""
        if self.grip is None:return
        arm=self.rig
        old=self.prop.rotation_quaternion.copy()
        self.prop.matrix_world=arm.matrix_world@self._seat()@self.grip
        self.prop.rotation_quaternion.make_compatible(old)
        if frame is not None:
            for path in ('location','rotation_quaternion'):
                self.prop.keyframe_insert(path,frame=frame)
        bpy.context.view_layer.update()
