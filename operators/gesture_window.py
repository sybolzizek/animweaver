"""Shot-local perspective fitting of arm gestures, rib cage and eyeline.

Reads the paired performance carrier and ensemble_orbit rows. The objective
uses joint origins and the actual posed phalanges including finger curl.
All motion is rotational in the original FK chain. No change to limb lengths.
"""

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from scipy.interpolate import PchipInterpolator

from .body_tasks import origins, local_keys
from .foreshorten import _world
from .hand_arc import _skeleton, _hand
from .hand_projection import _finger_bends, _gate, _project
from .impact_lens import _axes
from .partner_motion import unit


_BODY = 7 + 6 + 2 * 7  # camera, spine/head and both arm chains


def _rot(v):
    return Rotation.from_rotvec(v).as_matrix()


def _apply(R, p):
    return (R @ p[..., None])[..., 0]


def _pose(tracks, actor, b, ix, translation):
    """Unkeyed phalanges inherit their actual parent, including metacarpals."""
    rotations = _world(tracks, actor, b, ix)
    if "root" not in rotations:
        rotations["root"] = np.broadcast_to(np.eye(3), (len(ix), 3, 3))
    for k in b:
        if k.startswith("finger") and k not in rotations:
            parent = b[k][0]
            while parent and parent not in rotations:
                parent = b[parent][0]
            rotations[k] = rotations[parent]
    return rotations, origins(b, rotations, translation)


def fit_window(
    tracks,
    rest,
    rows,
    observations,
    *,
    window,
    actor="A",
    aspect=16 / 9,
    sensor=24.0,
    continuity=0.68,
    free_hands=("L", "R"),
    max_regression=0.002,
):
    """Fit sparse multi-mark observations to a moving perspective insert.

    observations maps source times to {marks: {name: [u,v,weight]}, ...}.
    Marks include named body landmarks, fingerN.{base,pip,dip,tip}.L/R
    and facial anchors. Optional 'front', 'up', 'torso' give desired camera-
    space unit vectors followed by weight. 'dorsal.L/R' is a signed cosine
    and a weight. 'height' describes the vertical eye-plane field in metres.
    Measurements belong on frames of the input clock. Endpoints of the
    window without observations taper to the incoming pose. Returns new
    camera rows and a projection report. Tracks are updated in place.

    Only observed non-thumb digits of free_hands can change curl. Exclude
    prop hands to preserve their local keys. max_regression limits each
    mark's error increase in image heights at observed times (None disables
    the guard). residuals contains before/after distances in the same units.
    """
    clock = np.asarray(tracks["time"])
    data = np.array(rows, float)
    free_hands = set(free_hands)
    if not free_hands <= {"L", "R"} or (
        max_regression is not None
        and (not np.isfinite(max_regression) or max_regression < 0)
    ):
        raise ValueError(
            "Expected free hand sides and a non-negative regression budget"
        )
    if (
        not observations
        or min(sensor, aspect) <= 0
        or not np.isfinite([sensor, aspect]).all()
        or data.shape != (len(clock), 9)
        or not np.all(np.diff(clock) > 0)
        or not np.isfinite(data).all()
        or not 0 <= continuity <= 2
    ):
        raise ValueError("Ordered clock, valid projection and marks required")
    lo, hi = window
    ix = np.flatnonzero((clock >= lo) & (clock <= hi))
    if (
        len(ix) < 2
        or not set(observations).issubset(set(clock[ix]))
        or not np.all(np.asarray(data[ix, 7]) > 0)
        or np.any(np.linalg.norm(data[ix, 4:7] - data[ix, 1:4], axis=1) < 1.0e-6)
    ):
        raise ValueError("Expected observed frames within the exposed interval")
    b = _skeleton(rest)
    translation = tracks[actor + "_move"][ix] * rest["scale"]
    src, before = _pose(tracks, actor, b, ix, translation)
    view = _gate(data[ix])
    cam = data[ix, 1:4]
    az = np.rad2deg(np.arctan2(view[:, 2, 0], -view[:, 2, 1]))
    el = np.rad2deg(np.arcsin(view[:, 2, 2]))
    rr = np.degrees(data[ix, 8])
    mm = data[ix, 7]
    sides = (".L", ".R")
    spine = ["spine%02d" % i for i in range(5, 0, -1)]
    neck = ["neck01", "neck02", "neck03", "head"]

    def fractions(chain):
        lengths = np.array([np.linalg.norm(b[n][2] - b[n][1]) for n in chain])
        return lengths.cumsum() / lengths.sum()

    sf = fractions(spine)
    nf = fractions(neck)
    origin = {
        "hip": "root",
        "core": "spine01",
        "chest": "spine01",
        "ribs": "spine02",
        "neck": "neck02",
        "eyes": "head",
        "chin": "head",
        "brow": "head",
        "temple": "head",
        "back": "spine01",
    }
    marks = {
        k: tracks[actor + ":" + k][ix] for k in origin if actor + ":" + k in tracks
    }
    radials = {}
    flexion = {}
    hand = {}
    wrist_floor = {}
    observed = {k for reading in observations.values() for k in reading["marks"]}
    fingers = []
    for s in sides:
        a, e, w = ("upperarm01" + s, "lowerarm01" + s, "wrist" + s)
        radials[s] = unit(np.cross(before[e] - before[a], before[w] - before[e]))
        flexion[s] = np.degrees(
            np.arccos(
                np.clip(
                    np.sum(
                        unit(before[e] - before[a]) * unit(before[w] - before[e]),
                        axis=1,
                    ),
                    -1,
                    1,
                )
            )
        )
        hand[s] = src[w] @ _hand(b, s)[0]
        # Do not force a pre-existing wrist bend to straighten just to
        # satisfy a generic prior, especially on the unobserved side.
        palm = unit(before["finger3-1" + s] - before[w])
        wrist_floor[s] = np.minimum(0.42, (unit(before[w] - before[e]) * palm).sum(1))
        for name, bone in (
            ("shoulder", a),
            ("elbow", e),
            ("wrist", w),
            ("hand", "finger3-1" + s),
        ):
            marks[name + s] = before[bone]
            origin[name + s] = bone
        for j in range(1, 6):
            for n, part in enumerate(("base", "pip", "dip", "tip"), 1):
                key = f"finger{j}.{part}" + s
                bone = f"finger{j}-{min(n, 3)}" + s
                marks[key] = before[bone]
                if n == 4:
                    marks[key] = marks[key] + src[bone] @ (b[bone][2] - b[bone][1])
                origin[key] = w
        for tag in ("tips", "grip"):
            if actor + ":" + tag + s in tracks:
                marks[tag + s] = tracks[actor + ":" + tag + s][ix]
                origin[tag + s] = w
        if s[1] not in free_hands:
            continue
        for j in range(2, 6):
            names = [f"finger{j}-{link}" + s for link in (1, 2, 3)]
            tags = [f"finger{j}.{part}" + s for part in ("pip", "dip", "tip")]
            if not observed.intersection(tags):
                continue
            dirs = [src[k] @ unit(b[k][2] - b[k][1]) for k in names]
            normal = (-1 if s == ".L" else 1) * hand[s][:, :, 1]
            axis, pip, dip = _finger_bends(dirs, normal)
            # Limits apply to the resulting curl. A pose already outside
            # the range may move back in, but never further out.
            bend = np.column_stack([pip, dip])
            lower = np.minimum(0, -bend)
            upper = np.maximum(0, [105, 80] - bend)
            fingers.append((s, names, axis, lower, upper))
            origin.update(zip(tags, (names[1], names[2], names[2])))
            if j == 3 and "tips" + s in marks:
                origin["tips" + s] = names[2]
    # Positional controls are calibrated on the eye plane. This avoids
    # dragging the cast through the floor to make the framing work.
    center = marks["eyes"]
    old_local = _apply(view, center - cam)
    base_uv = _project(old_local, mm[:, None] / sensor, aspect)
    span = -old_local[:, 2] * sensor / mm
    if np.min(span) <= 0:
        raise ValueError("Eye mark behind camera")
    # Camera and pose corrections in degrees, gate units and log focals.
    prior = np.array(
        [17, 12, 12, 0.19, 0.18, 0.12, 0.16]
        + [12] * 3
        + [14] * 3
        + ([24] * 3 + [19] + [37] * 3) * 2
        + [10, 22, 28, 18] * len(fingers)
    )
    bound = np.array(
        [39, 27, 39, 0.37, 0.41, 0.27, 0.39]
        + [23] * 3
        + [32] * 3
        + ([47] * 3 + [44] + [68] * 3) * 2
        + [18, 45, 55, 35] * len(fingers)
    )
    # Prefer a local change over moving an entire arm or reframing the shot.
    penalty = np.full_like(prior, 0.046)
    penalty[_BODY:] = 0.002
    active_bones = {k for _, names, *_ in fingers for k in names}

    def decode(i, x, reading):
        def swing(block):
            return np.radians(x[:, block : block + 3] @ view[i])

        units = len(x)
        eye = np.broadcast_to(np.eye(3), (units, 3, 3))
        shift = {"root": eye}
        point = {"root": before["root"][i]}

        def child(key, parent, R):
            shift[key] = R
            point[key] = point[parent] + shift[parent] @ (
                before[key][i] - before[parent][i]
            )

        n = "root"
        for key, wgt in zip(spine, sf):
            child(key, n, _rot(swing(7) * wgt))
            n = key
        for key, wgt in zip(neck, nf):
            child(key, n, _rot((1 - wgt) * swing(7) + wgt * swing(10)))
            n = key
        for j, s in enumerate(sides):
            start = 13 + 7 * j
            a, e, f, w = (
                "upperarm01" + s,
                "lowerarm01" + s,
                "lowerarm02" + s,
                "wrist" + s,
            )
            U = _rot(swing(start)) @ shift["spine01"]
            flex = flexion[s][i]
            bent = (
                np.clip(flex + x[:, start + 3], min(flex, 5.0), max(flex, 145.0)) - flex
            )
            F = U @ _rot(np.radians(bent[:, None]) * radials[s][i])
            W = _rot(swing(start + 4)) @ F
            child("clavicle" + s, "spine01", shift["spine01"])
            child(a, "clavicle" + s, U)
            child(e, a, F)
            child(f, e, F)
            child(w, f, W)
            child("finger3-1" + s, w, W)

        for j, (s, names, axis, lower, upper) in enumerate(fingers):
            start = _BODY + 4 * j
            spread = np.radians(x[:, start, None]) * hand[s][i, :, 2]
            angles = x[:, start + 1 : start + 4].copy()
            angles[:, 1:] = np.clip(angles[:, 1:], lower[i], upper[i])
            parent = "wrist" + s
            base = shift[parent] @ _rot(spread)
            for k, angle in zip(names, np.cumsum(angles, axis=1).T):
                child(k, parent, base @ _rot(np.radians(angle[:, None]) * axis[i]))
                parent = k

        def pos(k):
            n = origin[k]
            return point[n] + shift[n] @ (marks[k][i] - before[n][i])

        V = _axes(az[i] + x[:, 0], el[i] + x[:, 1], rr[i] + x[:, 2])
        scale = span[i] * np.exp(x[:, 3])
        focal = mm[i] * np.exp(x[:, 4])
        gate = base_uv[i] + x[:, 5:7]
        pivot = pos("eyes") + _apply(
            V[:, :2].transpose(0, 2, 1), (0.5 - gate) * [aspect, -1] * scale[:, None]
        )
        eye_pos = pivot + V[:, 2] * (scale * focal / sensor)[:, None]
        if reading is None:
            corrected = {
                k: Q[0] @ src[k][i]
                for k, Q in shift.items()
                if k in src
                and k != "root"
                and (not k.startswith("finger") or k in active_bones)
            }
            row = np.r_[
                data[ix[i], 0],
                eye_pos[0],
                pivot[0],
                focal[0],
                np.radians(rr[i] + x[0, 2]),
            ]
            return corrected, row
        world = np.stack([pos(k) for k in reading["marks"]], axis=1)
        local = (world - eye_pos[:, None]) @ V.transpose(0, 2, 1)
        uv = _project(local, focal[:, None, None] / sensor, aspect)
        goal = np.asarray(list(reading["marks"].values()), float)
        diff = (uv - goal[:, :2]) * [aspect, 1] * np.sqrt(goal[:, 2:])
        errors = [diff.reshape(units, -1), 6 * np.maximum(0, local[:, :, 2] + 0.08)]
        for k, bone, ax in (
            ("front", "head", 1),
            ("up", "head", 2),
            ("torso", "spine01", 1),
        ):
            if k in reading:
                aim = np.array(reading[k])
                vec = V @ shift[bone] @ src[bone][i, :, ax]
                errors.append(
                    ((vec if ax == 2 else -vec) - unit(aim[:3])) * np.sqrt(aim[3])
                )
        for j, s in enumerate(sides):
            fore = unit(point["wrist" + s] - point["lowerarm01" + s])
            palm = unit(point["finger3-1" + s] - point["wrist" + s])
            errors.append(
                np.maximum(0, wrist_floor[s][i] - (fore * palm).sum(1, keepdims=True))
            )
            if "dorsal" + s in reading:
                value, weight = reading["dorsal" + s]
                goal_dir = unit(point["wrist" + s] - eye_pos)
                facing = (1 - 2 * j) * shift["wrist" + s] @ hand[s][i, :, 2]
                errors.append(
                    (np.sum(facing * goal_dir, axis=1, keepdims=True) - value)
                    * np.sqrt(weight)
                )
        if "height" in reading:
            height, wt = reading["height"]
            errors.append((scale - height)[:, None] * np.sqrt(wt))
        return np.column_stack(errors), uv

    keys = []
    report = {}
    for time in sorted(set(observations) | {clock[ix[0]], clock[ix[-1]]}):
        if isinstance(time, np.generic):
            time = time.item()
        i = np.searchsorted(clock[ix], time)
        if time not in observations:
            keys.append((time, np.zeros_like(prior)))
            continue
        reading = observations[time]
        for tag in ("front", "up", "torso", "dorsal.L", "dorsal.R", "height"):
            if tag in reading:
                hint = np.asarray(reading[tag], float)
                direction = tag in ("front", "up", "torso")
                if (
                    hint.shape != ((4,) if direction else (2,))
                    or not np.isfinite(hint).all()
                    or hint[-1] < 0
                    or (direction and np.linalg.norm(hint[:3]) < 1.0e-8)
                    or (tag == "height" and hint[0] <= 0)
                    or (tag.startswith("dorsal.") and abs(hint[0]) > 1)
                ):
                    raise ValueError("Invalid camera observation for " + tag)
        target = np.asarray(list(reading["marks"].values()), float)
        if (
            target.ndim != 2
            or target.shape[1] != 3
            or len(target) < 4
            or not np.isfinite(target).all()
            or np.any(target[:, 2] <= 0)
        ):
            raise ValueError(
                "Need at least four finite observations with positive weights"
            )
        previous = keys[-1][1] if keys else np.zeros_like(prior)
        history = continuity if keys else 0.0

        def distance(uv):
            return np.linalg.norm((uv - target[:, :2]) * [aspect, 1], axis=-1)

        _, initial = decode(i, np.zeros_like(prior)[None], reading)
        baseline = distance(initial[0])

        def cost(x):
            err, uv = decode(i, x, reading)
            terms = [
                err,
                penalty * x / prior,
                1.2 * history * penalty * (x - previous) / prior,
            ]
            if fingers:
                # Soft coupling leaves independent distal motion when visible.
                curl = x[:, _BODY:].reshape(len(x), -1, 4)
                terms.append(0.002 * (curl[:, :, 3] - 0.62 * curl[:, :, 2]) / 18)
            if max_regression is not None:
                terms.append(
                    8 * np.maximum(0, distance(uv) - baseline - 0.9 * max_regression)
                )
            return np.column_stack(terms)

        def solve(seed, start=0):
            def full(x):
                values = np.broadcast_to(seed, (len(x), len(seed))).copy()
                values[:, start:] = x
                return values

            def jac(x):
                dx = prior[start:] * 1.0e-6
                z = cost(full(np.vstack([x, x + np.diag(dx)])))
                return ((z[1:] - z[0]) / dx[:, None]).T

            fit = least_squares(
                lambda q: cost(full(q[None]))[0],
                seed[start:],
                jac=jac,
                bounds=(-bound[start:], bound[start:]),
                x_scale=prior[start:],
                max_nfev=54,
            )
            return full(fit.x[None])[0]

        accepted = solve(previous)
        guarded = []
        if max_regression is not None:
            # Conflicting marks can still beat the soft penalty. Preserve
            # the strongest admissible correction before interpolating.
            trials = accepted * np.r_[0.5 ** np.arange(10), 0.0][:, None]
            _, uv = decode(i, trials, reading)
            limit = baseline + max_regression + 1e-10
            bad = distance(uv) > limit
            guarded = [k for k, reject in zip(reading["marks"], bad[0]) if reject]
            accepted = trials[np.flatnonzero(~bad.any(axis=1))[0]]
            if guarded and fingers:
                # A conflicting wrist or camera goal must not erase an
                # unrelated finger correction. Freeze the accepted body
                # and retry independent chains, keeping only safe ones.
                retry = solve(accepted, _BODY)
                _, check = decode(i, retry[None], reading)
                failed = {
                    origin[k]
                    for k, reject in zip(reading["marks"], distance(check[0]) > limit)
                    if reject
                }
                for j, (_, names, *_) in enumerate(fingers):
                    if failed.isdisjoint(names):
                        start = _BODY + j * 4
                        accepted[start : start + 4] = retry[start : start + 4]
        keys.append((time, accepted))
        report[time] = {"delta": accepted[:_BODY].round(2).tolist(), "guarded": guarded}
    solved = PchipInterpolator(*zip(*keys))(clock[ix])
    output = {}
    active = np.any(abs(solved) > 1.0e-10, axis=1)
    for i, x in enumerate(solved):
        r, row = decode(i, x[None], None)
        for k, v in r.items():
            output.setdefault(k, []).append(v)
        if not active[i]:
            continue
        data[ix[i]] = row
    result = {k: np.array(v) for k, v in output.items()}
    # Carry intervening keyed bones (e.g. metacarpals) with the corrected
    # ancestor. Otherwise converting absolute goals to local keys double
    # applies wrist motion to the fingers.
    for k in output:
        parent = b[k][0]
        while parent and parent not in src:
            parent = b[parent][0]
        if parent and parent not in result:
            ancestor = b[parent][0]
            while ancestor and ancestor not in result:
                ancestor = b[ancestor][0]
            result[parent] = src[parent]
            if ancestor:
                result[parent] = (
                    result[ancestor] @ src[ancestor].swapaxes(1, 2) @ src[parent]
                )
    pending = dict(tracks)
    for k, q in local_keys(b, result).items():
        if k in output:
            name = actor + "_" + k
            chan = tracks.get(name)
            if chan is None:
                chan = np.tile([1.0, 0.0, 0.0, 0.0], (len(clock), 1))
            signed = q * np.where((chan[ix] * q).sum(1, keepdims=True) < 0, -1, 1)
            if np.any(np.abs(signed[active] - chan[ix[active]]) > 1e-10):
                pending[name] = chan.copy()
                pending[name][ix[active]] = signed[active]

    # Read the emitted local keys through the rig, not the optimizer's
    # temporary world matrices. Keep derived landmark tracks in sync.
    actual, after = _pose(pending, actor, b, ix, translation)
    points = {}
    for k, xyz in marks.items():
        n = origin[k]
        delta = actual[n] @ src[n].swapaxes(1, 2)
        points[k] = after[n] + _apply(delta, xyz - before[n])
    final_view = _gate(data[ix])
    for time, entry in report.items():
        i = np.searchsorted(clock[ix], time)
        row = data[ix[i]]
        entry["marks"], entry["residuals"] = {}, {}
        for k, (u, v, _) in observations[time]["marks"].items():
            start = _project(view[i] @ (marks[k][i] - cam[i]), mm[i] / sensor, aspect)
            end = _project(
                final_view[i] @ (points[k][i] - row[1:4]), row[7] / sensor, aspect
            )
            pair = np.array([start, end])
            dist = np.linalg.norm((pair - [u, v]) * [aspect, 1], axis=1)
            entry["marks"][k] = pair.ravel().round(3).tolist()
            entry["residuals"][k] = dist.tolist()
            if max_regression is not None and dist[1] > dist[0] + max_regression + 1e-6:
                raise ValueError(
                    f"Written pose exceeds regression budget at {time} for {k}"
                )
    for k, chan in pending.items():
        if k not in tracks:
            tracks[k] = chan
        elif chan is not tracks[k]:
            tracks[k][ix[active]] = chan[ix[active]]
    for k, xyz in {**points, "matrix": actual["head"]}.items():
        if actor + ":" + k in tracks:
            tracks[actor + ":" + k][ix[active]] = xyz[active]
    return data, report
