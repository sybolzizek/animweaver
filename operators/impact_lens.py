"""Shot-local composition from moving anatomical marks and timed contact points.

All frames are on the input clock. Gate y runs downwards, roll is degrees
around the camera's local Z. No scene evaluation is needed for the solve.
"""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Shot:
    label: str
    subject: str
    keys: tuple  # time, azimuth, elevation, roll, field height, mm, gate x,y
    smooth: float = 1.0  # in timeline samples, no bleed through cuts
    counter: tuple = ()  # optional second mark, gate x/y
    readable: tuple = ()  # actors whose faces must clear the opposing head
    pinned: bool = False  # lens has already been fitted against the full insert


def open_pair(shots, times, roles, responses):
    """Stage a two-face shot before the final arm solve. Yaw lives in the
    neck/spine chain, not in a world-space correction to the face mesh.
    The attack and its target travel together through the subsequent IK.
    """
    from .partner_motion import interp

    for i, shot in enumerate(shots):
        if not shot.readable:
            continue
        start = shot.keys[0][0]
        stop = shots[i + 1].keys[0][0] if i + 1 < len(shots) else times[-1] + 1
        ix = np.flatnonzero((times >= start) & (times < stop))
        if not len(ix):
            continue
        lens = np.median(np.unwrap([q[1] for q in shot.keys], period=360.0))
        for actor, role in zip("AB", roles):
            if actor not in shot.readable:
                continue
            pose = responses[actor]
            gaze, twist, pivot = interp(
                [dict(pivot=0.0) | e for e in role["events"]],
                times[ix],
                ("gaze", "twist", "pivot"),
            )
            yaw = role["face"] * 90 + pivot + gaze + pose[6, ix]
            offset = (lens - yaw + 180) % 360 - 180
            # Retain the player's eye line. Allow a more oblique view of
            # the near actor, but never let the nape fill the entire gate.
            angle = 16 if shot.subject.startswith(actor + ":eyes") else 41
            turn = np.sign(offset) * np.minimum(58, np.maximum(0, abs(offset) - angle))
            neck = gaze + pose[6, ix] - twist - pose[3, ix]
            torso = np.clip(neck + turn - np.clip(neck + turn, -56, 56), -16, 16)
            pose[3, ix] += torso
            pose[6, ix] += np.clip(turn, torso - neck - 60, torso - neck + 60)


def _clearance(tracks, actors, i, basis, center, gate, h, dist, aspect):
    """Penalize hidden eye lines and projected overlap of head volumes."""
    penalty = 0.0
    footprints = []
    for actor in actors:
        axis = -tracks[actor + ":matrix"][i, :, 1]
        eyes = tracks[actor + ":eyes"][i]
        size = np.linalg.norm(eyes - tracks[actor + ":chin"][i])
        skull = eyes - axis * size * 0.72
        forward = basis[..., 2, :]
        penalty += 0.8 * np.maximum(0.0, 0.49 - forward @ axis) ** 2
        pos = _project(basis, skull - center, gate, h, dist, aspect)
        radius = size * dist / np.maximum(0.06, dist - forward @ (skull - center)) / h
        for uv, r in footprints:
            gap = np.linalg.norm((pos - uv) * [aspect, 1.0], axis=-1)
            penalty += 4.5 * np.maximum(0.0, 0.95 * (radius + r) - gap) ** 2
        footprints.append((pos, radius))
    return penalty


def _axes(az, el, roll):
    a, e, r = np.deg2rad(az), np.deg2rad(el), np.deg2rad(roll)
    x, y, z = np.broadcast_arrays(np.sin(a), -np.cos(a), np.sin(e))
    n = np.stack([x * np.cos(e), y * np.cos(e), z], axis=-1)
    horizontal = np.stack([-y, x, np.zeros_like(z)], axis=-1)
    up = np.cross(n, horizontal)
    right = horizontal * np.cos(r)[..., None] + up * np.sin(r)[..., None]
    return np.stack([right, np.cross(n, right), n], axis=-2)


def _project(basis, rel, gate, height, dist, aspect):
    xyz = basis @ rel
    return (xyz[..., :2] - (0.5 - gate) * [height * aspect, -height]) * [
        1 / aspect,
        -1,
    ] / height * (dist / np.maximum(0.025, dist - xyz[..., 2, None])) + 0.5


def _smooth(x, sigma):
    if sigma <= 0:
        return x
    r = int(np.ceil(2.7 * sigma))
    w = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    p = np.pad(x, ((r, r), (0, 0)), mode="edge")
    return np.stack(
        [np.convolve(col, w / w.sum(), mode="valid") for col in p.T], axis=1
    )


def _path(keys, t):
    a = np.asarray(keys, float)
    if len(a) == 1:
        return np.broadcast_to(a[0, 1:], (len(t), a.shape[1] - 1)).copy()
    if not np.all(np.diff(a[:, 0]) > 0):
        raise ValueError("Lens key times must increase")
    # Linear pulls retain holds. Smooth pans, never interpolate through a cut.
    return np.stack([np.interp(t, a[:, 0], col) for col in a[:, 1:].T], axis=1)


def _impulse(track, h, i, first, axes):
    anchor = track[h["target"]][i]
    src = h["striker"]
    if src == "floor":
        dst = np.array(anchor).copy()
        dst[2] = 0
        world = np.array([0.0, 0.0, -1.0])
    else:
        dst = 0.65 * track[src][i] + 0.35 * anchor
        p = track[src]
        # Evaluate the approach in a single camera basis. This excludes orbit,
        # roll and the camera kick itself from apparent impact direction.
        world = p[i] - p[max(first, i - 4)]
        chain = src.split(":")[0] + (":hip" if ":foot." in src else ":core")
        if np.linalg.norm((axes @ world)[:2]) < 0.035:
            world = anchor - track[chain][i]
    location = h.get("world")
    if location is not None:
        dst = np.asarray(location, dtype=float)
    return dst, world


def direct(
    tracks, hits, shots, *, clock=60.0, aspect=16 / 9, sensor=24.0, observations=()
):
    """Return ensemble_orbit rows, normalized screen events and shot markers."""
    times = np.asarray(tracks["time"])
    edges = np.searchsorted(times, [s.keys[0][0] for s in shots] + [times[-1] + 1])
    if not np.all(np.diff(times) > 0) or edges[0] or min(np.diff(edges)) < 1:
        raise ValueError(
            "Every shot needs at least one exposure, starting at the first frame"
        )
    events = {}
    for hit in hits:
        i = int(np.argmin(abs(times - float(hit["frame"]))))
        events.setdefault(i, []).append(hit)
    rows = []
    projected = []
    markers = []
    for shot, start, stop in zip(shots, edges, edges[1:]):
        markers.append((int(start + 1), shot.label))
        t = times[start:stop]
        p = _smooth(np.asarray(tracks[shot.subject][start:stop]), shot.smooth)
        path = _path(shot.keys, t)
        if shot.counter:
            # Damped two-target fit. Search a bounded angular patch to keep
            # both subjects readable when the nearer silhouette crosses the lens.
            k, x, y = shot.counter
            span = 63 if shot.readable else 33
            da = np.arange(-span, span + 0.1, 3)[:, None]
            de = np.arange(-18, 18.1, 3)[None, :]
            for j, (a, e, r, h, mm, gx, gy) in enumerate(path):
                unit = _axes(a + da, np.clip(e + de, -76, 82), r)
                uv = _project(
                    unit,
                    tracks[k][j + start] - p[j],
                    np.array([gx, gy]),
                    h,
                    mm * h / sensor,
                    aspect,
                )
                penalty = (
                    np.sum((uv - [x, y]) ** 2, axis=-1)
                    + (0.0035 * da) ** 2
                    + (0.005 * de) ** 2
                )
                # An eye-line shot must not turn into a profile just to fit
                # the second actor. Keep three-quarter angles available.
                face = shot.subject.split(":")[0] + ":matrix"
                if shot.readable:
                    penalty += _clearance(
                        tracks,
                        shot.readable,
                        j + start,
                        unit,
                        p[j],
                        np.array([gx, gy]),
                        h,
                        mm * h / sensor,
                        aspect,
                    )
                if shot.subject.endswith(":eyes") and face in tracks:
                    facing = -tracks[face][j + start, :, 1]
                    penalty += (
                        1.3 * np.maximum(0.0, 0.94 - unit[..., 2, :] @ facing) ** 2
                    )
                ia, ie = np.unravel_index(np.argmin(penalty), penalty.shape)
                path[j, :2] = a + da[ia, 0], np.clip(e + de[0, ie], -76, 82)
            path[:, :2] = _smooth(path[:, :2], 1.8)
        # Align secondary silhouettes to read-offs from the reference. An
        # angular offset is preferred to a crop that loses the main subject.
        adjust = np.zeros((len(path), 2))
        active_marks = () if shot.pinned else observations
        for first, last, mark, x, y in active_marks:
            for j in np.flatnonzero((t >= first) & (t <= last)):
                a, e, r, h, mm, gx, gy = path[j]
                da = np.arange(-48, 49, 3)[:, None]
                de = np.arange(-18, 46, 3)[None, :]
                basis = _axes(a + da, np.clip(e + de, -75, 80), r)
                uv = _project(
                    basis,
                    tracks[mark][j + start] - p[j],
                    np.array([gx, gy]),
                    h,
                    h * mm / sensor,
                    aspect,
                )
                score = (
                    np.sum((uv - [x, y]) ** 2, axis=-1)
                    + (0.002 * da) ** 2
                    + (0.003 * de) ** 2
                )
                ia, ie = np.unravel_index(score.argmin(), score.shape)
                adjust[j] = da[ia, 0], de[0, ie]
        # A secondary mark near the camera can have two competing angular
        # solutions. Retain the photographed side on long takes. Ease the
        # framing out a little before letting an extreme limb cross the edge.
        span = np.ptp(path[:, :2], axis=0)
        freedom = np.clip(span * 0.75 + 3.0, (9.0, 8.0), (48.0, 45.0))
        correction = np.clip(_smooth(adjust, 1.15), -freedom, freedom)
        budget = np.clip(np.max(span) * 0.15, 1.8, 8.0)
        for j in range(1, len(path)):
            correction[j] = correction[j - 1] + np.clip(
                correction[j] - correction[j - 1], -budget, budget
            )
        path[:, :2] += _smooth(correction, 0.75)
        for first, last, mark, x, y in active_marks:
            slack = np.zeros((len(path), 2))
            for j in np.flatnonzero((t >= first) & (t <= last)):
                a, e, r, h, mm, gx, gy = path[j]
                delta = tracks[mark][j + start] - p[j]
                uv = _project(
                    _axes(a, e, r),
                    delta,
                    np.array([gx, gy]),
                    h,
                    h * mm / sensor,
                    aspect,
                )
                slack[j] = np.clip(np.clip(uv, 0.06, 0.94) - uv, -0.105, 0.105)
            shift = _smooth(slack, 1.65)
            path[:, 5:7] += shift
            path[:, 3] *= 1.0 + 0.68 * np.max(np.abs(shift), axis=1)
        kicks = []
        for j, (a, e, r, h, mm, gx, gy) in enumerate(path):
            i = j + start
            pivot = p[j]
            gate = np.array([gx, gy])
            basis = _axes(a, e, r)
            for k, hh in events.items():
                if not start <= k < stop or abs(k - i) > 6:
                    continue
                for h1 in hh:
                    if h1["striker"] != "floor":
                        continue
                    dst, _ = _impulse(tracks, h1, k, start, basis)
                    uv = _project(basis, dst - pivot, gate, h, mm * h / sensor, aspect)
                    gate[1] -= min(0.43, max(uv[1] - 0.89, 0)) * np.exp(
                        -0.055 * (k - i) ** 2
                    )
                    h *= 1 + min(0.25, max(uv[1] - 0.93, 0)) * np.exp(
                        -0.055 * (k - i) ** 2
                    )
            contacts = []
            for hit in events.get(i, []):
                point, travel = _impulse(tracks, hit, i, start, basis)
                pos = _project(basis, point - pivot, gate, h, mm * h / sensor, aspect)
                end = _project(
                    basis, point - pivot - travel, gate, h, mm * h / sensor, aspect
                )
                uv = (pos - end) * [aspect, 1.0]
                angle = np.arctan2(uv[1], uv[0])
                weight = float(hit["strength"])
                kicks.append((times[i], weight, angle))
                contacts.append((hit, point, angle))
            # A rapid compression, opposing travel and a single damped return.
            for frame, strength, theta in kicks:
                age = (times[i] - frame) / clock
                if age > 0.32:
                    continue
                pulse = strength * np.exp(-age * 15.0)
                swing = pulse * np.cos(age * 38.0)
                r += 1.4 * np.cos(theta) * swing
                h *= 1 - 0.048 * swing
                gate += (
                    pulse
                    * np.sin(age * 43.0)
                    * 0.031
                    * np.array([np.cos(theta) / aspect, np.sin(theta)])
                )
            basis = _axes(a, e, r)
            dist = h * mm / sensor
            aim = pivot + basis[:2].T @ ((0.5 - gate) * [h * aspect, -h])
            eye = aim + dist * basis[2]
            rows.append((int(i + 1), *eye, *aim, float(mm), np.deg2rad(r)))
            for hit, point, angle in contacts:
                u, v = _project(basis, point - pivot, gate, h, dist, aspect)
                projected.append(
                    dict(
                        frame=int(times[i]),
                        x=float(u),
                        y=float(v),
                        strength=float(hit["strength"]),
                        angle=float(angle),
                    )
                )
    return rows, projected, markers


def install(scene, solve):
    from .ensemble_orbit import orbit
    from .blender_motion import _linear

    rows, projected, markers = solve
    if scene.frame_start != 1 or scene.frame_end != len(rows):
        raise ValueError("Expected one camera key per pose")
    camera = orbit(scene, rows)
    data = camera.data
    data.sensor_fit = "VERTICAL"
    data.sensor_height = 24
    data.dof.aperture_fstop = 9.5
    data.dof.aperture_blades = 7
    for frame, name in markers:
        scene.timeline_markers.new(name, frame=frame)
    for ob in [camera, data]:
        _linear(ob.animation_data.action)
    return projected
