"""Transport a registered muscle atlas across matched skins, then solve motion relative to skinning."""

import json
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from .body_sections import transfer_frames
from .muscle_volume import section_response, muscle_envelope
from .layer_slip import layered_driver
from .soft_motion import smooth, mode_arrays
from .mh_core import read_core
from .worn_surface import normals

UPPER = (
    "pectoralis major",
    "deltoid",
    "trapezius",
    "serratus anterior",
    "latissimus dorsi",
    "biceps brachii",
    "triceps brachii",
    "sternocleidomastoid",
    "external abdominal oblique",
    "rectus abdominis",
)


LOWER = (
    "gluteus maximus",
    "gluteus medius",
    "adductor longus",
    "vastus lateralis",
    "vastus medialis",
    "rectus femoris",
    "biceps femoris",
    "semitendinosus",
    "gastrocnemius",
    "soleus",
    "tibialis anterior",
)


def leg_region(name, weights):
    """Keep hip, thigh and calf fields off adjacent surfaces and planted feet."""
    label = name.lower()
    if "gluteus" in label:
        keys = ("upperleg", "root", "pelvis")
    elif any(t in label for t in ("gastrocnemius", "soleus", "tibialis")):
        keys = ("lowerleg",)
    else:
        keys = ("upperleg",)
    return sum(w for k, w in weights.items() if k.startswith(keys))


def atlas_parts(folder, include=UPPER, *, kind_filter="muscle"):
    """Stream selected registered parts. Face indices in this archive are local to each part."""
    d = Path(folder)
    with np.load(d / "mapped.npz") as atlas:
        xyz, faces, white, weights = (
            atlas[k] for k in ("xyz", "faces", "white", "weights")
        )
    i = j = k = 0
    for name, kind, n, nf, keys, _ in json.loads(
        (d / "map.json").read_text(encoding="utf8")
    ):
        if kind == kind_filter and any(s in name.lower() for s in include):
            tri = faces[j : j + nf]
            tendon = white[j : j + nf].astype(bool)
            fraction = np.bincount(tri[tendon].ravel(), minlength=n) / np.maximum(
                1, np.bincount(tri.ravel(), minlength=n)
            )
            w = weights[k : k + n * len(keys)].reshape(n, -1).astype(float)
            yield name, xyz[i : i + n].astype(float), keys, w, fraction
        i += n
        j += nf
        k += n * len(keys)


def transplant(source, target, edges):
    """Blend local rigid offsets. Registration is intrinsic to the shared skin, in metres."""
    tree = cKDTree(source)
    frames = transfer_frames(source, target, edges)

    def apply(samples):
        dist, idx = tree.query(samples, k=min(16, len(source)))
        weight = 1 / (dist**2 + 0.01**2) ** 2
        weight /= weight.sum(1, keepdims=True)
        local = samples[:, None] - source[idx]
        predicted = target[idx] + np.einsum("vkij,vkj->vki", frames[idx], local)
        return np.einsum("vk,vkj->vj", weight, predicted)

    return apply


def pull_field(line, curves, skin, rotation):
    """Residual section motion after subtracting local rigid motion of the actual skin.
    Interpolate tendon travel along the belly so an attachment can pull across a joint.
    """
    a = line[-1] - line[0]
    if a @ a < 1e-12:
        raise ValueError("Coincident attachments")
    u = np.clip((skin[0] - line[0]) @ a / (a @ a), 0, 1)
    station = u * (len(line) - 1)
    low = np.minimum(station.astype(int), len(line) - 2)
    f = (station - low)[None, :, None]

    def blend(x):
        path = x[:, 0:1] + (x[:, -1:] - x[:, 0:1]) * u[None, :, None]
        return 0.65 * path + 0.35 * ((1 - f) * x[:, low] + f * x[:, low + 1])

    shift = blend(curves) - skin
    return np.einsum("tvij,tvi->tvj", rotation, shift) - (blend(line[None]) - skin[0])


def diffuse(values, edges, passes):
    i, j = np.concatenate((edges, edges[:, ::-1])).T
    n = values.shape[1]
    graph = sparse.csr_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    graph = graph + sparse.eye(n)
    graph = sparse.diags(1 / graph.sum(1).A1) @ graph
    x = values.transpose(1, 0, 2).reshape(n, -1)
    for _ in range(passes):
        x = 0.35 * x + 0.65 * (graph @ x)
    return x.reshape(n, -1, values.shape[2]).transpose(1, 0, 2)


def tension_modes(support, lines, edges):
    """Distribute positive axial strain across the connected surface; compress scalar fields."""
    fields = []
    tracks = []
    for name, field in support.items():
        rest, posed = lines[name]
        length = np.linalg.norm(np.diff(rest, axis=0), axis=-1).sum()
        if length < 1e-9:
            raise ValueError("Zero attachment length")
        strain = np.linalg.norm(np.diff(posed, axis=1), axis=-1).sum(1) / length - 1
        tracks.append(smooth(0.015, 0.30, strain))
        fields.append(field)
    # Average cover before normalizing. Integrate on surface connectivity only.
    cover = diffuse(np.array(fields)[:, :, None], edges, 10)[:, :, 0]
    cover[:, sum(support.values()) == 0] = 0
    cover /= np.maximum(0.22, cover.sum(0))
    tension = np.stack(tracks, axis=1) @ cover
    ev, u = np.linalg.eigh(tension @ tension.T)
    active = u[:, ev > max(ev[-1] * 1e-7, 1e-14)]
    return active.T @ tension, active.T


def solve_tissue(skin, edges, normal, sources, lines, *, fps, rank=16, travel=0.033):
    """Follow atlas sections in material space. Keep tangential drag and transverse expansion distinct."""
    if not np.isfinite(travel) or travel <= 0:
        raise ValueError("Invalid tissue travel")
    _, modes, support = muscle_envelope(
        skin[0], normal, edges, sources, radius=0.054, smoothing=4, return_support=True
    )
    if not support:
        raise ValueError("No superficial support on the registered carrier")
    total = sum(support.values())
    used = np.flatnonzero(total > 0)
    rev = np.full(len(total), -1)
    rev[used] = np.arange(len(used))
    e = rev[edges]
    e = e[(e >= 0).all(1)]
    rotations = np.array([transfer_frames(skin[0], pose, edges)[used] for pose in skin])
    drive = np.zeros((len(skin), len(used), 3))
    for name, field in support.items():
        idx = np.flatnonzero(field[used] > 0)
        ids = used[idx]
        residual = pull_field(*lines[name], skin[:, ids], rotations[:, idx])
        # Saturate travel near folds, before sharing support with adjacent muscles.
        residual /= np.sqrt(
            1 + (np.linalg.norm(residual, axis=2, keepdims=True) / travel) ** 2
        )
        drive[:, idx] += residual * field[ids, None]
    n = normal[used]
    pressure = (drive * n).sum(2, keepdims=True) * n
    drag = drive - pressure
    radial, weights = mode_arrays(modes, len(total))
    volume = (weights.T @ radial[:, used].reshape(len(modes), -1)).reshape(drive.shape)
    d = diffuse(drag + 0.22 * pressure + volume, e, 5)
    d *= smooth(0, 0.22, total[used])[None, :, None]
    # Bound differential motion over short edges with a time-independent local cap.
    # A fixed cap avoids flicker and respects the same limit between frames.
    i, j = e.T
    lengths = np.linalg.norm(skin[0, used[i]] - skin[0, used[j]], axis=1)
    peak = np.max(np.linalg.norm(d[:, i] - d[:, j], axis=2), axis=0)
    cap = np.ones(len(used))
    factor = np.minimum(1, 0.53 * lengths / np.maximum(1e-10, peak))
    np.minimum.at(cap, i, factor)
    np.minimum.at(cap, j, factor)
    d *= diffuse(cap[None, :, None] * np.ones(3), e, 4)[0]
    result, stats = layered_driver(d, used, normal, edges, fps=fps, rank=rank)
    stats.update(
        parts=len(modes),
        vertices=len(used),
        max_driver_mm=float(np.linalg.norm(d, axis=2).max() * 1000),
        max_radial_mm=float(np.linalg.norm(volume, axis=2).max() * 1000),
    )
    if not result:
        raise ValueError("No relative muscle motion in clip")
    return result, stats, tension_modes(support, lines, edges)


def reconstruct(
    motion,
    atlas,
    core,
    targets,
    output,
    *,
    include=UPPER,
    contacts=False,
    joints=False,
    excitation=None,
):
    """Read a tissue_rig sample and Z-Anatomy registration, return a bind-space motion cache."""
    with np.load(motion) as a:
        frames, skin, edges, tri, bones, mat, fps = (
            a[k]
            for k in ("frames", "skin", "edges", "tri", "names", "transforms", "fps")
        )
    skin = skin.astype(float)
    source, faces, _, weights = read_core(core, targets)
    src_edges = np.concatenate(
        [np.column_stack([face, np.roll(face, -1)]) for face in faces]
    )
    if source.shape != skin.shape[1:] or not np.array_equal(
        np.unique(np.sort(src_edges, 1), axis=0), np.unique(np.sort(edges, 1), axis=0)
    ):
        raise ValueError("Need a matching MakeHuman surface")
    if not (np.diff(frames) == 1).all():
        raise ValueError("Sample consecutive frames")
    fit = transplant(source, skin[0], edges)
    n = normals(skin[0], tri)
    arm = sum(v for k, v in weights.items() if k.startswith(("upperarm", "lowerarm")))
    trunk = sum(
        v
        for k, v in weights.items()
        if k.startswith(("spine", "neck", "shoulder", "clavicle", "breast"))
    )
    sources = {}
    lines = {}
    records = {}
    driven = set()
    for name, points, keys, w, tendon in atlas_parts(atlas, include):
        keys = attachment_keys(name, keys, bones)
        m = mat[:, [list(bones).index(key) for key in keys]]
        v = fit(points)
        radial, track, length, line, curve = section_response(
            v, w, m, return_lines=True
        )
        if excitation is not None:
            for tag, values in excitation.items():
                group, side_tag = tag.rsplit(".", 1)
                if (
                    name.lower().endswith("." + side_tag.lower())
                    and group.lower() in name.lower()
                ):
                    values = np.asarray(values, float)
                    if (
                        values.shape != track.shape
                        or not np.isfinite(values).all()
                        or np.any((values < 0) | (values > 1))
                    ):
                        raise ValueError("Invalid muscle excitation " + tag)
                    # Additional isometric response, with the reference pose left unchanged.
                    track = track + 0.065 * (values - values[0])
                    driven.add(tag)
        radial *= 1 - 0.9 * tendon[:, None]
        # Bone territories prevent transfer across the armpit and to the opposite arm.
        side = np.sign(points[:, 0].mean())
        mask = smooth(0, 0.035, source[:, 0] * side)
        if any(x in name.lower() for x in LOWER):
            mask *= leg_region(name, weights)
        elif "brachii" in name.lower():
            mask *= arm
        elif "deltoid" in name.lower():
            mask *= trunk + arm
        else:
            mask *= trunk
        sources[name] = v, radial, track, 0.0, np.clip(mask, 0, 1)
        lines[name] = line, curve
        records[name] = dict(
            rest_mm=float(length[0] * 1000),
            min_mm=float(length.min() * 1000),
            max_mm=float(length.max() * 1000),
            transverse=[float(track.min()), float(track.max())],
        )
    if excitation is not None and set(excitation) - driven:
        raise ValueError(f"Unknown muscle drives {set(excitation) - driven}")
    if contacts:
        from .tissue_contact import pack

        lines, packing = pack(lines, sources)
    result, stats, (fields, drive) = solve_tissue(
        skin, edges, n, sources, lines, fps=float(fps)
    )
    delta, tracks = mode_arrays(result, len(source))
    if excitation is not None:
        stats["driven_groups"] = sorted(driven)
    if contacts:
        stats["packing"] = packing
    if joints:
        from .tissue_contact import preserve

        delta, tracks, stats["joints"] = preserve(
            skin, tri, weights, n, edges, delta, tracks
        )
    scale = np.maximum(1e-9, np.max(abs(tracks), axis=1))
    np.savez_compressed(
        output,
        frames=frames,
        edges=edges,
        neutral=skin[0],
        delta=(delta * scale[:, None, None]).astype("f"),
        tracks=tracks / scale[:, None],
        tension=fields.astype("f"),
        drive=drive.astype("f"),
    )
    return dict(stats=stats, sections=records)


def attachment_keys(name, keys, palette):
    """Split the old shared shoulder transform only where the plate moves the attachment."""
    if not any(
        s in name.lower()
        for s in (
            "scapular",
            "acromial",
            "serratus anterior",
            "levator scapulae",
            "trapezius",
            "rhomboid",
            "long head of triceps",
            "biceps brachii",
        )
    ):
        return keys
    return [
        k.replace("shoulder01.", "scapula.")
        if k.startswith("shoulder01.")
        and k.replace("shoulder01.", "scapula.") in palette
        else k
        for k in keys
    ]
