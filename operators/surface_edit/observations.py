"""Named, overlapping surface observations with no fixed class vocabulary."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from .triangle_feedback import raster


def read_passes(directory, view, names, *, box=None):
    """Read selected passes from a Blender multi-part or single-part EXR.

    A box is (x0,y0,x1,y1) in pixels with the upper bounds excluded.
    Return camera coordinates local to the crop. RGB is scene-linear.
    """
    import OpenEXR

    root = Path(directory)
    info = json.loads((root / "layers.json").read_text(encoding="utf8"))
    meta = info["views"][view]
    w, h = info["size"]
    x, y, x1, y1 = (0, 0, w, h) if box is None else box
    if not (0 <= x < x1 <= w and 0 <= y < y1 <= h):
        raise ValueError("invalid observation box")
    camera = np.array(meta["camera"], float)
    camera[:2] -= np.array([[x], [y]]) * camera[2]
    result = dict(camera=camera, objects=info["objects"], materials=info["materials"])
    aliases = {
        "Depth": "Z",
        "Object Index": "X",
        "Material Index": "X",
        "Normal": "XYZ",
        "Position": "XYZ",
    }
    legacy = {
        "Object Index": "IndexOB",
        "Material Index": "IndexMA",
        "Diffuse Color": "DiffCol",
        "Diffuse Direct": "DiffDir",
        "Diffuse Indirect": "DiffInd",
        "Glossy Color": "GlossCol",
        "Glossy Direct": "GlossDir",
        "Glossy Indirect": "GlossInd",
        "Ambient Occlusion": "AO",
    }
    with OpenEXR.File(str(root / meta["file"]), separate_channels=True) as f:
        channels = {k: v.pixels for part in f.parts for k, v in part.channels.items()}
        for key in names:
            prefix = info["layer"] + "." + key + "."
            if not any(k.startswith(prefix) for k in channels):
                prefix = info["layer"] + "." + legacy.get(key, key) + "."
            planes = [channels[prefix + c][y:y1, x:x1] for c in aliases.get(key, "RGB")]
            result[key] = (
                np.stack(planes, axis=-1) if len(planes) > 1 else planes[0].copy()
            )
    return result


def summarize(layers, region, *, limit=6):
    """JSON-safe object coverage and robust pass statistics on a pixel selection."""
    if not isinstance(limit, int) or limit < 1:
        raise ValueError("invalid summary size")
    index = layers["Object Index"]
    mask = np.asarray(region)
    if mask.shape != index.shape or mask.dtype.kind != "b":
        raise ValueError("expected boolean pixel selection")
    keys, counts = np.unique(index[mask], return_counts=True)
    names = {i: name for name, i in layers["objects"].items()}
    visible = mask & (index > 0)
    result = dict(
        pixels=int(mask.sum()), foreground=int(visible.sum()), objects={}, passes={}
    )
    for i in np.argsort(-counts)[:limit]:
        name = names.get(int(keys[i]), "<background>" if not keys[i] else "<unknown>")
        result["objects"][name] = int(counts[i])
    for name, plane in layers.items():
        if name in ("camera", "objects", "materials", "Object Index", "Material Index"):
            continue
        samples = plane[visible]
        if samples.size and np.isfinite(samples).all():
            result["passes"][name] = (
                np.percentile(samples, [10, 50, 90], axis=0).round(6).tolist()
            )
    return result


def mark(shape, vertices, *, kind="curve", radius=2.0, feather=0.0, guide=None, snap=0):
    """Soft point, open stroke, or polygon. Optional narrow-band edge snapping."""
    import cv2
    from scipy.ndimage import distance_transform_edt, gaussian_filter

    v = np.asarray(vertices, float)
    minimum = {"point": 1, "curve": 2, "polygon": 3}
    if (
        kind not in minimum
        or v.ndim != 2
        or v.shape[1] != 2
        or len(v) < minimum[kind]
        or (kind == "point" and len(v) != 1)
        or not np.isfinite(v).all()
        or not np.isfinite([radius, feather, snap]).all()
        or min(radius, feather, snap) < 0
    ):
        raise ValueError("invalid region prompt")
    mask = np.zeros(shape, np.uint8)
    if mask.ndim != 2:
        raise ValueError("expected image height and width")
    poly = np.rint(16 * v).astype(np.int32)
    if kind == "polygon":
        cv2.fillPoly(mask, [poly], 1, shift=4)
    else:
        cv2.polylines(
            mask,
            [poly if len(poly) > 1 else np.repeat(poly, 2, axis=0)],
            False,
            1,
            1,
            shift=4,
        )
    if not mask.any():
        return mask.astype(float)
    if mask.all():
        return np.ones(shape)
    dist = distance_transform_edt(mask) - distance_transform_edt(1 - mask)
    dist -= 0.5 * np.sign(dist)
    if kind != "polygon":
        dist += radius - 0.5
    if snap:
        image = np.asarray(guide, float)
        if image.shape != mask.shape or not np.isfinite(image).all():
            raise ValueError("expected one registered grayscale guide")
        # Extend trusted foreground/background into the uncertain band.
        # A high contrast boundary slows propagation across the edge.
        from scipy.ndimage import gaussian_gradient_magnitude
        from scipy.sparse import diags, coo_matrix
        from scipy.sparse.linalg import spsolve

        g = gaussian_gradient_magnitude(image, 1.0)
        free = abs(dist) < snap
        if (
            free.any()
            and (dist >= snap).any()
            and (dist <= -snap).any()
            and g.max() > 0
        ):
            ids = np.arange(mask.size).reshape(mask.shape)
            i = np.r_[ids[:-1].ravel(), ids[:, :-1].ravel()]
            j = np.r_[ids[1:].ravel(), ids[:, 1:].ravel()]
            edge = np.abs(
                gaussian_filter(image, 0.6).ravel()[i]
                - gaussian_filter(image, 0.6).ravel()[j]
            )
            conduct = np.exp(-12 * (edge / max(g.max(), 1e-12)) ** 2) + 1e-5
            A = coo_matrix((conduct, (i, j)), shape=(mask.size,) * 2).tocsr()
            A = A + A.T
            L = diags(np.asarray(A.sum(1)).ravel()) - A
            sel = free.ravel()
            fixed = (dist >= snap).ravel().astype(float)
            fixed[sel] = spsolve(L[sel][:, sel], -(L @ fixed)[sel])
            return np.clip(fixed.reshape(mask.shape), 0, 1)
    if feather:
        return np.clip(0.5 + dist / feather, 0, 1)
    return (dist >= 0).astype(float)


def _unit(values, shape):
    x = np.broadcast_to(np.asarray(values, float), shape)
    if not np.isfinite(x).all() or (x < 0).any() or (x > 1).any():
        raise ValueError("expected finite weights in [0,1]")
    return x


def match_pixels(
    hits,
    source,
    target,
    *,
    source_region,
    target_region,
    radius=8,
    cycle=1.0,
    initial=None,
):
    """Track local texture between registered uint8 grayscale images.

    Reject low-texture, out-of-region and non-reciprocal matches. Use
    comparable light/material passes. Does not infer occluded targets.
    """
    import cv2
    from scipy.ndimage import map_coordinates

    a, b = map(np.asarray, (source, target))
    if (
        any(v.shape != hits.shape or v.dtype != np.uint8 for v in (a, b))
        or not isinstance(radius, int)
        or radius < 2
        or not np.isfinite(cycle)
        or cycle <= 0
    ):
        raise ValueError(
            "expected registered uint8 images and positive search controls"
        )
    allowed = _unit(source_region, hits.shape)
    goal = _unit(target_region, hits.shape)
    x, y = hits.xy.T
    seeds = np.unique(hits.xy[allowed[y, x] > 0], axis=0).astype("f")
    coords = np.full(hits.shape + (2,), np.nan)
    confidence = np.zeros(hits.shape)
    if not len(seeds):
        return hits, coords, confidence
    x, y = seeds.astype(int).T
    prediction = seeds.copy()
    if initial is not None:
        prediction = np.asarray(initial, dtype="f")[y, x]
        if prediction.shape != seeds.shape or not np.isfinite(prediction).all():
            raise ValueError("expected finite target seed coordinates")
    opts = dict(
        winSize=(2 * radius + 1,) * 2, maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW
    )
    predicted, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, seeds, prediction.copy(), **opts)
    reverse, back, _ = cv2.calcOpticalFlowPyrLK(b, a, predicted, seeds.copy(), **opts)
    error = np.linalg.norm(reverse - seeds, axis=1)
    other = map_coordinates(
        goal, predicted[:, ::-1].T, order=1, mode="constant", cval=0.0
    )
    keep = (
        ok.ravel().astype(bool)
        & back.ravel().astype(bool)
        & (error < cycle)
        & (np.linalg.norm(predicted - prediction, axis=1) <= radius)
        & (other > 0)
    )
    coords[y[keep], x[keep]] = predicted[keep]
    confidence[y[keep], x[keep]] = (allowed[y, x] * other * (1.0 - error / cycle))[keep]
    return hits, coords, confidence


def topology(count, faces):
    f = np.asarray(faces)
    if (
        f.ndim != 2
        or f.shape[1] != 3
        or f.dtype.kind not in "iu"
        or not f.size
        or f.min() < 0
        or f.max() >= count
    ):
        raise ValueError("invalid indexed triangles")
    return hashlib.sha256(
        np.asarray([count], "<i8").tobytes() + np.asarray(f, "<i8").tobytes()
    ).hexdigest()


def geometry_signature(points):
    # Projection alone cannot detect motion along the viewing ray.
    return hashlib.sha256(np.ascontiguousarray(points, dtype="<f8")).digest()


@dataclass
class Hits:
    camera: np.ndarray
    shape: tuple
    xy: np.ndarray
    ids: np.ndarray
    bary: np.ndarray
    topology: str
    geometry: bytes
    uv: np.ndarray | None = None

    def project(self, field, *, missing=np.nan):
        """Project a bound scalar field. Missing pixels are unknown."""
        image = np.full(self.shape, missing, float)
        x, y = self.xy.T
        values = (np.asarray(field)[self.ids] * self.bary).sum(1)
        if self.uv is None:
            image[y, x] = values
        else:
            key = y * self.shape[1] + x
            image[y, x] = np.bincount(key, values)[key] / np.bincount(key)[key]
        return image

    def correspondences(self, target, *, confidence=1.0):
        """Absolute target pixels per source pixel. Zero weight means no match."""
        xy = np.asarray(target, float)
        if xy.shape != self.shape + (2,):
            raise ValueError("expected HxWx2 correspondence map")
        x, y = self.xy.T
        weight = _unit(confidence, self.shape)
        w = weight[y, x]
        target_uv = xy[y, x]
        if self.uv is not None:
            # Interpolate flow instead of rounding vertex positions. Reject
            # footprints straddling absent or occluded matches.
            from scipy.ndimage import map_coordinates

            def sample(field):
                return map_coordinates(field, self.uv.T[::-1], order=1, mode="nearest")

            valid = np.isfinite(xy).all(2) & (weight > 0)
            w = sample(weight) * (sample(valid.astype(float)) > 1 - 1e-8)
            grid = np.indices(self.shape)[::-1].transpose(1, 2, 0)
            flow = np.where(valid[:, :, None], xy - grid, 0.0)
            target_uv = self.uv + np.column_stack(
                [sample(channel) for channel in flow.transpose(2, 0, 1)]
            )
        keep = (w > 0) & np.isfinite(target_uv).all(1)
        return (self.camera, self.ids[keep], self.bary[keep], target_uv[keep], w[keep])


def observe_vertices(vertices, faces, layers, *, visible, tolerance):
    """Subpixel samples in EXR world coordinates for high-density surfaces.

    Require a visible bilinear footprint. Compare depth using the interpolated
    XYZ position and a tolerance in the mesh's scene units.
    """
    from scipy.ndimage import map_coordinates
    from .projection import project_camera

    p = np.asarray(vertices, float)
    camera = np.asarray(layers["camera"], float)
    pos = np.asarray(layers["Position"], float)
    vis = np.asarray(visible)
    if (
        vis.dtype.kind != "b"
        or vis.ndim != 2
        or pos.shape != vis.shape + (3,)
        or not np.isfinite(tolerance)
        or tolerance <= 0
    ):
        raise ValueError(
            "expected registered visibility and XYZ, positive scene tolerance"
        )
    uv, _ = project_camera(p, camera)
    ids = np.flatnonzero(
        map_coordinates(
            vis.astype(float), uv.T[::-1], order=1, mode="constant", cval=0.0
        )
        > 1 - 1e-8
    )
    observed = np.stack(
        [map_coordinates(c, uv[ids].T[::-1], order=1) for c in pos.transpose(2, 0, 1)],
        axis=1,
    )
    ids = ids[np.linalg.norm(observed - p[ids], axis=1) <= tolerance]
    return Hits(
        camera.copy(),
        vis.shape,
        np.rint(uv[ids]).astype(int),
        ids[:, None],
        np.ones((len(ids), 1)),
        topology(len(p), faces),
        geometry_signature(p),
        uv[ids],
    )


def observe(vertices, faces, camera, shape, *, visible=True, stride=1, front_sign=None):
    """Depth-test the mesh, then veto other objects/occluders from the scene."""
    p, f, m = np.asarray(vertices, float), np.asarray(faces), np.asarray(camera, float)
    signature = topology(len(p), f)
    visible = np.asarray(visible)
    if (
        visible.dtype.kind != "b"
        or front_sign not in (None, -1, 1)
        or len(shape) != 2
        or min(shape) < 1
        or not isinstance(stride, int)
        or stride < 1
    ):
        raise ValueError("expected boolean visibility, image grid and signed winding")
    xy, idx, bary = raster(p, f, m, shape, stride)
    x, y = xy.T
    keep = np.broadcast_to(visible, shape)[y, x]
    if front_sign is not None:
        from .projection import project_camera

        a, b, c = project_camera(p, m)[0][f[idx]].transpose(1, 0, 2)
        u, v = b - a, c - a
        keep &= front_sign * (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) > 0
    b = np.maximum(bary[keep], 0.0)
    return Hits(
        m.copy(),
        tuple(shape),
        xy[keep],
        f[idx[keep]],
        b / b.sum(1, keepdims=True),
        signature,
        geometry_signature(p),
    )


class Regions:
    """Stable names with independent soft memberships. Parentage is metadata."""

    def __init__(self, count, faces):
        self.count = count
        self.topology = topology(count, faces)
        self.entries = {}

    def define(self, key, *, parent=None):
        if (
            not isinstance(key, str)
            or not key.strip()
            or key in self.entries
            or (parent is not None and parent not in self.entries)
        ):
            raise ValueError("expected new nonempty region and known parent")
        self.entries[key] = dict(parent=parent, views={})

    def record(self, key, view, hits, mask, *, confidence=1.0):
        """Replace one view's vote, including explicit absence. No duplicate votes."""
        if hits.topology != self.topology or not isinstance(view, str) or not view:
            raise ValueError("expected matching topology and named view")
        x, y = hits.xy.T
        w = _unit(confidence, hits.shape)[y, x]
        m = _unit(mask, hits.shape)[y, x]

        def scatter(s):
            return np.bincount(
                hits.ids.ravel(),
                weights=(hits.bary * s[:, None]).ravel(),
                minlength=self.count,
            )

        coverage = np.maximum(scatter(np.ones(len(x))), 1.0e-12)
        self.entries[key]["views"][view] = np.array(
            [scatter(w * m) / coverage, scatter(w) / coverage], dtype=np.float32
        )

    def field(self, key):
        votes = list(self.entries[key]["views"].values())
        if not votes:
            raise ValueError("unobserved region")
        numerator, support = np.sum(votes, axis=0, dtype=float)
        value = np.divide(
            numerator, support, out=np.zeros_like(support), where=support > 0
        )
        return dict(
            value=value.clip(0, 1),
            support=support,
            views=sum((v[1] > 0).astype(int) for v in votes),
        )

    def summary(self, key):
        f = self.field(key)
        active = f["value"] >= 0.5
        return dict(
            name=key,
            parent=self.entries[key]["parent"],
            vertices=int(active.sum()),
            multiview=int((active & (f["views"] >= 2)).sum()),
            unknown=int((f["support"] == 0).sum()),
        )

    def save(self, path):
        meta, arrays = [], {}
        for key, entry in self.entries.items():
            meta.append([key, entry["parent"], list(entry["views"])])
            for vote in entry["views"].values():
                arrays[str(len(arrays))] = vote
        np.savez_compressed(path, metadata=json.dumps([self.topology, meta]), **arrays)

    @classmethod
    def load(cls, path, count, faces):
        obj = cls(count, faces)
        with np.load(path, allow_pickle=False) as a:
            signature, meta = json.loads(str(a["metadata"]))
            if signature != obj.topology:
                raise ValueError("topology changed, rebind observations")
            k = 0
            for key, parent, names in meta:
                obj.define(key, parent=parent)
                for view in names:
                    vote = a[str(k)]
                    if (
                        vote.shape != (2, count)
                        or not np.isfinite(vote).all()
                        or (vote < 0).any()
                        or (vote[0] > vote[1]).any()
                        or (vote[1] > 1).any()
                    ):
                        raise ValueError("invalid votes")
                    obj.entries[key]["views"][view] = vote
                    k += 1
        return obj
