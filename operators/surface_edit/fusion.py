"""Geometry proposals from co-registered evidence. No fixed semantic vocabulary."""

from dataclasses import dataclass
import numpy as np
from scipy import sparse as sp
from scipy.sparse.csgraph import dijkstra
from scipy.optimize import minimize
from .graph_fit import fit_graph
from .graph import _block
from .projection import project_camera
from .dense import consistent_flow
from .triangle_feedback import pixels


@dataclass
class Evidence:
    """Fixed-support first-order observations about the common input mesh."""

    matrix: sp.csr_matrix
    target: np.ndarray

    def __post_init__(self):
        self.matrix = sp.csr_matrix(self.matrix, dtype=float)
        self.matrix.eliminate_zeros()
        self.target = np.asarray(self.target, float)
        if (
            self.matrix.shape[0] != len(self.target)
            or self.matrix.shape[1] % 3
            or self.target.ndim != 1
            or not np.isfinite(self.matrix.data).all()
            or not np.isfinite(self.target).all()
            or not len(self.target)
        ):
            raise ValueError("invalid evidence block")

    @classmethod
    def stack(cls, parts):
        parts = list(parts)
        return cls(
            sp.vstack([b.matrix for b in parts]),
            np.concatenate([b.target for b in parts]),
        )


def _contrast(im):
    import cv2 as cv

    if im.dtype != np.uint8 or im.ndim != 2:
        raise ValueError("expected grayscale bytes")
    g = im.astype("f")

    def blur(x, s):
        return cv.GaussianBlur(x, (0, 0), s)

    a = blur(g, 1.25) - blur(g, 8.0)
    return a / np.sqrt(blur(a * a, 8.0) + 36.0)


def image_evidence(
    vertices, hits, source, reference, confidence, *, travel=14.0, stride=2, cycle=2.0
):
    """Use a matched native render, target and visible surface hits in one camera.

    The photometric row differentiates an interpolated surface attribute at
    fixed raster samples. Rebuild after rendering for new shading/visibility.
    """
    from .observations import geometry_signature

    p = np.asarray(vertices, float)
    w = np.broadcast_to(np.asarray(confidence, float), hits.shape)
    if (
        hits.geometry != geometry_signature(p)
        or hits.uv is not None
        or source.shape != hits.shape
        or reference.shape != hits.shape
        or not np.isfinite(w).all()
        or w.min() < 0
        or w.max() > 1
        or travel <= 0
        or not isinstance(stride, int)
        or stride < 1
    ):
        raise ValueError("mismatched image evidence")
    a, b = map(_contrast, (source, reference))

    def gray(v):
        return np.uint8(np.clip(122 + 52 * v, 0, 255))

    flow, cycle_w = consistent_flow(gray(a), gray(b), cycle=cycle, blur=1.0)
    mag = np.linalg.norm(flow, axis=2)
    strength = np.minimum(1, np.hypot(*np.gradient(a)) / 0.14)
    valid = w * cycle_w * strength * np.clip(1 - (mag / travel) ** 2, 0, 1)
    xy = hits.xy
    take = np.flatnonzero(
        (valid[xy[:, 1], xy[:, 0]] > 0.025) & (xy % stride == 0).all(1)
    )
    if not len(take):
        raise ValueError("no valid image evidence")
    tri = hits.ids[take]
    bary = hits.bary[take]
    xy = xy[take]
    at = tuple(xy.T[::-1])
    uv, _ = project_camera(p, hits.camera)
    # Interpolate material point in world space before projecting.
    _, jac = project_camera(np.einsum("ni,nij->nj", bary, p[tri]), hits.camera)
    gain = np.sqrt(valid[at])
    A = _block(
        tri, bary[:, :, None, None] * jac[:, None] * gain[:, None, None, None], len(p)
    )
    tracks = Evidence(A, (flow[at] * gain[:, None]).ravel())
    from scipy.ndimage import map_coordinates

    tex = map_coordinates(a, uv.T[::-1], order=1)
    value, grad = pixels(p, tri, hits.camera, xy, bary, tex)
    # Exclude silhouettes, subpixel grazing facets and unresolved texels.
    length = np.linalg.norm(grad, axis=(1, 2)) / np.maximum(
        np.linalg.norm(jac, axis=(1, 2)), 1e-9
    )
    usable = (abs(value - a[at]) < 0.35) & (length > 0.012) & (length < 0.85)
    if not usable.any():
        raise ValueError("no stable interior texture samples")
    # Current native render defines the zero point. Robustly suppress
    # discontinuities and shadow changes that do not follow the material.
    err = b[at] - a[at]
    weight = gain / np.hypot(1, err / 0.8)
    photo = Evidence(
        _block(tri[usable], (grad * weight[:, None, None])[usable, :, None, :], len(p)),
        (err * weight)[usable],
    )
    return tracks, photo


def label_evidence(vertices, hits, labels, target, groups, *, travel=14.0):
    """Distance-to-curve rows. Supply groups of interchangeable semantic labels."""
    import cv2 as cv
    from .observations import geometry_signature

    if (
        labels.shape != hits.shape
        or target.shape != hits.shape
        or travel <= 0
        or hits.geometry != geometry_signature(vertices)
        or hits.uv is not None
    ):
        raise ValueError("invalid semantic observations")
    xy = hits.xy
    rows = []
    for group in groups:

        def sdf(im):
            inside = np.isin(im, group).astype("uint8")
            return cv.distanceTransform(
                1 - inside, cv.DIST_L2, 5
            ) - cv.distanceTransform(inside, cv.DIST_L2, 5)

        source = sdf(labels)
        dest = sdf(target)
        edge = np.abs(source[xy[:, 1], xy[:, 0]]) <= 1
        target_field = cv.GaussianBlur(dest, (0, 0), 1.25)
        at = tuple(xy.T[::-1])
        keep = edge & (abs(dest[at]) < travel)
        i = np.flatnonzero(keep)
        if not len(i):
            continue
        tri = hits.ids[i]
        bary = hits.bary[i]
        _, jac = project_camera(
            np.einsum("ij,ijk->ik", bary, vertices[tri]), hits.camera
        )
        grad = np.stack(np.gradient(target_field)[::-1], 2)[at][i]
        err = (cv.GaussianBlur(source, (0, 0), 1.25) - target_field)[at][i]
        gain = 1 / np.hypot(1, err / (travel * 0.5))
        slope = np.einsum("ij,ijk->ik", grad, jac) * gain[:, None]
        J = _block(
            tri, (bary[:, :, None] * slope[:, None])[:, :, None, :], len(vertices)
        )
        rows.append(Evidence(J, err * gain))
    if not rows:
        raise ValueError("no matching label margins")
    return Evidence.stack(rows)


def section_evidence(vertices, network, *, width, limit):
    """Use local profile residuals, removing common signed depth bias."""
    from dataclasses import replace

    if min(width, limit) <= 0:
        raise ValueError("invalid section scale")
    s = network.sections
    delta = s.local_delta - s.profile(width)
    d = np.linalg.norm(delta, axis=1)
    delta *= np.minimum(1, limit / np.maximum(d, 1e-14))[:, None]
    return Evidence(
        *replace(s, local_delta=delta).system(vertices, vertices, width * 0.22, 1.0)
    )


def _project_descent(step, grad):
    """Project onto the intersection of the active first-order descent halfspaces."""
    norms = np.linalg.norm(grad, axis=1)
    live = norms > 1e-12
    g = grad[live] / norms[live, None]
    b = g @ step
    if not (b < 0).any():
        return step
    H = g @ g.T
    r = minimize(
        lambda a: (0.5 * a @ (H @ a) + b @ a, H @ a + b),
        np.zeros(len(g)),
        jac=True,
        bounds=[(0, None)] * len(g),
        method="L-BFGS-B",
        options={"gtol": 1e-12, "ftol": 1e-15},
    )
    return step + g.T @ r.x


class _Stage:
    def __init__(self, blocks, rest, mix, slack):
        self.blocks = blocks
        self.rest = rest
        self.mix = mix
        self.slack = slack
        self.trace = []

    def raw(self, q):
        delta = (q - self.rest).ravel()
        return [b.target - b.matrix @ delta for b in self.blocks.values()]

    def activity(self, q, index, level, graph):
        # Redistribute controls towards currently unresolved evidence. Propagate
        # only over connected edges, including both directions of the graph.
        heat = np.zeros(len(q))
        for block, r in zip(self.blocks.values(), self.raw(q)):
            h = np.asarray(abs(block.matrix).T @ abs(r)).reshape(-1, 3).sum(1)
            if np.any(h > 0):
                heat = np.maximum(heat, h / np.quantile(h[h > 0], 0.8))
        if not heat.any():
            return heat
        seeds = np.flatnonzero(heat >= (0.02 if index == 0 else 0.4))
        dist = dijkstra(
            graph,
            directed=False,
            indices=seeds,
            min_only=True,
            limit=2.4 * level.spacing,
        )
        t = np.clip(1 - dist / (2.4 * level.spacing), 0, 1)
        return t * t * (3 - 2 * t)

    def prepare(self, q, index, B):
        # Balance in the space of *movable* graph controls. Keep weights fixed
        # throughout line search to prevent improvement via changing units.
        A = [b.matrix @ B for b in self.blocks.values()]
        r = self.raw(q)
        g = np.array([a.T @ v for a, v in zip(A, r)])
        n = np.linalg.norm(g, axis=1)
        scale = np.array([sp.linalg.norm(a) for a in A])
        v = np.array([np.linalg.norm(x) for x in r])
        factor = self.mix / np.maximum(np.maximum(n, 0.0001 * scale * v), 1e-25)
        factor[scale == 0] = 0
        # Zero residuals still guard against regression without infinite stiffness.
        factor[n == 0] = 0
        factor *= B.shape[1] / max(float(factor @ (scale**2)), 1.0e-25)
        self.w = np.sqrt(factor)
        self.J = sp.vstack(
            [b.matrix * a for b, a in zip(self.blocks.values(), self.w)], format="csr"
        )
        self.control = A
        self.start = v
        unit = g / np.maximum(n[:, None], 1.0e-16)
        self.trace.append(
            dict(
                level=index,
                names=list(self.blocks),
                initial=v.tolist(),
                raw_gradient=n.tolist(),
                effective_gradient=(factor * n).tolist(),
                cosine=(unit @ unit.T).tolist(),
                accepted=v.tolist(),
                rejected=0,
            )
        )

    def __call__(self, q, index):
        return self.J, np.concatenate([a * v for a, v in zip(self.w, self.raw(q))])

    def project(self, q, x):
        return _project_descent(
            x, np.array([a.T @ v for a, v in zip(self.control, self.raw(q))])
        )

    def accept(self, trial):
        loss = np.array([np.linalg.norm(v) for v in self.raw(trial)])
        info = self.trace[-1]
        if np.any(loss > self.start * (1 + self.slack) + 1.0e-10):
            info["rejected"] += 1
            return False
        info["accepted"] = loss.tolist()
        return True


def fit_evidence(
    vertices,
    faces,
    blocks,
    levels,
    *,
    mobility=None,
    priorities=None,
    slack=0.0,
    guard=None,
):
    """Fit same-topology multiscale XYZ graphs with independently protected evidence."""
    p = np.asarray(vertices, float)
    if not blocks or any(b.matrix.shape[1] != p.size for b in blocks.values()):
        raise ValueError("expected matching evidence")
    mix = np.array([(priorities or {}).get(k, 1.0) for k in blocks], float)
    if (
        not np.isfinite(mix).all()
        or np.any(mix <= 0)
        or not np.isfinite(slack)
        or slack < 0
        or set(priorities or {}) - set(blocks)
    ):
        raise ValueError("invalid priorities")
    stage = _Stage(blocks, p, mix, slack)
    fit = fit_graph(
        p,
        faces,
        stage,
        levels,
        mobility=mobility,
        guard={"isolate": True, **(guard or {})},
        refinement=stage.activity,
        objective=stage,
    )
    fit["balance"] = stage.trace
    return fit


@dataclass
class RegisteredView:
    """One calibrated native render, its matching reference and reliable surface pixels."""

    hits: object
    source: np.ndarray
    reference: np.ndarray
    confidence: np.ndarray
    masks: dict
    labels: tuple | None = None


def fit_registered_views(
    vertices,
    faces,
    views,
    levels,
    render,
    *,
    mobility=None,
    networks=(),
    width=None,
    limit=None,
    extra=None,
    priorities=None,
    guard=None,
    max_increase=0.025,
    min_gain=0.001,
):
    """Build one common solve and select its stage with actual re-renders.

    render(positions) returns {view_name: grayscale_uint8}. Use the same rig,
    seed, resolution and sample count as RegisteredView.source. A subsequent
    round must rebuild hits, sources, labels and networks on the selected mesh.
    The renderer owns attachments, material setup and visibility changes.
    """
    from .render_gate import rendered_errors, choose_render

    p = np.asarray(vertices, float)
    families = {}

    def append(name, block):
        families.setdefault(name, []).append(block)

    if not views:
        raise ValueError("empty camera set")
    for key, view in views.items():
        flow, photo = image_evidence(
            p, view.hits, view.source, view.reference, view.confidence
        )
        append("flow/" + key, flow)
        append("contrast/" + key, photo)
        if view.labels is not None:
            from dataclasses import replace

            h = view.hits
            active = np.broadcast_to(view.confidence, h.shape)[tuple(h.xy.T[::-1])] > 0
            subset = replace(h, xy=h.xy[active], ids=h.ids[active], bary=h.bary[active])
            append("labels/" + key, label_evidence(p, subset, *view.labels))
    for net in networks:
        net.sections.validate(p, faces)
        if width is None or limit is None:
            raise ValueError("missing section scales")
        append("sections", section_evidence(p, net, width=width, limit=limit))
    blocks = {k: Evidence.stack(v) for k, v in families.items()}
    if set(extra or {}) & set(blocks):
        raise ValueError("duplicate evidence")
    blocks.update(extra or {})
    result = fit_evidence(
        p, faces, blocks, levels, mobility=mobility, priorities=priorities, guard=guard
    )

    def score(images):
        if views.keys() != images.keys():
            raise ValueError("render camera mismatch")
        return {
            k: rendered_errors(v.reference, images[k], v.masks)
            for k, v in views.items()
        }

    scores = {"rest": score({k: v.source for k, v in views.items()})}
    proposals = {"rest": p}
    for i, q in enumerate(result["stages"]):
        key = "stage" + str(i)
        scores[key] = score(render(q.copy()))
        proposals[key] = q
    winner, detail = choose_render(scores, max_increase=max_increase, min_gain=min_gain)
    result.update(
        positions=proposals[winner].copy(),
        selected=winner,
        render_errors=scores,
        selection=detail,
    )
    return result
