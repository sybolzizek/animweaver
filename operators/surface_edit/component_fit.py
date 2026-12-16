"""Bounded multiview fitting of a deformable region and a co-moving optical assembly."""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares
from .optical_warp import warp_optics
from .projection import project_camera
from .patch_frames import shell_rows
from .quality import inspect_surface


@dataclass
class OpticalAssembly:
    """World-space shell, pupil and limbus markers. Axis points out of the eye.

    All distances in mesh units. Controls: center delta (3), tangent rotations
    in radians (2), fractional globe scale and fractional optical-zone scale.
    """

    center: np.ndarray
    axis: np.ndarray
    shell: np.ndarray
    markers: np.ndarray
    contact: np.ndarray
    limits: np.ndarray
    radius: float
    clearance: float
    softness: float

    def __post_init__(self):
        for name in ("center", "axis", "shell", "markers", "limits"):
            v = np.asarray(getattr(self, name), float)
            if not np.isfinite(v).all():
                raise ValueError("nonfinite assembly")
            setattr(self, name, v)
        self.contact = np.asarray(self.contact)
        if (
            self.center.shape != (3,)
            or self.axis.shape != (3,)
            or np.linalg.norm(self.axis) < 1e-9
            or self.contact.ndim != 1
            or self.contact.dtype.kind not in "iu"
            or not self.contact.size
            or any(
                v.ndim != 2 or v.shape[1] != 3 or not len(v)
                for v in (self.shell, self.markers)
            )
            or self.limits.shape != (7,)
            or np.any(self.limits <= 0)
            or self.limits[5] >= 1
            or self.limits[6] > 0.25
            or not np.isfinite([self.radius, self.clearance, self.softness]).all()
            or min(self.radius, self.softness) <= 0
            or self.clearance < 0
        ):
            raise ValueError("invalid optical assembly")
        self.axis = self.axis / np.linalg.norm(self.axis)

    def transform(self, points, controls):
        c = np.asarray(controls, float)
        if (
            c.shape != (7,)
            or not np.isfinite(c).all()
            or np.any(abs(c) > self.limits + 1e-9)
        ):
            raise ValueError("optical controls out of bounds")
        return warp_optics(points, self.center, self.axis, self.radius, c)

    def gaps(self, skin, controls):
        # Same signed, radial shell test as the original contact solver.
        q = skin[self.contact]
        return shell_rows(
            q,
            np.empty((len(q), 3, 0)),
            self.transform(self.shell, controls),
            self.center + controls[:3],
            np.empty((3, 0)),
            np.empty(0),
            self.clearance,
            neighbors=min(6, max(1, len(self.shell) - 1)),
        )[1]


def compose_patches(rest, faces, patches, **quality):
    """Compose rest-relative offsets, including overlapping fixed rims, then check the full mesh."""
    p = np.asarray(rest, float)
    q = p.copy()
    for indices, positions in patches:
        idx = np.asarray(indices)
        if (
            idx.ndim != 1
            or idx.dtype.kind not in "iu"
            or np.any(idx < 0)
            or np.any(idx >= len(p))
            or len(np.unique(idx)) != len(idx)
            or np.shape(positions) != (len(idx), 3)
        ):
            raise ValueError("invalid patch")
        q[idx] += positions - p[idx]
    return q, inspect_surface(p, q, faces, **quality)


def coverage_report(rest, result, editable, observed, regions, *, rejections=None):
    """Unique vertex counts. Rejections are diagnostic masks and can overlap."""
    p, q = map(lambda v: np.asarray(v, float), (rest, result))
    if (
        p.shape != q.shape
        or p.ndim != 2
        or p.shape[1] != 3
        or not np.isfinite([p, q]).all()
    ):
        raise ValueError("invalid surfaces")

    def mask(v):
        a = np.asarray(v)
        if a.dtype.kind != "b" or a.shape != (len(p),):
            raise ValueError("expected vertex mask")
        return a

    edit, seen = map(mask, (editable, observed))
    moved = np.linalg.norm(q - p, axis=1)
    report = {}
    for name, region in regions.items():
        m = mask(region)
        report[name] = dict(
            vertices=int(m.sum()),
            editable=int(sum(m & edit)),
            observed=int(sum(m & seen)),
            observed_locked=int(sum(m & seen & ~edit)),
            changed=int(sum(m & (moved > 1e-9))),
            rejected={k: int(sum(m & mask(v))) for k, v in (rejections or {}).items()},
            displacement_p50_p95_max=np.percentile(moved[m], [50, 95, 100]).tolist()
            if m.any()
            else [],
        )
    return report


def fit_components(
    vertices,
    faces,
    modes,
    limits,
    observations,
    *,
    assembly=None,
    prior=0.35,
    extra=None,
    coupled=None,
    reference=None,
    regions=None,
    rejections=None,
    quality=None,
    max_evaluations=45,
):
    """Joint TRF solve. Input is a local triangle mesh including its fixed rim.

    Each observation is (camera, 'skin' or 'optics', indices, xy, precision).
    Precision multiplies pixel residuals and may be scalar or Nx2 (zero
    disables an axis). extra(skin) returns additional whitened residuals.
    coupled(skin, optical, gaps) can add signed separation goals for contact
    samples. Accepted states use the same fraction of the step for all parts.
    """
    p, D, limits = map(lambda a: np.asarray(a, float), (vertices, modes, limits))
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or D.shape != (*p.shape, len(limits))
        or limits.ndim != 1
        or not len(limits)
        or not np.isfinite(D).all()
        or not np.isfinite(p).all()
        or not np.isfinite(limits).all()
        or np.any(limits <= 0)
        or prior < 0
    ):
        raise ValueError("invalid deformation modes or bounds")
    n = len(limits)
    seen = np.zeros(len(p), bool)
    if coupled is not None and assembly is None:
        raise ValueError("coupled constraints require an optical assembly")
    if assembly is not None:
        if np.any(assembly.contact < 0) or np.any(assembly.contact >= len(p)):
            raise ValueError("invalid contact indices")
        limits = np.r_[limits, assembly.limits]
        initial = assembly.gaps(p, np.zeros(7))
    obs = []
    for cam, part, ids, goal, prec in observations:
        ids = np.asarray(ids)
        if part not in ("skin", "optics") or (part == "optics" and assembly is None):
            raise ValueError("unknown component")
        count = len(p) if part == "skin" else len(assembly.markers)
        w = np.broadcast_to(np.asarray(prec, float), (len(ids), 2))
        goal = np.asarray(goal, float)
        if (
            ids.dtype.kind not in "iu"
            or ids.ndim != 1
            or np.any(ids < 0)
            or np.any(ids >= count)
            or goal.shape != w.shape
            or not np.isfinite([w, goal]).all()
            or (w < 0).any()
        ):
            raise ValueError("invalid correspondences")
        if part == "skin":
            seen[ids[w.any(1)]] = True
        obs.append((cam, part, ids, goal, w))
    if not any(w.any() for *_, w in obs):
        raise ValueError("no active observations")

    def state(x):
        t = limits * x
        return p + D @ t[:n], t[n:]

    def residual(x):
        skin, c = state(x)
        parts = {"skin": skin}
        rows = [prior * x]
        if assembly is not None:
            parts["optics"] = assembly.transform(assembly.markers, c)
            gap = assembly.gaps(skin, c)
            if coupled is not None:
                rows.append(np.ravel(coupled(skin, c, gap)))
            # Don't inherit a requirement to fix remote source intersections.
            rows.append(np.minimum(gap - initial.clip(max=0), 0) / assembly.softness)
            rows.append(
                0.23
                * (gap - initial)
                * np.exp(-abs(initial) / (4 * assembly.softness))
                / assembly.softness
            )
        for cam, part, ids, goal, w in obs:
            rows.append(((project_camera(parts[part][ids], cam)[0] - goal) * w).ravel())
        if extra is not None:
            rows.append(np.ravel(extra(skin)))
        return np.concatenate(rows)

    zero = np.zeros(len(limits))
    fit = least_squares(
        residual,
        zero,
        bounds=(-1.0, 1.0),
        method="trf",
        loss="soft_l1",
        ftol=1e-6,
        max_nfev=max_evaluations,
    )

    def cost(x):
        return float(np.sum(np.hypot(1, residual(x)) - 1))

    start = cost(zero)
    attempts = []
    for t in [2.0**-i for i in range(12)] + [0.0]:
        x = t * fit.x
        q, c = state(x)
        check = inspect_surface(p, q, faces, strict=False, **(quality or {}))
        score = cost(x)
        reasons = [k for k, v in check.items() if k.startswith("bad_") and v]
        if reference is not None and not inspect_surface(reference,q,faces,strict=False)['within_bounds']:
            reasons.append('cumulative geometry')
        if score > start:
            reasons.append("loss")
        if assembly is not None:
            g = assembly.gaps(q, c)
            if np.min(g - initial.clip(max=0)) < -2 * assembly.softness:
                reasons.append("contact")
        attempts.append(dict(fraction=t, cost=score, reasons=reasons))
        if not reasons:
            break
    if reasons:
        raise ValueError("source outside quality bounds")
    info = dict(
        loss_before=start,
        loss_after=score,
        attempts=attempts,
        evaluations=fit.nfev,
        solver_status=fit.status,
        bound_indices=np.flatnonzero(abs(x) > 0.999).tolist(),
        quality=check,
        coverage=coverage_report(
            p,
            q,
            D.any((1, 2)),
            seen,
            regions or {"all": np.ones(len(p), bool)},
            rejections=rejections,
        ),
    )
    if assembly is not None:
        info["shell"] = dict(
            samples=len(g),
            min_gap_before=float(initial.min()),
            min_gap_after=float(g.min()),
            worst_new_penetration=float(max(0, -np.min(g - initial.clip(max=0)))),
        )
    return dict(positions=q, controls=x[:n] * limits[:n], optical=c, report=info)
