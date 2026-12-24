"""Simultaneous marker, direction, balance and joint constraints. Armature rest axes."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Goal:
    bone: str
    rest: object
    target: object
    weight: object = 1.0
    direction: bool = False


@dataclass(frozen=True)
class Coupling:
    """Soft constraint rotation[child] = mapping @ rotation[source] in rest axes."""

    child: str
    source: str
    mapping: object = 1.0
    weight: float = 0.1


def coordinate(chain, shares=None, weight=0.1):
    """Softly partition turning across a serial chain, e.g. thorax or neck."""
    shares = np.ones(len(chain)) if shares is None else np.asarray(shares, float)
    if (
        shares.shape != (len(chain),)
        or not np.isfinite(shares).all()
        or (shares <= 0).any()
    ):
        raise ValueError("Invalid rotation shares")
    return [
        Coupling(b, a, v, weight)
        for a, b, v in zip(chain, chain[1:], shares[1:] / shares[:-1])
    ]


def shoulder_girdle(
    arm,
    segments,
    lateral,
    *,
    up=(0, 0, 1),
    forward=(0, -1, 0),
    shares=(0.6, 0.4),
    lift=0.24,
    follow=0.18,
    weight=0.2,
):
    """Soft clavicle/scapula response to arm abduction, flexion and forward reach.
    Lateral points out from the torso on this side. Forward disambiguates handedness.
    Gains relate small rotation components, not absolute anatomical angles.
    """
    side, vertical = np.asarray(lateral, float), np.asarray(up, float)
    fractions = np.asarray(shares, float)
    if (
        side.shape != (3,)
        or vertical.shape != (3,)
        or not np.isfinite([side, vertical]).all()
        or np.linalg.norm(np.cross(side, vertical)) < 1e-8
        or fractions.shape != (len(segments),)
        or not np.isfinite(fractions).all()
        or (fractions < 0).any()
        or not np.isclose(fractions.sum(), 1)
        or not np.isfinite([lift, follow, weight]).all()
        or min(lift, follow, weight) < 0
    ):
        raise ValueError("Invalid girdle axes or gains")
    vertical = vertical / np.linalg.norm(vertical)
    side = side - vertical * (side @ vertical)
    side = side / np.linalg.norm(side)
    elevation = np.cross(side, vertical)
    f = np.asarray(forward, float)
    if f.shape != (3,) or not np.isfinite(f).all() or abs(elevation @ f) < 1e-8:
        raise ValueError("Forward direction must distinguish left from right")
    f = elevation * np.sign(elevation @ f)
    flexion = np.cross(-vertical, f)
    protraction = np.cross(side, f)
    M = lift * np.outer(elevation, elevation + 0.5 * flexion) + follow * np.outer(
        protraction, protraction + flexion
    )
    return [Coupling(name, arm, M * f, weight) for name, f in zip(segments, fractions)]


def plant(bone, point, weight=10.0, reach=0.1):
    """Position plus two non-collinear axes to hold the complete contact frame."""
    if reach <= 0:
        raise ValueError("Invalid contact reach")
    return [Goal(bone, point, point, weight)] + [
        Goal(bone, v, v, weight, True) for v in np.eye(3)[:2] * reach
    ]


def _skew(v):
    a = np.zeros((*v.shape[:-1], 3, 3))
    a[..., [2, 0, 1], [1, 2, 0]] = v
    return a - a.swapaxes(-1, -2)


def _rot(v):
    t = np.linalg.norm(v, axis=1)[:, None, None]
    a = _skew(v)
    b = np.sinc(t / (2 * np.pi)) ** 2 / 2
    c = np.where(
        t < 1e-4, 1 / 6 - t * t / 120, (t - np.sin(t)) / np.maximum(t**3, 1e-20)
    )
    return np.eye(3) + np.sinc(t / np.pi) * a + b * (a @ a), np.eye(3) + b * a + c * (
        a @ a
    )


class Body:
    """bones[name] = parent, rest head, rest tail. Skipped joints inherit their parent."""

    def __init__(self, bones, active):
        active = set(active)
        self.names = []
        self.owner = {}
        todo = dict(bones)
        parents = []
        while todo:
            ready = [k for k, (p, *_) in todo.items() if not p or p in self.owner]
            if not ready:
                raise ValueError("Cycle or missing parent")
            for k in ready:
                parent = todo.pop(k)[0]
                j = self.owner[parent] if parent else -1
                if k in active:
                    parents.append(j)
                    j = len(self.names)
                    self.names.append(k)
                self.owner[k] = j
        if (
            not active
            or active != set(self.names)
            or parents.count(-1) != 1
            or -1 in self.owner.values()
        ):
            raise ValueError("Select one hierarchy including its root")
        self.base = np.array([bones[k][1] for k in self.names], float)
        self.parent = np.array(parents)
        n = len(active)
        if self.base.shape != (n, 3) or not np.isfinite(self.base).all():
            raise ValueError("Invalid rest positions")
        self.mask = np.eye(n, dtype=bool)
        self.offset = self.base - self.base[self.parent]
        for i, p in enumerate(parents):
            if p >= 0:
                self.mask[i] |= self.mask[p]
        self.zero = np.zeros((n + 1, 3))

    def shifted(self, translations):
        """Pose-specific joint glides in parent rest axes, inherited by descendants.

        Keep rest marker coordinates unchanged. Solve the returned hierarchy,
        then bake the same offsets with body_bind.key_poses.
        """
        from copy import copy

        result = copy(self)
        result.offset = self.offset.copy()
        for name, delta in translations.items():
            i = self.names.index(name)
            v = np.asarray(delta, float)
            if i == 0 or v.shape != (3,) or not np.isfinite(v).all():
                raise ValueError("Expected a finite non-root glide")
            result.offset[i] += v
        return result

    def sequence(self, poses, glides=None):
        """Validate a clip and its per-frame joint offsets in parent rest axes."""
        q = np.asarray(poses, float)
        if (
            q.ndim != 3
            or q.shape[1:] != self.zero.shape
            or not len(q)
            or not np.isfinite(q).all()
        ):
            raise ValueError("Invalid pose sequence")
        slides = {}
        for name, values in (glides or {}).items():
            v = np.asarray(values, float)
            if (
                name not in self.names[1:]
                or v.shape != (len(q), 3)
                or not np.isfinite(v).all()
            ):
                raise ValueError("Expected one finite non-root glide per frame")
            slides[name] = v
        return q, slides

    def _forward(self, q, slides):
        # A single solve and a whole clip use exactly the same rest offsets and axes.
        shape = (*q.shape[:-2], len(self.names), 3, 3)
        R, axes = (a.reshape(shape) for a in _rot(q[..., 1:, :].reshape(-1, 3)))
        h = self.base + q[..., :1, :]
        for i, p in enumerate(self.parent):
            if p >= 0:
                delta = self.offset[i] + slides.get(self.names[i], 0)
                parent = R[..., p, :, :]
                h[..., i, :] = h[..., p, :] + (parent @ delta[..., None])[..., 0]
                axes[..., i, :, :] = parent @ axes[..., i, :, :]
                R[..., i, :, :] = parent @ R[..., i, :, :]
        return R, h, axes

    def forward(self, poses, *, glides=None):
        """Return absolute rotations and joint heads in armature space, in names order."""
        R, h, _ = self._forward(*self.sequence(poses, glides))
        return R, h

    def transforms(self, poses, bones=None, *, glides=None):
        """Rest-to-pose matrices (frames, bones, 4, 4) in weight-column order.
        Inactive bones follow their active ancestor. Defaults to all active bones.
        """
        R, h = self.forward(poses, glides=glides)
        ids = [self.owner[k] for k in (self.names if bones is None else bones)]
        m = np.zeros((len(R), len(ids), 4, 4))
        m[:, :, :3, :3] = R[:, ids]
        m[:, :, :3, 3] = h[:, ids] - (R[:, ids] @ self.base[ids, :, None])[..., 0]
        m[:, :, 3, 3] = 1
        return m

    def evaluate(self, q, markers, jacobian=False):
        """markers: (bone, rest point or vector, direction flag). q[0] is translation."""
        q = np.asarray(q, float)
        if q.shape != self.zero.shape or not np.isfinite(q).all():
            raise ValueError("Invalid pose")
        R, h, axes = self._forward(q, {})
        ids = np.array([self.owner[k] for k, _, _ in markers])
        v = np.array([x for _, x, _ in markers], float)
        if v.shape != (len(ids), 3) or not np.isfinite(v).all():
            raise ValueError("Invalid markers")
        pos = np.array([not d for _, _, d in markers])[:, None]
        x = h[ids] * pos + np.einsum("ijk,ik->ij", R[ids], v - self.base[ids] * pos)
        if not jacobian:
            return x
        lever = x[:, None, :] - pos[:, None, :] * h
        jac = -_skew(lever) @ axes * self.mask[ids][:, :, None, None]
        return x, np.concatenate(
            [
                pos[:, :, None] * np.eye(3),
                jac.transpose(0, 2, 1, 3).reshape(len(ids), 3, -1),
            ],
            axis=2,
        )

    def solve(
        self,
        goals,
        *,
        preferred=None,
        previous=None,
        limits=None,
        stiffness=0.03,
        memory=0.015,
        couplings=(),
        masses=(),
        support=None,
        balance=5.0,
        iterations=24,
    ):
        """Box constrained damped least squares. XY support is a convex polygon in either winding.
        masses contains (bone, rest point, mass). Stiffness, memory and goal weights scale residuals.
        Returns a pose and raw errors, including unmet targets at the bounds.
        """
        goals = list(goals)
        if not goals or iterations < 1:
            raise ValueError("Need goals and iterations")
        prior = self.zero if preferred is None else np.asarray(preferred, float)
        start = prior if previous is None else np.asarray(previous, float)
        lo, hi = np.full_like(self.zero, -np.inf), np.full_like(self.zero, np.inf)
        for k, (a, b) in (limits or {}).items():
            i = 0 if k is None else self.names.index(k) + 1
            lo[i], hi[i] = a, b
        if (
            np.isnan(lo).any()
            or np.isnan(hi).any()
            or (lo > hi).any()
            or np.isposinf(lo).any()
            or np.isneginf(hi).any()
        ):
            raise ValueError("Invalid bounds")
        stiff = np.broadcast_to(stiffness, self.zero.shape)
        if (
            prior.shape != self.zero.shape
            or start.shape != prior.shape
            or not np.isfinite([prior, start, stiff]).all()
            or (stiff < 0).any()
            or min(memory, balance) < 0
            or not np.isfinite([memory, balance]).all()
        ):
            raise ValueError("Invalid prior or penalties")
        q = np.clip(start, lo, hi)
        D = q.size
        A = [np.diag(stiff.ravel())]
        b = [(prior * stiff).ravel()]
        if previous is not None and memory:
            A.append(np.eye(D) * memory)
            b.append(start.ravel() * memory)
        for link in couplings:
            c = np.zeros((3, D))
            i, j = [3 * (1 + self.names.index(k)) for k in (link.child, link.source)]
            m = np.asarray(link.mapping, float)
            if (
                m.shape not in [(), (3, 3)]
                or i == j
                or not np.isfinite(m).all()
                or not np.isfinite(link.weight)
                or link.weight < 0
            ):
                raise ValueError("Invalid coupling")
            c[:, i : i + 3] = np.eye(3)
            c[:, j : j + 3] = -m if m.ndim else -m * np.eye(3)
            A.append(c * link.weight)
            b.append(np.zeros(3))
        A, b = np.vstack(A), np.concatenate(b)
        n = len(goals)
        markers = [(g.bone, g.rest, g.direction) for g in goals]
        target = np.array([g.target for g in goals], float)
        w = np.array([np.broadcast_to(g.weight, (3,)) for g in goals])
        if (
            target.shape != (n, 3)
            or not np.isfinite([target, w]).all()
            or (w < 0).any()
        ):
            raise ValueError("Invalid goals")
        if support is not None:
            hull = np.asarray(support, float)
            if (
                hull.ndim != 2
                or hull.shape[1] != 2
                or len(hull) < 3
                or not np.isfinite(hull).all()
            ):
                raise ValueError("Invalid support")
            e = np.roll(hull, -1, 0) - hull
            normals = e[:, ::-1] * [-1, 1]
            normals *= np.sign(np.sum(normals * (hull.mean(0) - hull)))
            lengths = np.linalg.norm(normals, axis=1)
            if (lengths <= 0).any():
                raise ValueError("Degenerate support")
            normals /= lengths[:, None]
            bias = (hull * normals).sum(1)
            if (normals @ hull.T - bias[:, None] < -1e-9).any():
                raise ValueError("Support must be convex and ordered")
            masses = list(masses)
            mass = np.array([m for _, _, m in masses], float)
            if not len(mass) or not np.isfinite(mass).all() or (mass <= 0).any():
                raise ValueError("Missing or invalid masses")
            mass /= mass.sum()
            markers.extend((k, p, False) for k, p, _ in masses)

        def objective(p, derivatives):
            result = self.evaluate(p, markers, derivatives)
            if derivatives:
                x, J = result
            else:
                x = result
            rows = [((x[:n] - target) * w).ravel(), A @ p.ravel() - b]
            if derivatives:
                mats = [(J[:n] * w[:, :, None]).reshape(-1, D), A]
            if support is not None:
                slack = normals @ (mass @ x[n:, :2]) - bias
                rows.append(balance * np.minimum(slack, 0))
                if derivatives:
                    mats.append(
                        balance
                        * (slack < 0)[:, None]
                        * (normals @ np.einsum("i,ijk->jk", mass, J[n:, :2]))
                    )
            return np.concatenate(rows), np.vstack(mats) if derivatives else None

        damping = 1e-5
        for it in range(iterations):
            r, J = objective(q, True)
            H = J.T @ J + np.eye(D) * damping
            grad = J.T @ r
            fixed = (
                ((q <= lo).ravel() & (grad > 0))
                | ((q >= hi).ravel() & (grad < 0))
                | (lo == hi).ravel()
            )
            H[fixed, :] = 0
            H[:, fixed] = 0
            H[fixed, fixed] = 1
            grad[fixed] = 0
            step = np.linalg.solve(H, -grad).reshape(q.shape)
            step /= max(1, np.max(np.abs(step)) / 0.25)
            if np.max(np.abs(step)) < 1e-7:
                break
            # A stiff one-sided support penalty can leave a narrow descent interval.
            for backtrack in range(18):
                alpha = 0.5**backtrack
                trial = np.clip(q + step * alpha, lo, hi)
                t, _ = objective(trial, False)
                if t @ t < r @ r:
                    q = trial
                    damping = max(1e-7, damping * 0.5)
                    break
            else:
                damping *= 10
                if damping > 1:
                    break
        x = self.evaluate(q, markers)
        report = dict(
            errors=np.linalg.norm(x[:n] - target, axis=1).tolist(),
            iterations=it + 1,
            at_limit=np.argwhere((q <= lo) | (q >= hi)).tolist(),
        )
        if support is not None:
            center = mass @ x[n:, :2]
            report.update(
                center=center.tolist(),
                support_margin=float(np.min(normals @ center - bias)),
            )
        return q, report
