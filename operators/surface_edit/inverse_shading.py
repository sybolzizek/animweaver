"""Differentiable local inverse shading around a registered baseline render."""

import numpy as np
from scipy.optimize import minimize


def fit_shading(batch, lights, *, variant="cuda_ad_rgb", maxiter=45):
    """Fit log RGB albedo gains, roughness, light powers, and deformation modes.

    Samples are material points with fixed visibility. dp,dn have shape Nx3xK.
    image_jacobian is the target log RGB derivative along modes. Radiance ratios
    preserve baseline texture and approximate indirect illumination.
    """
    import mitsuba as mi
    import drjit as dr

    count = len(batch["p"])
    if not count or any(
        np.shape(batch[k]) != (count, 3) for k in ("p", "n", "view", "base", "target")
    ):
        raise ValueError("expected Nx3 sample arrays")
    shape = np.shape(batch["dp"])
    if (
        len(shape) != 3
        or shape[:2] != (count, 3)
        or any(np.shape(batch[k]) != shape for k in ("dn", "image_jacobian"))
    ):
        raise ValueError("expected matching Nx3xK modes")
    if np.shape(batch["weight"]) != (count,) or any(
        not np.isfinite(batch[k]).all()
        for k in (
            "p",
            "n",
            "view",
            "base",
            "target",
            "dp",
            "dn",
            "image_jacobian",
            "weight",
        )
    ):
        raise ValueError("invalid samples or weights")
    if any(
        np.shape(center) != (3,)
        or not np.isfinite(center).all()
        or not np.isfinite(power)
        or power < 0
        for center, power in lights
    ):
        raise ValueError("invalid light parameters")
    mi.set_variant(variant)
    F, V = mi.Float, mi.Vector3f

    def vec(a):
        return V(*[F(np.ascontiguousarray(x, dtype="f")) for x in a.T])

    p, n, v, base, target = [
        vec(batch[k]) for k in ("p", "n", "view", "base", "target")
    ]
    weights = F(np.asarray(batch["weight"], dtype="f"))
    if (
        not lights
        or not np.all(np.asarray(batch["weight"]) >= 0)
        or not np.sum(batch["weight"]) > 0
    ):
        raise ValueError("missing illumination or samples")
    dp, dn, jac = [
        [vec(a) for a in batch[k].transpose(2, 0, 1)]
        for k in ("dp", "dn", "image_jacobian")
    ]
    if not len(dp) == len(dn) == len(jac):
        raise ValueError("mode mismatch")
    m = 4 + len(lights)

    def shade(pos, normal, x):
        # Broad area-light approximation with softened cosine and GGX lobe.
        rough = 0.48 * dr.exp(x[3])
        alpha = rough**2
        dist = mi.MicrofacetDistribution(mi.MicrofacetType.GGX, alpha)
        frame = mi.Frame3f(normal)
        intensity = V(0.09)
        tint = V(*[dr.exp(c) for c in x[:3]])
        for i, (center, power) in enumerate(lights):
            ray = V(*center) - pos
            direction = dr.normalize(ray)
            nl = dr.dot(normal, direction)
            h = dr.normalize(v + direction)
            spec = dist.eval(frame.to_local(h)) * 0.022
            E = power * dr.exp(x[i + 4]) / (dr.squared_norm(ray) + 0.025)
            intensity += E * 0.5 * (nl + dr.sqrt(nl**2 + 0.08)) * (tint + spec)
        return intensity

    zero = np.zeros(m + len(dp))
    baseline = shade(p, n, [F(0) for _ in zero])
    dr.eval(baseline)

    def objective(values):
        x = [F(float(t)) for t in values]
        for t in x:
            dr.enable_grad(t)
        pos, normal, ref = p, n, target
        for k, t in enumerate(x[m:]):
            pos = pos + dp[k] * t
            normal = normal + dn[k] * t
            ref = ref + jac[k] * t
        pred = base + 0.38 * dr.log(shade(pos, dr.normalize(normal), x) / baseline)
        diff = pred - ref
        loss = dr.sum(
            weights * (dr.sqrt(dr.squared_norm(diff) / 3 + 0.012**2) - 0.012)
        ) / dr.sum(weights)
        for i, t in enumerate(x):
            loss = loss + (0.024 if i < 4 else 0.012 if i < m else 0.0015) * t * t
        dr.backward(loss)
        grad = [dr.grad(t) for t in x]
        dr.eval(loss, *grad)
        return float(loss[0]), np.array([a[0] for a in grad], float)

    bounds = (
        [(-0.48, 0.48)] * 3
        + [(-0.22, 0.22)]
        + [(-0.62, 0.62)] * len(lights)
        + [(-1.3, 1.3)] * len(dp)
    )

    def solve(start, geometry):
        b = bounds if geometry else bounds[:m] + [(0, 0)] * len(dp)
        result = minimize(
            objective,
            start,
            jac=True,
            bounds=b,
            method="L-BFGS-B",
            options=dict(maxiter=maxiter, ftol=1e-8, gtol=1e-5),
        )
        if not np.isfinite(result.fun) or result.fun > objective(start)[0] + 1e-6:
            raise ArithmeticError("invalid shading solution")
        return result.x, float(result.fun)

    look, a = solve(zero, False)
    joint, b = solve(look, True)
    return dict(look=look, joint=joint, loss=[objective(zero)[0], a, b])

