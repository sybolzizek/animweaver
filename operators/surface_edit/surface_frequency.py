"""Scale-based residual bands on an explicitly supplied triangle surface.

Mass-lumped cotangent diffusion filters a vector signal, not the surface itself.
Optional caller-authored preservation weights assign protected residuals to
the form band. Neither frequency nor preservation infers anatomical semantics.
"""

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import cg, LinearOperator


def split_residual(
    vertices, triangles, residual, *, scale, preserve=None, rtol=1e-8, maxiter=2000
):
    p = np.asarray(vertices, dtype=float)
    t = np.asarray(triangles)
    r = np.asarray(residual, dtype=float)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or not len(p)
        or r.shape != p.shape
        or not np.isfinite(p).all()
        or not np.isfinite(r).all()
    ):
        raise ValueError(
            "Residual bands need matching finite Nx3 surface/signal arrays"
        )
    if (
        t.ndim != 2
        or t.shape[1] != 3
        or not np.issubdtype(t.dtype, np.integer)
        or np.any(t < 0)
        or np.any(t >= len(p))
    ):
        raise ValueError("Residual bands need in-range triangle indices")
    if (
        isinstance(scale, (bool, str))
        or not np.isscalar(scale)
        or not np.isfinite(scale)
        or scale < 0
    ):
        raise ValueError("Band scale must be a finite nonnegative source-space length")
    if (
        isinstance(rtol, (bool, str))
        or not np.isfinite(rtol)
        or not 0 < rtol < 1
        or isinstance(maxiter, bool)
        or not isinstance(maxiter, int)
        or maxiter < 1
    ):
        raise ValueError("Invalid band solver settings")
    protected = (
        np.zeros(len(p)) if preserve is None else np.asarray(preserve, dtype=float)
    )
    if (
        protected.shape != (len(p),)
        or not np.isfinite(protected).all()
        or np.any(protected < 0)
        or np.any(protected > 1)
    ):
        raise ValueError("Preservation needs one weight in [0,1] per surface vertex")
    mass, L, valid = _cotangent(p, t)
    supported = mass > 0
    solve_mass = mass.copy()
    solve_mass[~supported] = 1.0
    A = (diags(solve_mass) + float(scale) ** 2 * L).tocsr()
    diagonal = A.diagonal()
    if not np.isfinite(A.data).all() or np.any(diagonal <= 0):
        raise RuntimeError("Invalid residual-band differential system")
    precondition = LinearOperator(A.shape, matvec=lambda x: x / diagonal, dtype=float)
    filtered = np.empty_like(r)
    iterations = []
    errors = []
    for axis in range(3):
        rhs = solve_mass * r[:, axis]
        count = [0]

        def advance(_):
            count[0] += 1

        solution, status = cg(
            A,
            rhs,
            x0=r[:, axis].copy(),
            M=precondition,
            rtol=rtol,
            atol=0.0,
            maxiter=maxiter,
            callback=advance,
        )
        if status != 0 or not np.isfinite(solution).all():
            raise RuntimeError(
                "Residual-band solve did not converge: component "
                + str(axis)
                + ", status "
                + str(status)
            )
        error = float(
            np.linalg.norm(A @ solution - rhs)
            / max(np.linalg.norm(rhs), np.finfo(float).tiny)
        )
        if error > rtol * 1.05:
            raise RuntimeError("Residual-band solve exceeded its reported tolerance")
        filtered[:, axis] = solution
        iterations.append(count[0])
        errors.append(error)
    filtered[~supported] = r[~supported]
    coarse = filtered + protected[:, None] * (r - filtered)
    coarse[protected == 1] = r[protected == 1]
    fine = r - coarse
    report = {
        "method": "mass_lumped_cotangent_implicit_signal_diffusion",
        "scale": float(scale),
        "rtol": float(rtol),
        "iterations": iterations,
        "relative_linear_residuals": errors,
        "degenerate_triangles": int((~valid).sum()),
        "unsupported_vertices": int((~supported).sum()),
        "fully_preserved_vertices": int((protected == 1).sum()),
        "coarse_rms": float(np.sqrt(np.mean(np.sum(coarse**2, axis=1)))),
        "fine_rms": float(np.sqrt(np.mean(np.sum(fine**2, axis=1)))),
        "reconstruction_error_max": float(
            np.linalg.norm(coarse + fine - r, axis=1).max()
        ),
        "scope": "Spatial residual bands plus explicit preservation, not anatomical classification, contact preservation outside protected samples or a sharp spectral cutoff.",
    }
    return {"coarse": coarse, "fine": fine, "report": report}


def _cotangent(p, t):
    """Lumped mass and finite-element stiffness on validated triangles."""
    mass = np.zeros(len(p))
    a, b, c = (p[t[:, i]] for i in range(3))
    twice = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    threshold = max(float(twice.max(initial=0)) * 1e-14, np.finfo(float).tiny)
    valid = twice > threshold
    faces = t[valid]
    a, b, c = a[valid], b[valid], c[valid]
    area = twice[valid]
    for column in range(3):
        np.add.at(mass, faces[:, column], area / 6.0)
    # Each triangle contributes its FEM stiffness; obtuse-triangle cotangents
    # are retained rather than pretending this is a bounded scalar-weight solve.
    cot = (
        np.column_stack(
            [
                np.sum((b - a) * (c - a), axis=1),
                np.sum((a - b) * (c - b), axis=1),
                np.sum((a - c) * (b - c), axis=1),
            ]
        )
        / area[:, None]
    )
    i = np.concatenate([faces[:, 1], faces[:, 0], faces[:, 0]])
    j = np.concatenate([faces[:, 2], faces[:, 2], faces[:, 1]])
    w = np.concatenate([cot[:, 0], cot[:, 1], cot[:, 2]]) * 0.5
    L = coo_matrix(
        (np.r_[w, w, -w, -w], (np.r_[i, j, i, j], np.r_[i, j, j, i])),
        shape=(len(p), len(p)),
    ).tocsr()
    return mass, L, valid
