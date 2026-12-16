"""Hard-handle local/global graph ARAP on an explicitly supplied mesh region.

Positive inverse-edge-length graph weights, not cotangent/FEM shell energy.
Each call uses its supplied current geometry as the reference. No anatomy,
automatic handle selection, collision solve or hidden warm-start state.
"""

import numpy as np
from .rotation import proper_rotation
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu


def _indices(ids, count, name, minimum=0):
    a = np.asarray(ids)
    if (
        a.ndim != 1
        or (len(a) and not np.issubdtype(a.dtype, np.integer))
        or len(a) < minimum
        or len(np.unique(a)) != len(a)
        or np.any(a < 0)
        or np.any(a >= count)
    ):
        raise ValueError("Invalid ARAP " + name + " indices")
    return a.astype(int)


def local_rotations(points, i, j, w, d):
    m = len(points)
    e = points[i] - points[j]
    outer = w[:, None, None] * d[:, :, None] * e[:, None, :]
    S = np.zeros((m, 3, 3))
    np.add.at(S, i, outer)
    np.add.at(S, j, outer)
    return proper_rotation(S)


class SurfaceARAP:
    def __init__(
        self,
        vertices,
        faces,
        region,
        handles,
        *,
        pins=(),
        iterations=40,
        tolerance=1e-6,
    ):
        p = np.asarray(vertices, dtype=float)
        if p.ndim != 2 or p.shape[1] != 3 or not len(p) or not np.isfinite(p).all():
            raise ValueError("ARAP needs finite Nx3 vertices")
        n = len(p)
        self.count = n
        self.region = _indices(region, n, "region", 1)
        self.handles = _indices(handles, n, "handle", 1)
        pins = _indices(pins, n, "pin")
        if (
            not np.isin(self.handles, self.region).all()
            or np.intersect1d(self.handles, pins).size
        ):
            raise ValueError("ARAP handles need an unpinned region")
        if (
            isinstance(iterations, bool)
            or not isinstance(iterations, int)
            or not 1 <= iterations <= 1000
        ):
            raise ValueError("ARAP iterations must be 1..1000")
        if (
            isinstance(tolerance, (str, bool))
            or not np.isscalar(tolerance)
            or not np.isrealobj(tolerance)
            or not np.isfinite(tolerance)
            or not 0 < tolerance < 1
        ):
            raise ValueError("Invalid ARAP tolerance")
        self.iterations = iterations
        self.tolerance = float(tolerance)
        edges = set()
        for face in faces:
            ids = _indices(face, n, "face", 3)
            edges.update(tuple(sorted((a, b))) for a, b in zip(ids, np.roll(ids, -1)))
        edges = np.asarray(sorted(edges), dtype=int).reshape((-1, 2))
        selected = np.isin(edges, self.region).any(axis=1)
        edges = edges[selected]
        self.nodes = np.union1d(self.region, edges.ravel())
        lookup = np.full(n, -1, dtype=int)
        lookup[self.nodes] = np.arange(len(self.nodes))
        self.i, self.j = (
            lookup[edges].T
            if len(edges)
            else (np.array([], dtype=int), np.array([], dtype=int))
        )
        lengths = np.linalg.norm(p[edges[:, 0]] - p[edges[:, 1]], axis=1)
        if np.any(
            lengths
            <= np.finfo(float).eps
            * max(float(np.ptp(p, axis=0).max()), np.finfo(float).tiny)
        ):
            raise ValueError("Zero-length ARAP source edge")
        self.weights = np.median(lengths) / lengths if len(lengths) else lengths
        w = self.weights
        m = len(self.nodes)
        adjacency = coo_matrix(
            (np.r_[w, w], (np.r_[self.i, self.j], np.r_[self.j, self.i])), shape=(m, m)
        ).tocsc()
        self.L = (diags(np.asarray(adjacency.sum(axis=1)).ravel()) - adjacency).tocsc()
        _, labels = connected_components(adjacency, directed=False)
        driven = np.unique(labels[lookup[self.handles]])
        fixed = np.union1d(
            np.setdiff1d(self.nodes, self.region), np.intersect1d(self.nodes, pins)
        )
        # Unconstrained islands are unchanged, rather than singular free components.
        fixed = np.union1d(fixed, self.nodes[~np.isin(labels, driven)])
        self.handle_local = lookup[self.handles]
        self.fixed = np.union1d(lookup[fixed], self.handle_local)
        self.free = np.setdiff1d(np.arange(m), self.fixed)
        self.cross = self.L[self.free][:, self.fixed]
        self.factor = splu(self.L[self.free][:, self.free]) if len(self.free) else None
        self.region_local = lookup[self.region]

    def deform(self, current, targets):
        p = np.asarray(current, dtype=float)
        targets = np.asarray(targets, dtype=float)
        if (
            p.shape != (self.count, 3)
            or not np.isfinite(p).all()
            or targets.shape != (len(self.handles), 3)
            or not np.isfinite(targets).all()
        ):
            raise ValueError(
                "ARAP needs matching finite current positions and handle targets"
            )
        if np.array_equal(targets, p[self.handles]):
            return {
                "positions": p.copy(),
                "report": {
                    "method": "positive_edge_weight_local_global_arap",
                    "iterations": 0,
                    "converged": True,
                    "relative_step": 0.0,
                    "initial_energy": 0.0,
                    "final_energy": 0.0,
                    "energy_history": [0.0],
                    "edge_ratio_min": 1.0 if len(self.weights) else None,
                    "edge_ratio_max": 1.0 if len(self.weights) else None,
                    "handle_error_max": 0.0,
                    "scope": "Exact unchanged handle state; no deformation required.",
                },
            }
        p = p[self.nodes].copy()
        q = p.copy()
        q[self.handle_local] = targets
        extent = float(np.linalg.norm(np.ptp(p, axis=0)))
        if extent <= np.finfo(float).tiny:
            raise ValueError("Collapsed ARAP current region")
        i, j, w = self.i, self.j, self.weights
        d = p[i] - p[j]
        m = len(p)
        # Deterministic harmonic displacement seed; always start from this call's
        # geometry. A previous solve must not influence parameter evaluation/seeking.
        if self.factor is not None:
            q[self.free] += self.factor.solve(
                -self.cross @ (q[self.fixed] - p[self.fixed])
            )

        def energy(points, R):
            e = points[i] - points[j]
            a = np.einsum("nij,nj->ni", R[i], d) - e
            b = np.einsum("nij,nj->ni", R[j], d) - e
            return float(
                0.5 * np.sum(w * (np.sum(a * a, axis=1) + np.sum(b * b, axis=1)))
            )

        R = local_rotations(q, i, j, w, d)
        initial_energy = energy(q, R)
        energies = [initial_energy]
        relative_step = 0.0
        converged = self.factor is None
        for _ in range(self.iterations if self.factor is not None else 0):
            rotated = w[:, None] * np.einsum("nij,nj->ni", 0.5 * (R[i] + R[j]), d)
            rhs = np.zeros((m, 3))
            np.add.at(rhs, i, rotated)
            np.add.at(rhs, j, -rotated)
            previous = q.copy()
            q[self.free] = self.factor.solve(
                rhs[self.free] - self.cross @ q[self.fixed]
            )
            if not np.isfinite(q).all():
                raise RuntimeError("Nonfinite ARAP solve")
            relative_step = float(np.max(np.linalg.norm(q - previous, axis=1)) / extent)
            R = local_rotations(q, i, j, w, d)
            energies.append(energy(q, R))
            if relative_step <= self.tolerance:
                converged = True
                break
        q[self.handle_local] = targets
        final_energy = energy(q, R)
        roundoff = max(initial_energy, extent**2) * 1e-10
        if any(b > a + roundoff for a, b in zip(energies, energies[1:])):
            raise RuntimeError("ARAP local/global energy increased beyond roundoff")
        result = np.asarray(current, dtype=float).copy()
        result[self.region] = q[self.region_local]
        ratios = np.linalg.norm(q[i] - q[j], axis=1) / np.maximum(
            np.linalg.norm(d, axis=1), np.finfo(float).tiny
        )
        report = {
            "method": "positive_edge_weight_local_global_arap",
            "iterations": len(energies) - 1,
            "converged": converged,
            "relative_step": relative_step,
            "initial_energy": initial_energy,
            "final_energy": final_energy,
            "energy_history": energies,
            "edge_ratio_min": float(ratios.min()) if len(ratios) else None,
            "edge_ratio_max": float(ratios.max()) if len(ratios) else None,
            "handle_error_max": float(
                np.max(np.linalg.norm(result[self.handles] - targets, axis=1))
            ),
            "scope": "Approximate graph rigidity under explicit hard handles, source pins and fixed exterior neighbours; not collision, anatomy, injectivity or a converged optimum certificate.",
        }
        return {"positions": result, "report": report}
