"""Optional adaptive mesh conditioning and render-based candidate selection."""

import numpy as np
from scipy.spatial import cKDTree
from scipy import sparse
from .surface_finish import fair
from .surface_edit.sheet import _normals
from .surface_edit.reconstruction import _prepare, _rays, _frame
from .surface_edit.render_gate import rendered_errors, choose_render


def remesh(vertices, faces, *, edge, feature=75, iterations=6):
    import pymeshlab as ml

    if not np.isfinite(edge) or edge <= 0 or not 0 < feature <= 180 or iterations < 1:
        raise ValueError("invalid remeshing parameters")
    ms = ml.MeshSet()
    ms.add_mesh(
        ml.Mesh(
            vertex_matrix=np.asarray(vertices, float),
            face_matrix=np.asarray(faces, np.int32),
        )
    )
    ms.meshing_isotropic_explicit_remeshing(
        iterations=iterations,
        adaptive=True,
        targetlen=ml.PureValue(edge),
        featuredeg=feature,
        splitflag=True,
        collapseflag=True,
        swapflag=True,
        smoothflag=True,
        reprojectflag=True,
    )
    m = ms.current_mesh()
    return m.vertex_matrix(), m.face_matrix().astype(int)


def finish(vertices, faces, views, *, edge, limit, steps=9, feature=75):
    """Fit local tangent planes with graph bending regularization. New connectivity."""
    if not views or steps < 1 or not np.isfinite(limit) or limit <= 0:
        raise ValueError("invalid surface fit")
    points = []
    normals = []
    weights = []
    for raw in views.values():
        v = _prepare(raw)
        y, x = np.where(v.confidence > 0)
        o, r = _rays(v.camera, np.c_[x, y])
        points.append(o + r * v.depth[y, x, None])
        normals.append(v.normals[y, x] @ _frame(v.camera))
        weights.append(v.confidence[y, x])
    cloud = np.vstack(points)
    n = np.vstack(normals)
    w = np.concatenate(weights)
    tree = cKDTree(cloud)
    p, f = remesh(vertices, faces, edge=edge, feature=feature)
    rest = p.copy()
    from .surface_edit.graph_fit import local_guard

    p, _ = local_guard(rest, f, rest, fair(p, f, passes=5, sharp=np.deg2rad(feature)))
    pairs = np.sort(np.c_[f.ravel(), np.roll(f, 1, axis=1).ravel()], 1)
    e, c = np.unique(pairs, axis=0, return_counts=True)
    a, b = e.T
    D = sparse.coo_matrix((np.ones(len(a)), (a, b)), shape=(len(p), len(p))).tocsr()
    D = D + D.T
    L = sparse.eye(len(p)) - sparse.diags(1 / np.maximum(D.sum(1).A1, 1)) @ D
    lock = np.zeros(len(p), bool)
    lock[e[c != 2].ravel()] = True
    from .asset_feedback import _edges

    edges, sharp = _edges(rest, f, np.deg2rad(feature))
    lock[edges[sharp].ravel()] = True
    smooth = sparse.linalg.factorized((sparse.eye(len(p)) + 1.5 * (L.T @ L)).tocsc())
    for i in range(steps):
        normal = _normals(p, f)
        distance, j = tree.query(p, k=16)
        align = np.abs((n[j] * normal[:, None]).sum(2))
        weight = (
            w[j]
            * np.maximum(0, (align - 0.5) * 2) ** 3
            * np.exp(-((distance / max(edge * 0.65, limit / (i + 2))) ** 2))
            * (distance < limit)
        )
        offset = ((cloud[j] - p[:, None]) * n[j]).sum(2)
        delta = (weight[:, :, None] * offset[:, :, None] * n[j]).sum(1) / np.maximum(
            weight.sum(1, keepdims=True), 0.5
        )
        trial = smooth(p + 0.85 * delta)
        diff = trial - rest
        trial = rest + diff / np.maximum(
            1, np.linalg.norm(diff, axis=1, keepdims=True) / limit
        )
        trial[lock] = rest[lock]
        # Reject local foldovers while allowing tangential relaxation.
        a, b, c = rest[f].transpose(1, 0, 2)
        ref = np.cross(b - a, c - a)
        for _ in range(10):
            a, b, c = trial[f].transpose(1, 0, 2)
            bad = (np.cross(b - a, c - a) * ref).sum(1) < 0.12 * (ref * ref).sum(1)
            if not bad.any():
                break
            idx = np.unique(f[bad])
            trial[idx] = (trial[idx] + p[idx]) * 0.5
        else:
            break
        p = trial
    return dict(positions=p, faces=f)


def select_finish(reference, renders, masks):
    """Compare registered uint8 RGB renders in all camera/material conditions."""
    import cv2 as cv

    scores = {}
    for key, frames in renders.items():
        if frames.keys() != reference.keys():
            raise ValueError("missing render")
        scores[key] = {}
        for view, ref in reference.items():
            img = frames[view]
            if img.shape != ref.shape or img.dtype != np.uint8 or ref.dtype != np.uint8:
                raise ValueError("expected matching uint8 frames")
            a, b = [cv.cvtColor(x, cv.COLOR_RGB2GRAY) for x in (ref, img)]
            metrics = rendered_errors(a, b, masks[view])
            for name, mask in masks[view].items():
                metrics[name + "_specular"] = float(
                    np.average(
                        np.abs((a / 255.0) ** 3 - (b / 255.0) ** 3), weights=mask
                    )
                )
                metrics[name + "_rgb"] = float(
                    np.average(abs(img.astype(float) - ref).mean(2) / 255, weights=mask)
                )
            scores[key][view] = metrics
    winner, report = choose_render(scores)
    return dict(winner=winner, report=report, scores=scores)
