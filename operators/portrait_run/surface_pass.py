"""Connect the existing surface solvers to a calibrated FLAME mesh (mm, Y up)."""

import os
from dataclasses import replace
from pathlib import Path

import numpy as np
from operators.surface_edit.differential import surface_rows
from operators.surface_edit.fusion import Evidence, fit_evidence, section_evidence
from operators.surface_edit.graph_fit import GraphLevel, view_system
from operators.surface_edit.observations import observe, observe_vertices
from operators.surface_edit.quality import inspect_surface
from operators.surface_edit.relief import GeometryView, estimate_relief, moge_geometry
from operators.surface_edit.section_network import build_section_network
from scipy import sparse as sp
from scipy.special import softmax


def infer_labels(session, rgb):
    import cv2

    x = cv2.resize(rgb, (512, 512)).astype("f") / 255
    x = (x - np.array([0.485, 0.456, 0.406], "f")) / np.array(
        [0.229, 0.224, 0.225], "f"
    )
    logits = session.run(
        None,
        {
            session.get_inputs()[0].name: np.ascontiguousarray(
                x.transpose(2, 0, 1)[None]
            )
        },
    )[0][0]
    return softmax(cv2.resize(logits.transpose(1, 2, 0), rgb.shape[:2][::-1]), axis=2)


def model_paths():
    return Path(
        os.getenv(
            "AW_MOGE", "E:/AnimWeaver/models/geometry/moge-2-vits-normal-38874aa.onnx"
        )
    ), Path(
        os.getenv(
            "AW_PARSING",
            str(
                Path(os.getenv("LOCALAPPDATA", "."))
                / "AnimWeaver/face-parsing/segformer.onnx"
            ),
        )
    )


def session(path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 5
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def parse_views(images):
    parser = session(model_paths()[1])
    return [infer_labels(parser, rgb) for rgb in images]


def sample_views(p, f, cams, images, *, parsed=None):
    depth = session(model_paths()[0])
    parser = session(model_paths()[1]) if parsed is None else None
    views = {}
    charts = {}
    counts = {}
    for name, M, rgb in zip(("front", "oblique", "side"), cams, images):
        camera = np.vstack((M, [0.0, 0.0, 0.0, 1.0]))
        h = observe(p, f, camera, rgb.shape[:2])
        pos = np.stack([h.project(v, missing=0.0) for v in p.T], axis=-1)
        vh = observe_vertices(
            p,
            f,
            dict(camera=camera, Position=pos),
            visible=np.isfinite(h.project(p[:, 2])),
            tolerance=0.7,
        )
        labels = infer_labels(parser, rgb) if parsed is None else parsed[len(views)]
        # Never interpret hair, iris, occluding glasses or background as facial relief.
        skin = np.clip(labels[:, :, [1, 2, 6, 7, 11, 12]].sum(2), 0, 1)
        field = moge_geometry(depth, rgb, tokens=1600, mirror=True)
        conf = np.clip(field["confidence"] * skin * (skin > 0.55), 0, 1)
        views[name] = GeometryView(vh, field["depth"], field["normals"], conf)
        charts[name] = h
        counts[name] = dict(visible=len(vh.ids), trusted_pixels=int((conf > 0.5).sum()))
    return views, charts, counts


def normal_rows(p, f, field):
    tri = f[field.weight[f].min(1) > 0.045]
    n = field.normal[tri].mean(1)
    a, b, c = p[tri].transpose(1, 0, 2)
    vec = np.cross(b - a, c - a)
    dot = (n * vec).sum(1) / np.maximum(1e-10, np.linalg.norm(vec, axis=1))
    keep = abs(dot) > 0.55
    n = n[keep] * np.sign(dot[keep, None])
    tri = tri[keep]
    if not len(tri):
        return None
    B = sp.eye(len(p), format="csr")[tri.ravel()]
    residual, J = surface_rows(p, "normals", B, n, True)
    gain = np.repeat(
        np.sqrt(field.weight[tri].min(1) * np.linalg.norm(vec[keep], axis=1)), 3
    )
    return Evidence(sp.diags(gain) @ J, -residual.ravel() * gain)


def detail(
    p,
    f,
    cameras,
    images,
    observations,
    ids,
    bary,
    rays,
    *,
    parsed=None,
    confidence=None,
):
    views, charts, counts = sample_views(p, f, cameras, images, parsed=parsed)
    field = estimate_relief(
        p, f, views, tolerance=5, max_offset=4, normal_angle=32, soft_offset=True
    )
    stats = dict(views=counts, relief=field.report, sections={})
    if field.report["supported"] < 24:
        stats["skipped"] = "insufficient agreeing depth samples"
        return p.copy(), stats
    x, y, z = p.T
    mobility = (
        np.clip((z + 13) / 25, 0, 1)
        * np.clip((85 - y) / 24, 0, 1)
        * np.clip((y + 98) / 16, 0, 1)
    )
    active = np.flatnonzero((field.weight > 0) & (mobility > 0))
    if not len(active):
        raise ValueError("No visible movable support")
    gain = np.sqrt(field.weight[active])
    J = sp.csr_matrix(
        (
            (field.normal[active] * gain[:, None]).ravel(),
            (
                np.arange(len(active)).repeat(3),
                (active[:, None] * 3 + np.arange(3)).ravel(),
            ),
        ),
        shape=(len(active), p.size),
    )
    blocks = {"depth": Evidence(J, field.offset[active] * gain)}
    normals = normal_rows(p, f, field)
    if normals is not None:
        blocks["normals"] = normals
    sections = []
    for name, h in charts.items():
        try:
            net = build_section_network(
                p,
                f,
                h,
                replace(field, offset=field.raw_offset),
                region=mobility,
                spacing=16,
                levels=3,
                min_confidence=0.04,
                refine_confidence=0.37,
            )
        except ValueError as e:
            if str(e) not in (
                "no regular chart frames",
                "no supported grid nodes; reduce pixel spacing",
            ):
                raise
            stats["sections"][name] = {"skipped": str(e)}
            continue
        net.sections.validate(p, f)
        sections.append(section_evidence(p, net, width=6, limit=1.7))
        stats["sections"][name] = net.report
    if sections:
        blocks["sections"] = Evidence.stack(sections)
    obs = []
    for i, (m, target) in enumerate(zip(cameras, observations)):
        w = np.ones(len(ids))
        if i:
            w[(p[ids, 0] * bary).sum(1) * m[0, 2] > 0] = 0.2
        if confidence is not None:
            w *= confidence[i][: len(ids)]
        obs.append((np.vstack((m, [0, 0, 0, 1])), ids, bary, target[: len(ids)], w))
    blocks["landmarks"] = Evidence(*view_system(p, f, obs))
    if rays is not None:
        J, b, w = rays.system(p, p)
        blocks["outline"] = Evidence(sp.diags(np.sqrt(w)) @ J, b * np.sqrt(w))
    levels = [
        GraphLevel(12, 0.08, 0.025, 2, 0.67),
        GraphLevel(6, 0.06, 0.022, 2, 0.65),
        GraphLevel(3.5, 0.045, 0.018, 2, 0.6),
    ]
    priorities = dict(
        depth=0.75, normals=1.35, sections=0.88, landmarks=0.9, outline=0.9
    )
    result = fit_evidence(
        p,
        f,
        blocks,
        levels,
        mobility=mobility,
        priorities={k: priorities[k] for k in blocks},
        guard=dict(
            stretch=(0.62, 1.62), area=0.50, min_normal_dot=0.60, repair_steps=3
        ),
    )
    q = result["positions"]
    inspect_surface(p, q, f, min_normal_dot=0.5)
    motion = (q - p).ravel()
    stats.update(
        history=result["history"],
        evidence={
            k: dict(
                rows=len(b.target),
                before=float(np.linalg.norm(b.target)),
                after=float(np.linalg.norm(b.target - b.matrix @ motion)),
            )
            for k, b in blocks.items()
        },
    )
    return q, stats
