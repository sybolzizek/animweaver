"""Optional off-line editing on supplied triangle meshes. All lengths use mesh units."""

import numpy as np
from .graph import _graph, _distance
from .graph_fit import GraphLevel, fit_graph, local_guard, view_system
from .joint import solve_joint
from .component_fit import OpticalAssembly, coverage_report, fit_components, compose_patches
from .strand_guides import guide_chords
from .fiber_field import fiber_field, trace_fibers
from .fusion import Evidence, RegisteredView, fit_evidence, fit_registered_views
from .render_gate import (
    rendered_errors, choose_render, read_final, review_frame, review_take,
    propose_response, choose_final,
)
from .feedback import feedback, surface_cost, regional_fit
from .detail import lift_cage, transfer_detail
from .diagnostics import diagnostic_figure, track_figure
from .surface_arap import SurfaceARAP, _indices
from .surface_fit import fit_surface
from .surface_frequency import split_residual
from .depth_fusion import calibrate_depths
from .profile_features import ProfileFeatures
from .internal_curves import InternalCurve, track_internal_curves
from .curve_sections import CurveSections, track_curve_sections, refine_curve_sections
from .section_network import SectionNetwork, build_section_network
from .sheet import Outline, reconstruct_sheet, transfer_multiscale
from .mesh_regions import partition_faces
from .quality import inspect_surface
from .adaptive import fit_regions
from .tracks import TrackView, match_surface
from .descriptors import FeatureGrid, feature_session, region_alignment
from .relief import GeometryView, estimate_relief, fit_relief, moge_geometry, audit_relief
from .reconstruction import (
    DepthMap, SurfaceTarget, match_depth_views, register_depths, reconstruct_target,
    transfer_topology, transfer_detail_error,
)
from .observations import Regions, mark, observe, observe_vertices, read_passes, match_pixels, summarize

__all__ = [
    "Outline",
    "ProfileFeatures",
    "InternalCurve",
    "track_internal_curves",
    "CurveSections",
    "track_curve_sections",
    "refine_curve_sections",
    "SectionNetwork",
    "build_section_network",
    "reconstruct_sheet",
    "transfer_multiscale",
    "DepthMap",
    "calibrate_depths",
    "match_depth_views",
    "SurfaceTarget",
    "register_depths",
    "reconstruct_target",
    "transfer_topology",
    "transfer_detail_error",
    "GeometryView",
    "audit_relief",
    "estimate_relief",
    "fit_relief",
    "moge_geometry",
    "FeatureGrid",
    "feature_session",
    "region_alignment",
    "TrackView",
    "match_surface",
    "Regions",
    "mark",
    "observe",
    "observe_vertices",
    "read_passes",
    "match_pixels",
    "summarize",
    "fit_regions",
    "GraphLevel",
    "fit_graph",
    "local_guard",
    "view_system",
    "edit",
    "feedback",
    "surface_cost",
    "regional_fit",
    "lift_cage",
    "transfer_detail",
    "diagnostic_figure",
    "track_figure",
    "solve_joint",
    "OpticalAssembly",
    "coverage_report",
    "fit_components",
    "compose_patches",
    "guide_chords",
    "fiber_field",
    "trace_fibers",
    "Evidence",
    "RegisteredView",
    "fit_evidence",
    "fit_registered_views",
    "rendered_errors",
    "choose_render",
    "read_final",
    "review_frame",
    "review_take",
    "propose_response",
    "choose_final",
    "edge_distance",
    "inspect_surface",
    "partition_faces",
    "split_residual",
    "SurfaceARAP",
    "fit_surface",
]


def edge_distance(vertices, triangles, seeds, *, radius=np.inf):
    """Multi-source shortest paths along distinct mesh edges. Unreachable = inf."""
    p, _, _, graph = _graph(vertices, triangles)
    return _distance(graph, _indices(seeds, len(p), "seed", 1), radius)


def edit(
    vertices,
    triangles,
    handles,
    targets,
    *,
    pins=(),
    radius=np.inf,
    method="arap",
    face_ids=None,
    bounds=None,
    **settings,
):
    """Hard targets on a bounded patch. Pin the rim shared with excluded faces."""
    p, f, edges, graph = _graph(vertices, triangles)
    ids = _indices(handles, len(p), "handle", 1)
    pins = _indices(pins, len(p), "pin")
    if face_ids is not None:
        selected = _indices(face_ids, len(f), "face", 1)
        excluded = np.ones(len(f), bool)
        excluded[selected] = False
        pins = np.union1d(pins, f[excluded].ravel())
        graph = _graph(p, f[selected])[-1]
    if np.intersect1d(ids, pins).size or not np.isin(ids, edges).all():
        raise ValueError("Handles must be on active faces and off the pinned rim")
    distance = _distance(graph, ids, radius)
    active = np.setdiff1d(np.flatnonzero(distance < radius), pins)
    if method == "arap":
        result = SurfaceARAP(p, f, active, ids, **settings).deform(p, targets)
        q, report = result["positions"], result["report"]
    elif method == "biharmonic":
        q, report = fit_surface(
            p,
            edges,
            ids,
            targets,
            pins=np.setdiff1d(np.arange(len(p)), active),
            **settings,
        )
        if report["strength"] != 1:
            raise ValueError("Biharmonic bounds conflict with hard targets")
    else:
        raise ValueError("Unknown surface method")
    quality = inspect_surface(p, q, f, **(bounds or {}))
    return dict(positions=q, active=active, report=report, quality=quality)
