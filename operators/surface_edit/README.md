# Optional surface editing

Use external Python with numpy>=1.26 and scipy>=1.14. No Blender add-on or MCP process is needed.
Add the operators directory printed by `reference-materials paths` to sys.path.

```python
from surface_edit import edit, partition_faces, inspect_surface, split_residual
import numpy as np

# V is N by 3, F contains zero-based triangles, goals are absolute positions.
labels = partition_faces(F, barrier_edges=seams)['face_regions']
patch = np.flatnonzero(np.asarray(labels) == labels[seed_face])
result = edit(V, F, handles, goals, face_ids=patch, pins=locked,
              radius=radius_in_mesh_units, method="arap",
              bounds=dict(thickness_pairs=pairs, stretch_bounds=(.6, 1.6)))
positions = result['positions']
# Diagnostic mode on an existing deformation, including failed fits
audit = inspect_surface(V, candidate, F, strict=False, stretch_bounds=(.6, 1.6))
problem_faces = F[audit['bad_stretch_ids']]
bands = split_residual(V, F, candidate - V, scale=length_in_mesh_units)
```

Use the same topology and coordinates throughout. The radius is exclusive and
follows weighted edges via SciPy Dijkstra, not a continuous geodesic. Pins
hold positions but do not cut graph connectivity. For isolation supply
face_ids; vertices shared with excluded faces remain fixed. No seed means
no motion on that island. Supply several handle targets together. Inspect
report.converged for ARAP. Use method="biharmonic" for a smooth displacement
with optional tension. The wrapper rejects reduced target strength.
Direct fit_surface can return a reduced step and reports its actual strength.

Both paths check the result against the rest geometry. Optional principal
stretch bounds measure the two singular values per triangle, including area
preserving shear. Choose limits for the asset. The normal test compares to
rest orientation and may flag intentional large rotations. These checks do
not solve global collisions, guarantee volume, or assess likeness.
Coarse and fine vector bands sum to the input residual on the same mesh.
They do not transport detail between different topologies.

Provenance: AnimWeaver experiment archive, surface_arap, surface_fit,
mesh_regions, surface_frequency and the inspection subset of surface_sculpt.
This package has no runtime import from the archive.

## Joint projections and adaptive constraints

```python
from surface_edit import solve_joint, edge_distance
import numpy as np

# Arrays V (N,3), F (M,3), selected ids, and corresponding XYZ/XY observations.
active = np.flatnonzero(edge_distance(V, F, ids) < radius)
r = solve_joint(
    V, F, region=active, pins=locked,
    points=[(ids, target_xyz, 2.)],
    views=[
        dict(camera=P0, landmarks=(ids, xy0), weight=1/sigma0**2),
        dict(camera=P1, landmarks=(ids, xy1), weight=1/sigma1**2),
        dict(camera=P1, outline=outline_xy, candidates=rim_ids, weight=.1),
    ],
    rigidity=1., bending=.02,
    bounds=dict(stretch_bounds=(.7,1.3), thickness_pairs=pairs,
                min_thickness_ratio=.8),
)
print(r["report"], r["quality"])
```

P is a fixed 3 by 4 projection matrix. Divide the first two homogeneous
coordinates by positive depth. For orthographic cameras the last row can
be [0,0,0,1]. XY targets and camera outputs must use the same units.
Projection and support directions follow the existing space.fit_views operator.
Outline matches convex supports in 48 directions over candidate vertices.
Supply smaller candidate sets and separate outlines for local arcs. Occlusion,
semantic correspondence and camera calibration are external.

Targets are soft. Weight multiplies summed squared residuals, so account
for units, observation count and uncertainty. Each group reports its own
unweighted RMS in original units. Multiple groups can address the same vertex.
Pins and all vertices outside region stay exact. Regions default to the entire
mesh. Use edit for exact handles. Rigidity uses SurfaceARAP's local rotations,
bending uses the graph Laplacian of displacement. A positive rest prior
regularizes unobserved dimensions. SciPy solves the sparse linearized system.

Each trial checks against the original mesh. A failed edge, triangle, principal
stretch or signed thickness test halves the displacement increment at involved
vertices. Recheck neighbours, freeze persistent violations and retry a shorter
global step if needed. Only feasible, strictly lower loss steps are accepted.
limits apply at accepted positions, not to the swept path. This is a feasible
line search, not a guarantee of a constrained optimum or absence of collisions.
The report lists limited_vertices for accepted local reductions and
global_step_scales for global line search. Check final_rms even at stationary
(small proposed step), stalled (no accepted step) or iteration_limit.

## Multiscale residual transfer

```python
from surface_edit import lift_cage, transfer_detail, diagnostic_figure

# Skip these two lines for already corresponding dense smooth surfaces.
source = lift_cage(coarse_rest, coarse_faces, face_ids, barycentric)
target = lift_cage(coarse_pose, coarse_faces, face_ids, barycentric)
r = transfer_detail(source, sculpt, target, dense_triangles,
                    scales=[.002,.01], gains=[1.,.8,0.], mask=weights)
fig = diagnostic_figure(target, r["positions"], dense_triangles, views=[(0,0),(60,0)])
fig.savefig("audit.png", dpi=150)
```

Source, sculpt and target share dense vertex correspondence. lift_cage samples
explicit coarse triangle ids and barycentric rows, not nearest neighbours.
Supply smooth bases without the detail being added. Each positive increasing
scale in mesh units splits the previous coarse residual by cotangent diffusion.
Gains run fine to coarse including the final remainder. Default all ones
recovers the whole residual. preserve weights assign detail to coarser bands,
mask controls final amplitude. Source-to-target local ARAP rotations carry
the offsets, conserving length, not scaling with stretch. Check the combined
surface separately for collisions, folds and unsuitable correspondence.

diagnostic_figure uses optional matplotlib>=3.7. Rows are orthographic
(yaw,pitch) in degrees from +Z, +Y up. Columns show minimum and maximum
principal stretch, area ratio and normal rotation. Ratios use reciprocal
log colour limits. The last panel clips at 90 degrees. Mean-depth triangle
sorting is for visual inspection and can misorder overlapping faces.
For exact numerical fields use inspect_surface(..., strict=False,
return_fields=True)["fields"]. Fields are NumPy arrays in fan triangle order.
A rigid rotation changes the normal panel without changing the other three.

## Native Blender

Inside Blender put the surface_edit folder itself on sys.path so optional
external SciPy imports are skipped. Native modules come from the archived
AnimWeaver Multires and surface-transfer implementations.

```python
from blender_multires_detail import MultiresDetailLayer
from blender_surface_transfer import transfer_details
layer = MultiresDetailLayer(obj)
layer.update(.5)  # halfway between matching smooth subdivision and sculpt
# With SciPy installed for Blender Python only:
# layer.update(1., bands=dict(scale=.004, coarse=1., fine=.7))
# Separate static attachments, with world-space source and target:
# report = transfer_details(source, target, triangles, objects)
```

One enabled Multires modifier on an object-mode mesh is required. The
Geometry Nodes layer must remain last. Call update after pose or stack
changes. Snapshots persist on save, not live during playback. clear disables
the layer. Legacy experimental contact stacks require the archived integration.
transfer_details updates the supplied static objects with private mesh copies
using nearest triangles and local frames. Inspect misses. Beware close layers.

## Evaluated mesh audit

In Blender import snapshot and paired_patch from blender_snapshot using the
same module path as blender_multires_detail. Capture rest and posed states
in object space with identical modifier levels. Call paired_patch(rest, posed,
vertex_mask) to obtain rest positions, posed positions, shared fan triangles
and original vertex IDs. Only complete selected faces enter the audit. It
rejects changed indexed connectivity. Pass the first three outputs to
quality.inspect_surface with strict=False and return_fields=True. Test the
actual evaluated surface separately from the cage, including folded eyelid
and lip surfaces. Large normal turns and tiny triangles require inspection,
not an automatic classification as penetration.

### Feedback from the evaluated mesh

Use matching rest and fitted cages with identical indexing. In Blender, import
face_owners and paired_patch from blender_snapshot, and feedback and surface_cost
from feedback when this directory is on sys.path. Keep the subdivision level
and modifier topology fixed. face_owners(obj) propagates temporary polygon IDs.
Use p, q, f, ids, owner = paired_patch(rest_snapshot, posed_snapshot, mask,
owners=face_owners(obj)) to freeze triangle correspondence.

Call feedback(rest, fitted, faces, measure, max_drift=limit, protected=(),
halo=4, rounds=3, cage_guard=None). In measure, apply each trial cage, refresh
native detail and return surface_cost(p, evaluated_positions[ids], f, owner,
stretch_bounds=(0.69, 1.38), min_area_ratio=0.6, min_normal_dot=0.43).
Use the same rest and thresholds throughout. The score prioritizes normal turns
over 90 degrees, then area or normal violations, then stretch. Local rigid fits
blend through a connectivity halo. Backtracking requires a strictly lower
lexicographic score and limits total drift from fitted in mesh units.
Explicitly apply the returned positions after solving. The last evaluated
trial can be rejected. Check contact and likeness independently.

### Sliding contact and projected features

In solve_joint, spheres=[(ids, center_xyz, radii, weight)] adds a soft radial
residual per vertex in mesh units. Use a scalar radius or one per vertex to
retain offsets. This is a two-sided fit, not a collision solver.
A view with curve=(ids, polyline_uv) fits the closest point on an open image
polyline. Interior projections slide along the segment. Use separate curves
for opposite lids and landmarks to anchor corners. Match weights to pixel
scale. The curve does not enforce ordering or coverage.

Optional surface_guard(candidate) receives a copy of each improving cage.
Return False to backtrack if the evaluated subdivision exceeds the allowed
budget relative to a fixed baseline. The caller supplies the evaluator and
must reinstall the returned positions after a rejected trial. Check
report.surface_rejections and status. No Blender evaluation runs by default.

### Independent displacement layers

regional_fit(neutral, triangles, fields, bounds=limits) accepts an ordered
mapping of names to Nx3 displacement arrays. Apply identity changes first
and expression changes second when identity should win. The solver tests
each layer at full weight, then halves its weight until all incident faces
pass inspect_surface relative to neutral. Earlier layers keep their weights.
The result contains positions and weights. Use evaluated coordinates to
inspect subdivision geometry. A pass on a fitted neutral mesh does not
certify its original rest shape, contact or intermediate animation poses.
Recheck after quantization or changing the modifier stack. Hair and other
attachments require their own binding when changing the resulting keys.

### Local sections, contraction and material response

Use tissue.section(x, y, line, knots) in authored local coordinates.
The section uses signed chart offsets, not geodesic distances.
tissue.contract returns displacement and activation for an oriented ellipsoid.
Activation can drive a fold profile or material mask. The local expansion
is an approximation, with no anatomical inference or dynamic simulation.
Use regional_fit to test the combined fields against a known baseline.

In Blender, blender_micro_surface.micro_surface connects the original
color output, object coordinates in metres and a scalar oil field to a
Principled shader. Set pigment_weight and spot_weight independently using
scalars or spatial mask sockets. Inspect the neck and temples separately
from the central face. Compare diffuse and grazing light close-ups before
adding pigment contrast, which can hide a lack of directional relief.

### Correcting a fitted likeness

projection.landmark_offsets(points, observations) estimates local XYZ offsets
from (camera, target_pixels - rendered_pixels, weight) triples, using
project_camera conventions. Supply aligned observations, mask hidden landmarks
with zero weight, and reserve an independent view to inspect the result.
Do not count a profile annotation copied from the front as independent evidence.
This linearization assumes fixed cameras. Reproject after perspective changes.
Check brow and lip shape separately from landmark position. A successful
geometric fit can still exaggerate a crease or flatten the lip contour.

### Registered multi-view feedback

Use projection.registered_offsets with (orthographic camera, current residual,
reference residual, confidence) per view. Remove pose separately against the
same anchors and divide each residual by its own camera scale first. Supply
the reference camera. The cutoff uses these normalized units. Missing pairs
and Boolean holdout entries contribute no displacement. Mean error describes
the input, so remeasure a fresh render for comparison. Exclude holdouts from
camera calibration as well. A smaller landmark error can accompany a worse
likeness. Compare with original frames outside the fit before replacing a base.

### Local multiview comparison

For a cropped reference strip, fit camera scale and translation on stable anchors
with fit_cameras before measuring offsets. Record assumed angles separately.
Render a neutral baseline through those cameras. Convert image offsets into
reference pixels before landmark_offsets and mask obscured observations per point.
Apply compact_handles only in the intended regions. Compare evaluated vertices
outside support, face orientation inside, and before/after renders with identical
lighting. A zero leakage check does not validate resemblance. Inspect brow creases
under soft light and check strand density at the lip corners in profile.

### Dense observations on fixed topology

Import track_vertices or patch_vertices and fuse_vertices from surface_edit.dense.
Install OpenCV in the offline fitting environment. Use one calibrated 3x4 camera
per pair of aligned grayscale uint8 images. Scale intrinsics to the native target
pixel grid. Supply per-vertex visibility from the evaluated mesh and foreground
occluders. Track the same vertex IDs across views. Patch search is integer-only
and intended for crops. The optical flow tracker supports fractional shifts.
Fuse observations separately per method. Only accepted offsets have independent
view directions and pass reprojection gating. Never interpret the other zero
offsets as measurements. Nearby vertices can sample the same pixel. Inspect
agreement and coverage before applying a deformation. Shared calibration bias,
hair edges and shading differences can pass geometric checks. Do not densify
a weak observation by counting interpolated mesh samples as independent matches.

### Curved interior edges

surface_edit.contours.trace_edge follows a supplied ordered seed in two registered
grayscale images (0–255). It searches along local normals and preserves contrast
polarity. Supply per-view visibility. fit_curve takes (camera, trace) pairs and
regularizes point-to-line offsets across neighboring samples. Use check_curve on a
separate view. The score is normal distance in pixels against a fixed image trace,
not a fresh render. Two normal constraints cannot fully recover 3D motion. Even
when the score improves, check for occlusion, repeated edges and view-dependent
silhouettes before transferring to a mesh. Sample density is not evidence density.

### Sliding mesh contours

Pass a view with camera, sliding (Nx2 target pixels), candidates (local vertex
IDs), boundary=False for a cut patch and max_distance in pixels to solve_joint.
Use consistently wound triangles. For orthographic cameras the first two rows
cross toward increasing depth. All supplied triangles participate in visibility.
Each evaluation reselects projected front/back transitions and the closest point
on each edge. Visibility is tested at that point, so partially covered segments
may be missed. This is intended for local patches. External hair and props need
their own visibility mask before targets enter the solve. Outliers above the
distance cap have constant loss and no force. Report raw distances separately
with sliding_edges. Use fixed curve tracks for painted features or creases that
do not form silhouettes.

### Local sections, curvature and normals

solve_joint accepts sections, curvatures and normals as iterables of
(rows, target, weight). Each sparse row blends rest mesh vertex IDs with
weights summing to one. section_rows(vertices, edges, origin, normal) returns
unordered edge crossings. Keep separate connected arcs apart. Sort samples
along each arc before building triples. Rows remain attached to the material
throughout the solve. This is not a moving plane intersection.

Section goals are XYZ per row. For curvature use three consecutive rows per
goal, with ordered nonzero chords. The vector is the difference of the two
unit tangents divided by their mean chord length. For oriented normals use
three rows per goal in triangle winding order. differential(triples, kind)
returns values and analytic derivatives for either differential goal. Tune
weights by mesh units (length, inverse length, dimensionless respectively).
Normals and curvature derived from a proposed mesh regularize that proposal.
They are not independent evidence of depth. Check untouched regions and
compare a fresh projection with the reference.

### Periodic section cages

Use section_cage.SectionCage.from_mesh(points, faces, levels, centers, count=48)
in local Y-up coordinates. Supply an XZ center per level or a shared center.
Use a segmented shell with one intended outer hit per ray. The outermost
intersection wins, so exclude appendages or pin affected arcs. For open
surfaces construct SectionCage(levels, centers, radii) explicitly.

Call cage.solve with solve_joint arguments. A calibrated view can include
directional=(vertex_ids, pixel_directions, scalar_targets). Targets are absolute
dot products with normalized screen directions. Supply independent observations
or explicit priors for unconstrained depth. Apply cage.transfer(points,
fit["positions"], mask=weights) to the high-resolution rest mesh. Mask unrelated
layers at equal angles and points beyond the end rings (clamped). Recheck the
full surface for distortion, since cage quality only covers its own triangles.

### Restoring appearance after a geometry fit

Start with the textured source and apply solved displacements only after checking evaluated vertex order and rest positions. Reattach short facial curves by sampling the displacement at each root and translating the whole strand. Keep the iris, cornea and pupil well on the same transform about the globe center. For atlas-based eyes inspect the active shader mask as well as material assignments. Isolate eyelid edits on a separate shape key, check triangle orientation and inspect the corneal clearance from an oblique view. Compare same-camera crops with fixed lighting. Check pupil direction, visible sclera on both sides, lid aperture and catchlight separately. Narrowing the lids can hide excess sclera while making an already squinting expression less accurate.

### Skin-only comparison

Duplicate the material and retain the original. Compare fixed-camera renders with identical light, hair, gaze and geometry. Store regional tint as a mesh attribute in rest space. Separate changes to pigment, fine relief and specular response so their effects can be isolated. Compare both cheeks before compensating a dark patch with albedo. Hair shadows change with pose. Avoid using high-contrast procedural pigment as a substitute for age lines or pore relief. A feature score can change under a shader swap even when every vertex stays fixed.

## Local topology operations in Blender

Use a private baked mesh in object mode. Add both the operators directory and
its surface_edit subdirectory to sys.path in Blender. This keeps SciPy optional.

- freeform.coons(bottom, top, left, right) constructs a quad patch bounded by
  four polylines. Opposite sides need matching counts and directions.
- freeform.smooth_loft(rings, steps) uses chord-spaced Hermite interpolation.
  Align ring seams and winding first. The third result is the linear rest cage.
- blender_topology.replace_patch removes the selected faces, reuses the existing
  boundary vertices, and samples the removed patch at rest coordinates.
  Supply the complete patch rim mapping in the same winding as the removed faces.
- blender_topology.adaptive_refine splits edges when length times
  (1 + curvature * dihedral radians + mean endpoint signal) exceeds target.
  A signal can encode normalized residuals or feature importance.
  A budget violation discards the edit. Subdivision alone preserves the
  piecewise-linear shape. Use a smooth construction for continuous profiles.

Example for a band with two existing boundary loops:

~~~python
from freeform import smooth_loft
from blender_topology import replace_patch, adaptive_refine
import numpy as np

p, faces, rest = smooth_loft(rings, steps=4)
rim = dict(enumerate(first_loop))
rim.update(enumerate(last_loop, start=len(p)-len(last_loop)))
info = replace_patch(mesh, face_ids, p, faces, rim, rest=rest, max_distance=tolerance)
signal = np.zeros(len(mesh.vertices))
signal[info["vertex_ids"]] = importance
adaptive_refine(mesh, target=edge_length, signal=signal, levels=2, budget=limit)
~~~

Return indices describe the mesh before further edits. Material indices come
from rest-face centroids. Keep UV seams and material borders aligned with new
edges. A face spanning two charts cannot represent the original discontinuity.
Point floats and deform weights use BMesh interpolation. Keep vertex-group
definitions on the object. This does not transfer shape keys, animation, or
external component bindings. Rebind external attachments after topology changes.
Check self-intersections and silhouette separately. Shared boundaries guarantee
positional continuity only. Run tests/check_blender_topology.py with Blender
factory startup and --python-exit-code 1.

## Multi-scale residual routing

In external Python, call surface_edit.residual_router.image_bands on a
registered grayscale render and reference (0 to 255). The four log-space
bands sum to log(image + 4). Base and texture should remain diagnostics
until lighting and reflectance are constrained. Frequency alone cannot
identify material or geometry.

For each independent camera and each intermediate band, use triangle_feedback
raster and pixels with the same camera and triangle winding. Feed visible
triangle vertex IDs, barycentrics, rendered-minus-target feature residuals,
pixel derivatives and consistently oriented unit vertex normals into
project_evidence. Mask occluded and untrusted pixels before scattering.
Pass one evidence array per camera to route_surface with scale and limit
in mesh units. The result provides a clipped normal correction, a refinement
signal and support diagnostics. Sign agreement is a heuristic. Repeated
views and shared shadows can produce a false consensus.

Use the result as a soft constraint, then evaluate protected features and
independent views before accepting a candidate. To localize adaptive_refine,
set signal_only=True and zero the signal outside the trusted region. Splits
do not recover missing geometry by themselves. Recompute evidence before
solving on a changed topology.

## Local inverse shading (optional external Python)

Install mitsuba==3.9.1 in the external Python environment. This also installs
Dr.Jit. Import surface_edit.inverse_shading.fit_shading with operators on sys.path.
The default CUDA AD backend needs a compatible NVIDIA driver. Use llvm_ad_rgb
only if the LLVM runtime is installed. No dependency is added to Blender.

Collect registered visible points across views. Supply an array dictionary with
p (metres), n (unit normals), view (unit direction toward camera), base and target
(log RGB), each Nx3. weight is N. dp, dn and image_jacobian are Nx3xK derivatives
of point position, normal and sampled target log RGB against K shape controls.
Pass lights as (position_in_metres, relative_power) pairs in the same local frame.
The implementation uses Mitsuba GGX and Dr.Jit reverse differentiation of a
softened direct light model around the supplied baseline. Visibility is fixed.
Cast shadows, indirect light, SSS and camera response are not jointly recovered.

The look and joint outputs are ordered log gains for RGB tint, roughness and
per-light power, then linear deformation coefficients. Exponentiate only the
gains. Check for clipped parameters. Render both candidates in the final engine
with identical cameras and samples. Evaluate reserved regions and shape retention
independently from training loss. A gain in pixel fidelity need not improve likeness.

## Spatial material fitting with projective path replay

Use external Python with Mitsuba 3.9.1, Dr.Jit 1.5.0, SciPy and NumPy.
Select cuda_ad_rgb before constructing objects. Import surface_edit.path_fit.
Build a mesh with mesh_object and skin_layer. Supply raw linear H x W x C
fields named color (RGB), alpha (GGX alpha), specular (blend factor), normal
(tangent normals encoded in [0,1]). Use an unwrapped chart, splitting vertices
at discontinuous UVs. The first atlas row corresponds to v=0. The current
update bounds assume midrange reflectance, alpha above .095 and specular
between .023 and .977.

Call path_fit(mi, scene, views, fields, axis, uv, shape='head', lights=keys).
Each view contains a perspective sensor, a desired H x W x 3 log-radiance
change relative to a baseline path render, and nonnegative H x W weights.
Check actual camera renders and exclude occluders absent from the scene.
Use sample_border for moving geometry. Supply per-vertex displacement axes
with zero vectors in protected areas and exact radiance parameter names.
The shared atlas and power gains receive PRB gradients from every camera.
The default maximum path depth is four. The integrator estimates continuous,
primary and indirect visibility gradients. It does not infer missing BSDFs
or jointly optimize camera poses. The result includes absolute point positions,
fields, emitter values and a per-view objective history.

Before export, check triangle orientation and component contacts. Blender's
blender_atlas.apply_fields samples atlas corrections into named point attributes
on a mesh with the original point order. Pass original coordinates, triangle
indices and a local-to-world direction matrix along with the initial material
values. Preserve the original procedural nodes and use a separate displacement
shape key. GGX alpha maps to a roughness ratio using the square root. Transfer
to Principled is approximate. Compare held-out regions with global exposure
removed, and retain the original render as a control.

### Geometry first

Use `GraphLevel(spacing, rigidity, damping, iterations, step)` in descending
mesh units. `fit_graph(rest, triangles, system, levels, initial=prior,
mobility=mask, guard={"repair_steps": 16})` takes a callback
`system(current, level_index) -> (J, rhs)` with columns in interleaved XYZ
order. `view_system(current, triangles, observations, contours, sections=...)`
assembles this from fixed cameras, surface landmarks, visible sliding contours
and directed patch sections. Sections require eligible edges, choose the
outermost intersection, and omit lines without hits. Use `section_matches`
to count hits. Exclude unrelated sheets, neck and occluders. The prior and
all snapshots are absolute positions. Inspect on held-out landmarks too.

Keep `system` deterministic within a level. After local repairs, the solver
reprojects the trial mesh and shortens steps with higher residual norm,
invalid depth, missing contours or fewer residual rows. Row counts alone
cannot detect one sample replacing another. Check section IDs for such
changes. The log records `residual` before the step, `accepted_residual`
after it and `scale` (zero stops the level). Compare values within one level
when weights or cutoffs vary by level.

Each level builds geodesic graph influences, and penalizes edge changes after
fitting proper local rotations. The guard checks signed projected area and
edge ratios against rest. Set repair_steps above zero for large translations
on fine meshes. This smooths only the offending displacement field before
local backtracking. Zero uses pure backtracking for reproducibility. Monitor
limited vertex counts and verify eye and lip contact separately. Bounds do
not prevent self-intersections. Use a control cage for dense meshes.

Use `blender_snapshot.exclusive_stages` for dedicated Blender meshes holding
absolute shape snapshots relative to Basis. It drives mutually exclusive
keys and checks evaluated coordinates with modifiers temporarily disabled.
Bind it before the first render or save. Setting the desired key to one
does not deactivate other keys. After setting the integer `Stage`, call
`obj.update_tag()` and update the view layer. Use the same calibrated
cameras and lighting for both meshes when comparing shapes. Separately
report each mesh's reprojection with its original cameras.

To continue with Mitsuba after registration, seed the scene from the final
vertices, recompute normals and image residuals, then pass e.g.
`phases=[(4, ("geometry",)), (6, ("material", "light")), (3, ("geometry",
"material", "light"))]` to `path_fit`. Only supplied emitter keys can move.
The schedule replaces iterations. Omit appearance phases for a geometry-only
study. Photometric geometry updates are normal offsets, independent of the
graph solve. Apply the mesh guard before exporting new offsets.

### Cross-topology appearance transfer (Blender)

Use `blender_rebind.SurfaceSampler(vertices, triangles)` on a registered,
consistently oriented source. Supply an explicit rest-space alignment for
each target region. Cache `bind(anchors)` once for all point fields and
use `sample(binding, values)` for each field. Transport vector fields to
the new coordinate frame separately. Geometry is unchanged. Check semantic
boundaries where separate sheets lie close together. Set max_distance in
the same units as the input coordinates to reject bad matches.

For strands, build another sampler on the evaluated target. Pass aligned
NxKx3 paths to `rebind`. A fade fraction below one preserves the tips.
The default translates the entire path. Signed clearance follows the smooth
surface normal. This produces a static placement. It does not resolve
collisions along the shaft or install a live deformation binding. Preserve
the editable source and verify exported surface positions, cameras and roots.

For an unchanged triangle index buffer use `source.transport(target, paths,
max_distance=limit)` on the original curves. This carries each root to
the same barycentric coordinates on the evaluated target and rotates the
strand by the shortest rotation between smooth normals. The default retains
strand lengths and root offsets. For long locks, `fade=0.3` blends back
to the original path over the first 30 percent of its arc length. The blend
may change lengths. Use one coordinate system, group equal point counts,
and start from the original paths for every comparison. Recheck root gaps
after reopening the scene. Free ends can still intersect nearby geometry.

### Diagnose a drifting oblique contour

Seed `bundle_fit` with scaled orthographic cameras. Let it estimate inverse
distance for perspective. Pass the fitted cameras
and the same reliable landmarks into `view_system` alongside sections. A
zero-weight landmark, contour or section sample may have missing pixels.
Mask inferred or obscured borders before matching. Section derivatives include
sliding of the intersection along a sloping projected edge, assuming the
selected edge stays fixed.

To bound drift, pass `checks=[(obs, tolerance_px)]` to `fit_graph`. Each
`obs` is one landmark tuple from `view_system`. Group by view or region.
The tolerance bounds the increase in weighted pixel RMS from the guarded
initial mesh across all levels. Checks only shorten or reject proposals.
Include anchors in the solve to influence its direction. With checks, history
also records per-group `initial_rms` and `accepted_rms`. Reserve separate
points for independent evaluation.

For the same oblique view, report both the silhouette residual and the
projected distance from a visible internal feature to that edge.
Mark inferred borders under hair separately. Use comparable landmarks and
check gaze before interpreting a projected pupil as a camera anchor.
For a suspicious contour sample, store its final edge IDs and interpolation
weight and evaluate that same material point through every geometry stage.
Track lateral and forward displacement separately from the moving extremum.
A silhouette may fit while the interior drifts. Check camera registration
against inner landmarks before transferring a far-side contour to both
cheeks. A midsagittal profile alone cannot constrain lateral tissue depth.

If a free graph improves the global score while a region deteriorates, use
the existing staged camera fit before changing graph weights. For example,
with a basis shaped (vertices, 3, modes) and corresponding landmark IDs:

```python
layers = [basis[ids, :, :split], basis[ids, :, split:]]
stages = bundle_fit(rest[ids], seeds, centers, xy, weights, layers,
                    distance=distance, pixel_sigma=pixel_sigma)
cameras, coefficients = stages[-1]
initial = rest + basis @ coefficients
```

Evaluate each stage on the same unused points by region and view. Pair each
camera snapshot with its own coefficients. Watch inverse distance
(`np.linalg.norm(cameras[:, 2, :3], axis=1)`) as more shape modes are released.
If it changes appreciably, the early cameras may be absorbing missing shape.
Choose a stage on separate validation data before freezing its cameras for
`fit_graph`. Keep the final test view out of stage selection. A larger basis
can overfit noisy correspondences. Known cameras and known mesh displacements
in synthetic checks isolate calibration errors from local solver errors.

### Surface labels from registered views

Use `semantic_render.surface_labels(points, faces, views, classes, front_sign=-1)`
for outward winding with image Y down and the usual positive camera depth.
Check the projected winding on a known visible patch first. Use each view's
calibrated matrix, integer label plane and confidence map together. Omit
occluders and unknown classes from the class list. The depth test includes
all supplied geometry, then rejects opposite-facing hits. This matters for
open shells, where an aperture can expose the back of the mesh.

Inspect both `support` and `probability`. A tiny visible sliver can be pure
but poorly supported. Bound the edit region separately and keep unobserved
patches fixed. For two distinct margins use `label_spans` on each component
separately. Preserve one-to-one ring correspondence when mirroring points.

### Local relief on a registered surface

Use `blender_patch.refine_patch` on a baked copy before solving narrow folds.
Keep the source skin and component IDs. In a local metric chart, supply
`tissue.compression_fold` with a centerline, two shoulder widths per station
and the depth of the underlying surface. Combine its lateral compression
and normal displacement with other offsets in rest space. Keep contact
rings fixed and feather displacements before the boundary. The operator
approximates a fold and does not simulate muscles or enforce contact.

For close-spaced samples, `local_guard(..., repair_steps=12)` diffuses
outliers and tapers excessive strain over a geodesic neighborhood sized
by the proposed motion. Check both the edge limits and face normals with
`inspect_surface`. Verify the fitted camera after loading the saved file.
For static unparented cameras imported via Blender libraries, use
`blender_snapshot.copy_static_camera` before comparing projected landmarks.

## Open regions and adaptive surface fitting

Use any region names. An agent can supply points, strokes, polygons or external
soft masks without a segmentation checkpoint. Overlaps are independent. A
parent groups labels without clipping its children. Send `atlas.summary(key)`
and `summarize(layers, selection)` to the agent and keep dense data on disk.
Install OpenEXR 3.5.x for EXR input and opencv-python-headless for prompts
and local tracking in the external Python environment.

Run the capture script from the operators directory in a disposable background
Blender process. Use a Cycles scene with local editable objects and materials,
an empty output directory and the names of actual cameras. The script changes
pass indices in memory and exits without saving the scene.

```sh
blender -b source.blend --python-exit-code 1 -P surface_edit/blender_observe.py -- observations front oblique --size 724 724 --samples 8
```

The manifest maps names to IDs and cameras to multilayer EXRs. Object and
material IDs are hard samples, so exclude ambiguous translucent edges.
Read linear Combined, diffuse and glossy passes for appearance diagnostics.
Position is world XYZ. Use the evaluated triangles in the same world space.
Pixel coordinates start at the center of the top-left pixel. When using
`box=(x0,y0,x1,y1)`, all prompts and targets must use the returned local grid.

```python
from surface_edit import (GraphLevel, Regions, fit_regions, mark,
                          observe_vertices, read_passes, summarize)

def solve(V, F, object_name, strokes, targets, confidence, spacing, tolerance):
    atlas = Regions(len(V), F)
    atlas.define("ridge")
    matches = []
    for view, points in strokes.items():
        layers = read_passes("observations", view,
                             ["Position", "Object Index", "Normal", "Diffuse Color"])
        visible = layers["Object Index"] == layers["objects"][object_name]
        hits = observe_vertices(V, F, layers, visible=visible, tolerance=tolerance)
        mask = mark(visible.shape, points, kind="curve", radius=10, feather=4)
        print(summarize(layers, mask > .5))
        atlas.record("ridge", view, hits, mask)
        matches.append((hits, targets[view], confidence[view]))
    atlas.save("regions.npz")
    print(atlas.summary("ridge"))
    levels = [GraphLevel(spacing * s, .25, .15, 3) for s in (4, 2, 1)]
    return fit_regions(V, F, atlas, "ridge", matches, levels)
```

Each target is an H by W by 2 map of absolute destination pixels for registered
source pixels. Use NaN for missing matches, confidence in [0, 1], and at least
two views with parallax. For small displacements in comparable grayscale
uint8 images, `match_pixels(hits, src, dst, source_region=a, target_region=b)`
returns a match tuple using reciprocal optical flow. Large pose or lighting
changes require separate registration. Use `observe(V, F, camera, shape,
visible=mask)` for triangle samples without a world-position pass.

Recording the same view replaces its vote. A zero mask is negative evidence,
zero confidence is unknown. Reload votes with `Regions.load(path, len(V), F)`
on the same topology. Recompute hits and matches after geometry, camera or
visibility changes. Spacing and XYZ tolerance use mesh units. Finer graph
controls follow residuals along the surface while retaining triangle indices.
Check `result["report"]["status"]` before using `result["positions"]`.
Unsupported or inconsistent vertices stay fixed. A rejected trial returns the
input positions. Reprojection improvement alone cannot certify likeness.

## Automatic cross-view reference tracks

Use `match_surface` to replace manually supplied destination maps and confidence
in the example above. This path needs at least two registered views and the
subpixel hits from `observe_vertices`. Each rendered image and its corresponding
reference use the same calibrated camera grid. Use grayscale uint8 arrays.
The scene and reference masks can come from independent segmentation sources.
Zero excludes pixels. Omit the optional masks for full image support.

```python
from surface_edit import TrackView, match_surface, track_figure, fit_regions

# hits, rendered, references and masks are dictionaries keyed by view name.
views = {
    key: TrackView(hits[key], rendered[key], references[key],
                   source_region=visible[key], target_region=masks[key])
    for key in hits
}
tracks = match_surface(V, F, views, selection=atlas.field("ridge")["value"] > 0)
print(tracks["report"])
tables = {name: match.table() for name, match in zip(views, tracks["matches"])}
track_figure(references, tables).savefig("confidence.png", dpi=140)
fit = fit_regions(V, F, atlas, "ridge", tracks["matches"], levels)
print(fit["report"])
```

By default at least one view in a pair must anchor the rendered surface to local
reference texture by reciprocal optical flow. The second view can have a textureless
render. Search its reference along the calibrated epipolar line, warp the
patch by the mesh tangent plane, then match in reverse. Reject ambiguous
peaks, excessive foreshortening, low parallax and inconsistent reprojections.
The strongest pair per vertex supplies the triangulation. Additional cameras
contribute only independent observations consistent with it.

`radius` (2–12), `travel` (4–24), `cycle` and `tolerance` are in pixels.
`min_angle` uses degrees. Confidence is a relative quality weight in [0, 1],
combining visibility, correlation, peak separation, cycle error, parallax and
reprojection agreement. It is not a calibrated probability of identity.
Each table contains the vertex index, source x/y, destination x/y and weight.
The report counts unique accepted vertices. Neighboring subpixel vertices can
describe the same patch. Check spatial coverage in addition to the count.

By default `fit_regions` limits local face-normal turns to 60 degrees for
automatic tracks. Override via `guard={"min_normal_dot": ...}` when needed.
Unsupported geometry stays fixed. Recompute tracking after changing the mesh.
Large appearance differences or occlusion can leave entire regions empty.
Use independent landmarks or contour constraints there. Reduce the working
set with a registered crop or a boolean vertex selection.

### Optional dense features and bounded propagation

Supply a pair of `FeatureGrid` objects per camera to add local feature matches
where optical flow has no reliable anchor. Each grid holds a finite HWC array
spanning the full registered frame. Both grids in one pair must use the same
resolution, channels and encoder. Region dictionaries use the same names
across views and contain soft masks in [0, 1]. Omit both dictionaries for
unlabeled descriptors. Use `region_alignment(a, b)` on equally sized masks to
inspect region translation in mask pixels. Area changes and inconsistent
marginal quantiles reduce region reliability. Region evidence can veto or
downweight a feature match. Labels alone never generate a point.

```python
from dataclasses import replace
from surface_edit import FeatureGrid

for key in views:
    pair = (FeatureGrid(render_features[key], render_regions[key]),
            FeatureGrid(reference_features[key], reference_regions[key]))
    views[key] = replace(views[key], features=pair)
tracks = match_surface(V, F, views)
fit = fit_regions(V, F, atlas, "ridge", tracks["matches"], levels,
                  propagation=dict(radius=radius_in_mesh_units,
                                   domain=tracks["domain"], region_ids=vertex_labels))
tables = {name: m.table() for name, m in zip(views, tracks["matches"])}
support = {name: h.uv[fit["propagated"][h.ids[:, 0]]] for name, h in hits.items()}
track_figure(rendered, tables, propagated=support).savefig("support.png")
```

For a trusted local ONNX model, install optional packages `onnx` and
`onnxruntime`. `feature_session(path, tensor_name)` exposes a float NCHW
intermediate in memory. Supply the encoder's own input normalization, then
convert its output with `session.run([tensor_name], inputs)[0][0].transpose(1,2,0)`.
No model is downloaded or loaded during normal operator import.

Feature search uses mutual local maxima with subcell correction. Reference
patches still need independent reciprocal verification. Read `feature_seeded`
for the winning anchor origin. These are correlated samples of coarse grids,
not independent subpixel measurements. Inspect `semantic_veto` and spatial
coverage before accepting a result.

Propagation is opt-in for vertex tracks. It extends graph control weights
within a geodesic radius, limited by multiview support, the supplied domain,
pins, conflicting measurements, integer region boundaries and adjacent
vertex-normal cosine (`min_cos`, default 0.7). All incident triangles remain
in the strain and safety checks. `fit["direct"]` marks supported vertices.
`fit["propagated"]` marks additional moved vertices. No new measurements
are added to the reprojection objective. Plot propagated positions on source
renders only. A large propagated area does not establish reconstruction accuracy.

### Relative depth and normal priors

Use `estimate_relief` when texture matches leave gaps. Each view takes visible
vertex hits, a registered H×W forward-depth image, H×W×3 camera normals in
right/down/away coordinates and a confidence mask. Depth increases away from
the camera. The default estimates one positive scale and shift per view on
the original mesh. Optionally set `calibration` to a trusted mask separate from
the movable regions. With `relative=False`, supply world position dotted with
the camera's forward axis, in mesh units. A ray length or raw inverse depth
needs conversion first.

```python
from surface_edit import GeometryView, estimate_relief, fit_relief, moge_geometry

def predict(session, image, hits, visible_probability):
    # Dynamic MoGe-2 ONNX export with image and num_tokens inputs.
    fields = moge_geometry(session, image, mirror=True)
    fields["confidence"] *= visible_probability
    return GeometryView(hits, **fields)

# Build training_views separately from the reserved camera and its anchors.
prior = estimate_relief(V, F, training_views, tolerance=agreement_distance,
                        max_offset=max_distance)
result = fit_relief(V, F, prior, levels, regions=vertex_masks, limit=max_step,
                    matches=training_tracks, pins=locked, holdout=reserved_view)
print(prior.report, result["report"])
```

No weights ship with these operators. `moge_geometry` is optional and expects
an existing ONNX Runtime session and RGB uint8 input. The raw affine point
map provides relative depth. Mirror agreement downweights unstable normals.
The model mask alone does not distinguish an occluder from the subject.
Consult the [upstream model notes](https://github.com/microsoft/MoGe) before
choosing weights. Other predictors can supply `GeometryView` directly.

The strongest agreeing pair supplies a local point-to-plane target. The fit
combines area-weighted regional means, individual surface distances, analytic
triangle-normal derivatives and optional vertex tracks. Region masks are
named vertex weights in [0,1]. All distance controls use mesh units. Confidence
is a relative prior, never an independently measured correspondence.

Keep the update small. Reobserve after each accepted change. An optional
holdout must have a distinct camera center and stay out of training and
anchor generation. It compares regional residuals only where the trial moved
visible vertices, using fixed calibration and visibility. Insufficient distinct
pixels (default 12) or increased error beyond `holdout_tolerance` (default 0)
return unchanged positions and `holdout_rejected`. Read the per-region reasons
under `report["holdout"]`. A lower error against estimated depth does not
establish physical accuracy or identity.

### Independent observed surface and topology transfer

This offline path needs NumPy, SciPy and scikit-image for zero-set extraction.
The optional automatic tie finder uses OpenCV SIFT. No model or canonical
mesh is loaded by registration or fusion.

```python
from operators.surface_edit import (
    DepthMap, match_depth_views, register_depths, reconstruct_target, transfer_topology,
)

views = {key: DepthMap(cameras[key], depth[key], normals[key], masks[key])
         for key in cameras}
tracks = match_depth_views(views, grayscale)
reg = register_depths(views, tracks, tolerance=depth_noise, pixel_sigma=3.)
target = reconstruct_target(reg, voxel=spacing, truncation=band, screen=length)
fit = transfer_topology(V, F, target, levels, regions=regions, pins=pins,
                        limit=max_step, radius=search_radius,
                        detail_guard=(detail_scale, allowed_fine_rms))
```

* Input cameras are approximate 3x4 world-to-pixel matrices. Axes are right,
  down and away. Depth is affine in axial distance, increasing away from the
  camera. Normals use camera coordinates. Mask each occluder before fusion.
  Supply a positive initial `DepthMap.scale` for flat fields or when the world
  origin is outside the camera's projectable half-space.
* Inspect automatic ties. A supplied table maps each view to matching Nx2
  pixel coordinates with NaN pairs at missing observations. Use physical
  points visible in at least two distinct views. Silhouettes can slide.
  Registration keeps intrinsics and the first pose fixed, refining relative
  rotations, image-plane shifts, positive depth scales and offsets. The seed
  rig supplies the coordinate system and scale. Reprojection error measures
  tie consistency only.
* Each view uses sparse normal integration, depth screening and triangulated
  anchors. Larger `screen` gives normals more influence. The weighted
  truncated signed distance field is contoured inside observed cells only.
  Use a band at least twice the voxel size. Check for sheets, holes and
  inconsistent normals in the resulting open mesh. The support count is
  local camera agreement. Disagreement near occlusions can leave lateral
  surfaces unobserved even with excellent frontal coverage.
* The source must already share the target frame. Transfer fits the supplied
  connectivity to compatible local planes using the existing guarded graph
  fit. The default needs two supporting views. The returned positions retain
  source indexing, so existing UVs and vertex weights can stay on the source.
  Check attachments separately. This call does not refit a skeleton.
* Inspect per-region coverage, especially at outlines, and check projected
  envelopes separately from fitted plane errors. `transfer_detail_error`
  measures area-weighted high-frequency displacement on incident triangles.
  An optional `detail_guard` returns the original positions with
  `detail_rejected` if this RMS exceeds the supplied budget. Both guard
  arguments and all geometric distances are in world units. No automatic
  likeness test is implied.

### Shared surface, visible outlines and multiscale transfer

For a patch whose connectivity is known, `reconstruct_sheet` fits a common
surface to registered depth and normal fields. Supply an outward-wound domain
such as a plane or an open cylinder in scene coordinates. Each vertex moves
along one supplied axis or its original normal. The domain chooses the
connectivity and must cover the subject. It cannot discover holes, overhangs
along a search axis, or hidden anatomy. Keep the TSDF path for unknown topology.

```python
from operators.surface_edit import Outline, reconstruct_sheet, transfer_multiscale

rim = Outline.from_mask(reg["views"][key].camera, visible_mask, visible_rows,
                        side="left")
result = reconstruct_sheet(reg, domain, triangles, sheet_scales,
                           outlines=[rim], tolerance=depth_noise,
                           limit=domain_travel, screen=screen_length)
fit = transfer_multiscale(V, F, result["target"], transfer_scales,
                          outlines=[rim], regions=editable, pins=locked,
                          radius=reach, limit=travel,
                          detail_guard=(length, fine_rms_budget))
```

* Use ordered, visible silhouette samples. `from_mask` takes a boolean
  mask and increasing integer image rows, omitting empty rows and cropped
  extremes. Exclude boundaries caused by other objects. For arbitrary scan
  directions supply `Outline(camera, xy, outward, weights, eligible)`.
  Eligibility restricts candidate edges to a boolean vertex set on that
  specific mesh. Rebuild it when connectivity changes. The outermost
  crossing is recomputed on each iteration with perspective interpolation.
* Every visible camera contributes to the same unknowns with depth-plane
  and normal-gradient residuals. The solver rechecks visibility against
  the current triangles. Low support includes regularized extrapolation.
  A single connected domain does not establish correct depth or coverage.
* Both schedules are strictly decreasing positive lengths in world units.
  Each refit recomputes correspondences, shrinking the transfer radius and
  penalizing bending of the total displacement. The default transfer needs
  two supporting views for plane evidence. Silhouette forces and smoothness
  can move other vertices within editable regions. Pin areas that must stay
  fixed. The support array records direct plane evidence, not every move.
* Inspect history for backtracking, isolated vertices and stalled scales.
  Small sets of overstrained vertices are frozen during a local re-solve,
  then the entire patch is checked again. The optional detail guard selects
  the finest passing band or restores the original. Compare absolute motion,
  fine displacement, and outline residuals by view. Tiny steps alone can
  explain apparently low noise. Interleaved scanlines use the same image
  and cannot substitute for a held-out camera.

### Offline ablation checks

Use `surface_edit.ablation` with OpenCV for measurement only. Build a
`view_buffer(vertices, faces, camera, mask)` per view with a Boolean visible
support mask. `cross_project(src, dst, tolerance)` returns a destination-to-source
OpenCV remap and its valid pixels. Tolerance uses world units. Keep the mask
when displaying or comparing images. `band_residual` reports log-intensity
disagreement, which can include lighting, occlusion, registration and texture.
`exchange` returns two opposite 8-bit regional swaps in a common pixel frame.
Use a separate angle for scoring and keep both signs of the intervention.

For a synthetic test with corresponding vertices, `surface_error` measures
point error, absolute displacement along the reference normal and normal
angle (median and 95th percentile). Use a separate camera for depth evaluation.
Specify the model scale explicitly. Surface agreement can conceal tangential
slip and poor normal recovery.

The sheet and transfer histories record the bounded maximum requested step
before damping, initial invalid triangle and edge counts at the first trial,
and accepted step. Compare these against isolation, backtracking and
`guard_stalled`. A small accepted step with many invalid faces can indicate
inconsistent observations. Hold calibration, anchor tracks and confidence
fixed, then vary depth and normals independently before changing guard limits.
Run `tests/check_ablation.py` and `tests/check_sheet.py` with the source root
on PYTHONPATH.

### Calibrated local fusion (optional)

Use a registered view dictionary in one world frame. Image keys must match
the registered cameras, with 2-D uint8 grayscale arrays in exactly the depth
map crop. Reuse the same grayscale arrays used for track matching.

```python
from operators.surface_edit import match_depth_views, register_depths, reconstruct_sheet

tracks = match_depth_views(views, gray)
reg = register_depths(views, tracks, tolerance=noise)
fit = reconstruct_sheet(reg, vertices, faces, scales, tolerance=noise,
                        limit=travel, images=gray)
print(fit["fusion"], fit["history"])
```

* With images, local calibration and local backtracking are enabled. With
  depth maps alone, pass `fusion=True` to request local calibration and
  robust inter-view weighting. Omitting both options keeps the original
  metric path. To feed locally calibrated maps into TSDF reconstruction,
  use `calibrate_depths(reg, tolerance=noise)` once before `reconstruct_target`.
  Do not apply both standalone and automatic calibration to the same maps.
* Anchor confidence depends on reprojection, ray separation and support.
  The local positive scale and bias are fitted inside each connected mask
  component. Sparse or disconnected coverage limits their reliability.
  Patch matching sweeps the initial tangent planes, so it assumes the target
  lies within travel on each axis. Reject misleading occlusions with the
  input confidence masks. Specular light, repeated texture and mismatched
  cameras can still give false matches. More views need not improve a fit.
* `local_steps=True` is also available on `transfer_multiscale`. Hard area,
  edge and winding checks remain active. A large conflict can use per-vertex
  steps, subject to a quadratic descent check and final surface inspection.
  Never infer observation accuracy from a larger step. Inspect normal change,
  confidence and independent views. Reported normal changes are relative to
  the initial mesh, not an estimate of unknown truth.
* Optional `motion_scale` in mesh units diffuses the final XYZ displacement,
  preserving detail present in the rest mesh. It can remove real fine motion
  or weaken outline adherence. Explicit axes are reapplied, travel is capped,
  triangles are rechecked, and support is recomputed. Otherwise the default
  is unfiltered. Guard checks do not prove absence of global intersections.
* Regression controls live in `tests/check_depth_fusion.py`. They use
  synthetic planes, contradictory steps, invalid or missing tracks, separated
  masks, textureless views and a noisy deformation over a sharp fold.

### Camera and surface controls (experimental)

For calibrated input in the correct crop, lock all projection matrices.
A small `pose_sigma` limits rotation but still allows image-plane shifts.

```python
reg = register_depths(views, tracks, tolerance=noise, fixed_cameras=True)
fit = reconstruct_sheet(reg, domain, triangles, scales,
    tolerance=noise, limit=travel, images=gray,
    consensus=True, vector_motion=True, adaptive_detail=True)
```

These controls are opt-in and can be evaluated independently.

* `consensus` requires grayscale images. It reduces short-baseline leverage,
  caps incident pair weight per camera and abstains on split depth votes.
  Shared systematic errors can still survive.
* `vector_motion` solves coupled XYZ displacement with a Euclidean travel
  cap and bending cost on displacement. Stereo still measures along initial
  axes. Tangential motion follows continuity, planes, normal gradients and
  optional outlines. It does not identify physical point tracks. Incompatible
  with explicit `axes`. Check `fit["tangential_peak"]` in world units.
* `adaptive_detail` requires stereo. Fine levels use stronger bending costs
  where few cameras or weak texture support the match. Inspect per-vertex
  `fit["detail_trust"]`. This can underfit a foreshortened silhouette.
* For a held-out camera use
  `ablation.profile_error((ref, ref_f), (q, f), camera, rows, side="right")`.
  Meshes may differ in topology. Check missing counts as well as absolute
  median/P95. Negative signed pixels indicate an inward bias. Keep this
  view separate from outlines used to fit. Depth can improve while the
  profile regresses.

See `tests/check_surface_consensus.py` for camera drift, correlated and
contradictory pairs, pinned XYZ travel, outline motion and missing rows.

### Profile extrema and curvature

```python
from operators.surface_edit import Outline, ProfileFeatures

curve = Outline.from_mask(
    camera, visible_mask, rows, side="right", weights=confidence,
    pixel_edges=True, features=ProfileFeatures(span_px=6, prominence_px=1),
)
# Pass outlines=[curve] to reconstruct_sheet or transfer_multiscale.
```

Use ordered, evenly spaced parallel scanlines on a visible outer boundary.
`pixel_edges=True` places the crossing halfway between the last foreground
pixel center and the adjacent background pixel. Leave it off for legacy
pixel-center targets. Supply zero weights for occlusions and cropped rows.
For internal features, isolate the intended patch with `eligible` and provide
a target for that patch. A silhouette alone cannot observe hidden structure.

With features omitted the outline uses position only. With features enabled,
each linearization reselects the visible edge, differentiates its sliding
intersection, and measures both profiles with the same short smoothing
kernel. `span_px` sets the half-width of a local window. `prominence_px`
rejects shallow target extrema. `extrema` weights soft peak/valley heights
and locations, and `curvature` weights planar curvature vectors scaled by
the squared span. Either weight can be zero. No differential spans missing
or disabled samples. Short runs retain only ordinary position constraints.
Check `outline_rows`, `extrema_rows`, and `curvature_rows` in history.
A large span can suppress a narrow feature. These terms can amplify mask
errors or bias another view. Compare position alone against the combined
fit on an independent camera. The counts are residual rows, not landmarks.

See `tests/check_profile_features.py` for finite differences through a moving
perspective crossing, missing pixels, and an end-to-end XYZ solve.

### Internal material curves

Use local texture tracking when comparable source renders and target images
share a camera and crop per view. The source must be the original domain
used by the solve. Use dense raster hits, not a sparse vertex pass.

```python
from operators.surface_edit import (
    observe, TrackView, track_internal_curves, ProfileFeatures, reconstruct_sheet,
)
views = {}
for key, v in reg["views"].items():
    hits = observe(rest, triangles, v.camera, gray[key].shape, visible=visible[key])
    views[key] = TrackView(hits, rendered_gray[key], gray[key],
                           target_region=target_mask[key])
curves = track_internal_curves(rest, triangles, views, anchor, strokes,
                               features=ProfileFeatures(span_px=4))
fit = reconstruct_sheet(reg, rest, triangles, scales, images=gray,
                        vector_motion=True, tolerance=noise, limit=travel,
                        internal_curves=curves.values())
```

`strokes` maps user-defined names to ordered polylines in the source
anchor image (x,y pixels). Draw on the rest render, not the target.
Raster hits bind each sample to a source triangle. Forward/backward
optical flow and multi-camera reprojection gate observations before
fitting. Input grayscale images are uint8. Supply clean masks to avoid
occluding layers. Check `curve.support >= 2` per stroke. Zero-support rows
are unobserved, including missing raster hits with placeholder coordinates.
When evaluating against truth, retain unsupported samples with valid
source bindings and report coverage. Do not score placeholder positions.

Default point residuals tie the same material locations to all accepted
views. Optional profile terms act on projected curves, using ordered
monotone runs only. Sharp reversals, gaps and short spans limit the
available derivatives. Use `curve_strength` to weight the group relative
to depth and outlines. Compare with features omitted. A low tracking error
can coexist with a higher held-out depth error. Curves provide extra
constraints but do not inflate the target's dense depth support.

This local method assumes comparable texture and moderate motion. Mesh
visibility is checked at binding, not recomputed for each trial. Repeated
texture, large occlusion changes and different identities can defeat the
match. It does not segment features or infer a hidden eyelid or eyeball.
`ablation.material_error` separates Euclidean, tangent and normal distances
given known correspondences and reference normals. Regression cases are in
`tests/check_internal_curves.py`.

### Material cross sections and continuous local correction

Use the same registered source views and curves as above. All distances
below are in mesh units. Set the half-width to the physical extent of
the feature. The example uses the median edge length as a starting scale.

```python
from operators.surface_edit import track_curve_sections, refine_curve_sections

h = np.median(np.linalg.norm(rest[triangles[:, 1]] - rest[triangles[:, 0]], axis=1))
cuts = track_curve_sections(rest, triangles, views, curves.values(),
                            width=3*h, samples=6)
local = refine_curve_sections(rest, triangles, cuts, [3*h, 1.5*h, h],
                              initial=fit["target"].vertices,
                              falloff=5*h, limit=h)
updated = local["positions"]
```

Alternatively pass `curve_sections=cuts` to `reconstruct_sheet` to fit
jointly with camera, depth, and silhouette evidence. The joint mode has
global support. Use `vector_motion=True` for tangential corrections.
Local refinement starts from the optional estimate and limits the added
correction. The original positions and triangle order must still match
the tracked source. Supply `pins` for hard locks. Cotangent bending and
membrane energies couple the displacement of adjacent vertices. A smooth
geodesic falloff beyond the supporting triangles restricts propagation.
`mobility` is distinct from direct measurement weight (`observed`).

Frame columns are along-stroke, cross-stroke, and outward normal. Each
cut follows adjacent triangles until a boundary or a projected fold.
`offset` is projected distance, not surface arc length. Sample weights
include a physical area factor. The fitted signal is displacement in this
frame; `cuts.profile(scale)` uses a local linear fit over valid intervals.
Missing votes split profiles. Compare `cuts.confidence > 0` with all
samples. An entire unsupported cut set cannot drive a local solve.
Use source/target masks for occlusions. This assumes a well-oriented
manifold and comparable texture. It cannot infer unseen layers or certify
global collision freedom. A local correction may trade off other evidence.
Check held-out views and inspect the final mesh against the original too.

When a corresponding scan is available, `ablation.material_error_maps`
returns point, tangent and absolute normal errors in the reference raster.
Choose one color scale across estimates. Depth error at a held-out camera
is a separate measurement. See `tests/check_curve_sections.py`.

### Adaptive two-axis section networks

Use an aligned multi-camera depth and normal field when the same material
cannot be tracked reliably between images. Each GeometryView needs subpixel
vertex hits from `observe_vertices`. The chart is a separate full-resolution
`observe` raster on that same mesh. The camera used for the chart
determines where sampling is possible, including its occlusions.

```python
from operators.surface_edit import (
    observe, estimate_relief, build_section_network, refine_curve_sections,
)

field = estimate_relief(rest, triangles, geometry_views,
                        tolerance=gap, max_offset=travel)
chart = observe(rest, triangles, camera, image_shape, visible=visible_skin)
net = build_section_network(rest, triangles, chart, field, region=weights,
                            spacing=16, levels=3, min_confidence=.12,
                            refine_confidence=(.3, .5, .75))
print(net.report, field.report["pairs"])
fit = refine_curve_sections(rest, triangles, net.sections, scales,
                            limit=travel, falloff=radius, pins=pins,
                            normal_only=True)
```

The field is fused in 3D before chart sampling. Each dyadic cell splits
when the RMS of its confidence (including masked pixels as zeros) reaches
the threshold for that level. A scalar applies the same threshold at every
split. `spacing` is in pixels. `scales`, `limit` and `falloff` are in mesh
units. `levels=0` gives a uniform control. Rows and columns share material
bindings at intersections. Each family receives half the projected area
weight there. Thin masks, depth jumps and disconnected components break
profiles. Deformation still propagates through adjacent triangles; pin
any vertices that must remain fixed. For depth-only evidence,
`normal_only=True` limits corrections to the initial mesh normals.

Inspect `net.xy`, `net.confidence`, `net.spacing` and `net.report` before
solving. The report counts only projected chart pixels with positive region
weight. Compare `nodes` with `uniform_nodes` at the finest pitch and check
the actual spatial coverage. A high fraction of fine samples may coexist
with large unobserved holes. Tightening a later threshold can avoid
saturating an already confident patch. More subdivisions cannot recover
missing evidence. Check agreement per camera pair, preserve separate
evaluation samples, and inspect each view for ridges near support boundaries.
Depth-prior residuals cannot establish identity similarity. See
`tests/check_section_network.py` for masking and area regressions.

### Coupled components and local diagnostics

Use `fit_components` on a local triangulated mesh with a fixed outer rim.
Supply displacements as an N × 3 × K array and one positive limit per mode.
Each calibrated observation contains a camera, part (`skin` or `optics`),
local indices, 2D targets, and inverse pixel uncertainty. Zero precision
ignores one coordinate. Pass an `OpticalAssembly` with an outward axis,
world-space corneal shell and optical markers, and local lid contact indices.
Restrict contact to the actual lid margin. Posterior or unrelated interior
surfaces can give spurious large negative gaps. Existing penetration is
reported and allowed. The guard limits additional penetration only.

The bounded trust-region solver jointly varies surface coefficients, globe
translation, two gaze angles, radius and optical-zone scale. It backtracks
all parts together on sampled mesh or clearance failures. Inspect
`report["attempts"]`, `bound_indices`, and `coverage`. Apply the returned
optical controls with `assembly.transform` or NumPy-only `warp_optics` to
every optical part in the same world frame, then convert to local positions.
The returned surface alone does not include those separate meshes. Use
`compose_patches` to add rest-relative patch deltas and check overlap.
See `tests/check_component_fit.py` for a calibrated numerical example.

The optional `estimate_relief(..., soft_offset=True, diagnostic_masks=True)`
keeps agreeing over-limit pairs at reduced weight, bounds their suggested
offset and exposes their raw measurements separately. Use independent
image constraints to resolve biased depths. Diagnostic masks describe the
furthest gate reached across pairs. With soft offsets, `over_limit` identifies
attenuated measurements. Report these separately from rejected samples.

For short fibers, `guide_chords` preserves deviations relative to a new
screen-space chord. Blender's `SurfaceSampler.project_guides` projects paths
onto the first visible triangle in an orthographic camera and adds normal
lift in mesh units. Check root adhesion and oblique views. A single image
does not determine strand depth, density, or reflectance.
### Registered multi-view surface fitting

Use `fit_registered_views` when several calibrated native renders and
reference images describe the same object. Supply the original mesh, a
dictionary of registered views, descending `GraphLevel` scales and a render
callback. Each `RegisteredView` takes `observe` hits, two grayscale uint8
images (source render and reference), confidence in [0, 1], and fixed
evaluation masks by region. Set confidence to zero on occluders. Optional
`labels=(source_labels, reference_labels, groups)` supplies boundaries.
Groups are lists of interchangeable integer IDs chosen by the caller.

```python
from surface_edit import GraphLevel, fit_registered_views

out = fit_registered_views(
    vertices, triangles, views,
    [GraphLevel(spacing, .025, .01, 2), GraphLevel(spacing/2, .02, .01, 2)],
    render=render_all_cameras, mobility=mobility,
    networks=networks, width=spacing, limit=spacing*.2,
    max_increase=0.0,
)
accepted = out["positions"]
```

The callback receives an XYZ array and returns grayscale images keyed like
`views`. Keep camera, crop, exposure and sampling identical. The returned
mesh can be the input. Inspect `selected`, `render_errors` and `selection`.
The default veto tolerance allows 2.5% degradation per region. Setting it
to zero rejects any measured increase. Compare images directly. This score
does not measure identity or distinguish lighting from shape.

For separate native jobs, use `fit_evidence` with named `Evidence` blocks,
render each stage, then use `rendered_errors` and `choose_render` with the
baseline first. `image_evidence` uses forward/backward optical flow and
the derivative of an interpolated visible triangle attribute. Visibility
and shading are fixed until a new registration is constructed. Use
`section_evidence` for high-frequency profile offsets on a matching
`SectionNetwork`. These rows do not recover missing absolute depth.
The graph adjusts control density from residuals and uses separate
gradient normalization per evidence group at each scale. Inspect
`balance` for conflicts, and `history` for actual displacement. A tiny
accepted step can signal active deformation bounds even with many controls.

For image-driven fibers, `fiber_field` gives local axial direction,
coherence and strength. `trace_fibers` integrates a path around each
supplied center, resolving sign from a supplied root-to-tip direction.
Lift the result with `SurfaceSampler.project_guides` on a visible surface.
Inspect the result in other cameras for inconsistent depth or density.
Regression examples are in `tests/check_fusion.py`.

