# Reference-driven layered assets

For a set with known structural dimensions, see [registered relief and set extensions](REFERENCE-RELIEF.md). This path covers front-facing stonework, pierced fittings, planted sheets, camera matching, distant scenery and rain. Use the calibrated workflow below for volumes that need unseen sides.

## Calibrated assets without a portrait template

Use the source Python environment with NumPy, SciPy, scikit-image and OpenCV.

```python
from operators import asset_surface as a
views = a.stereo(left_gray, right_gray, K0, K1, baseline_m, disparities=256)
target = a.fuse(views, voxel=.005, stride=3)
p,f = a.carrier(views[0], stride=9)
result = a.fit(p,f,target,radius=.026,limit=.013,validation=held_out)
```

For metric RGB-D, build a dict of a.observe_depth(K, world_to_camera, z_m, mask=confidence) instead. Positive camera Z, right/down axes, no lens distortion. Stereo uses horizontally rectified uint8 images with positive left-minus-right disparity. Resize intrinsics with the images. Use precomputed soft masks or observed discontinuities. These inputs do not infer semantics from text. Two disparity maps of the same pair are correlated. For relative depth, use surface_edit.match_depth_views and register_depths before reconstruct_target instead of calling fuse.

Crop by measured bounds before voxelization. Unobserved areas remain open. Carrier is optional if you supply indexed triangles, soft regions and pins in the same coordinate frame. fit preserves indices. Pass a separate dictionary of withheld observations to validation. It compares median, tail and mean on baseline-visible vertices, charging lost samples the tolerance. This is a vertex check, not pixel coverage or a visibility renderer. For withheld views without metric depth use render_gate separately. Without validation only the internal fit guard runs. A rejected candidate is available in result["candidate"], and positions stays at the original. Use tests.test_asset_surface for an executable example.

Use the configured runtime. For a new metric asset, provide orthographic reference images, explicit masks for construction layers and calibrated pixel cameras. Use the original reference files and record any inferred geometry separately.

~~~powershell
animweaver reconstruct recipe.json new-asset
~~~

The command outputs only a compact JSON report plus an editable indexed mesh archive. It leaves the dense geometry, images and fields in files. Read report.json before authoring in Blender.

## Recipe

Coordinates are metres. Each camera has two rows, mapping world XYZ and a translation to image x-right, y-down pixels. The orthogonal row lengths encode each pixel scale. Each view includes a mask of the same dimensions as its matching image.

~~~json
{
  "units": "metres",
  "bounds": [[-0.2, -0.12, -0.02], [0.2, 0.12, 0.3]],
  "views": {
    "side": {"mask": "side-mask.png", "image": "side.png",
             "camera": [[-1000, 0, 0, 200], [0, 0, -1000, 320]]},
    "front": {"mask": "front-mask.png", "image": "front.png",
              "camera": [[0, 1000, 0, 120], [0, 0, -1000, 320]]}
  },
  "layers": {
    "shell": {"views": ["side", "front"], "resolution": 144,
              "rounding": 0.006, "detail": 0.0015, "appearance": true}
  }
}
~~~

Mask white denotes observed occupancy. Use multiple masks and cameras for separate components. Grid bounds must extend past the reconstructed surface. Each named layer returns <layer>_vertices and <layer>_triangles. Optional detail and appearance use the configured MoGe model, bounded relative-depth correction, and estimated lighting removal. Appearance arrays contain relative RGB gains, fine contrast and RMS contrast, plus the per-point confidence in a separate array. These are material priors. Use calibrated visibility and UV texture baking for higher resolution and occluded regions. Elliptical open cavities use center XY, radii XY, bottom Z and rounding. Other cutouts can be supplied through reference_volume.hull's modifier.

## Existing metric carrier and UV

The same reconstruct command accepts a layer with existing topology. Provide an NPZ with posed metric vertices, triangle indices, per-corner UVs (F,3,2) and optional scalar mobility. The layer may omit hull bounds. This preserves topology and UV correspondence for existing skin weights or sewing panels.

~~~json
{
  "views": ["side", "front"],
  "carrier": {"archive": "carrier.npz", "vertices": "p", "triangles": "f",
              "uv": "uv", "mobility": "mobility"},
  "fit": {"limit": 0.012},
  "material": {"size": 1024, "tone": [0.21, 0.13, 0.10],
               "roughness": 0.53, "tolerance": 0.004, "normal_strength": 0.65}
}
~~~

The result contains fitted coordinates, unchanged topology and UVs, and albedo, roughness, height, tangent-space normal and coverage PNGs. Albedo is sRGB; all other textures are non-color data. reference_shape.fit integrates calibrated depth and observed normal constraints on connected edges with per-vertex depth-tested visibility and bounded updates. Depth trust measures how well each monocular view agrees with the carrier scale. Reference cameras and pose correspondence remain important. reference_bake rejects hidden pixels in metric units and attenuates ambiguous specular peaks in the appearance priors. Use coverage to distinguish observed texels from inferred fills. Inspect folded regions where several views paint the same surface, especially shoulder seams. Lighting remains an estimate and large silhouette disagreements require camera or pattern reconstruction.

## Blender construction

- reference_mesh.projected_panel_field and merge_panel_fields combine image observations of one physical panel before clipping the carrier. Set the minimum component area in square metres when appropriate.
- panel_shell thickens a clipped patch along interpolated carrier normals with explicit metre-scale gap and thickness. Check local intersections between layers.
- Projector.path casts reference seam curves onto the carrier. stitch_segments distributes physical stitch lengths. Projector.taut_path keeps a cord above a projected contact profile while bridging depressions. Inspect full swept geometry before binding.
- Use Blender materials, curves, texture baking and retopology. Keep construction parts separate and apply the established contact and material operators as appropriate.

Generate matched front, side, underside and three-quarter renders in neutral light. Compare silhouettes, depth, panel borders, closures, wear and actual material response. A visual hull gives the common silhouette volume and a limited depth correction. Hidden surfaces, cross-view material seams and exact metric local surface curvature still require additional evidence. Reconstruct panel ownership across views to avoid duplicate patches and exposed sliver triangles. Verify footwear against a fitted foot and test flexion separately.

For Agent usage, the compact entry is animweaver tools geometry, followed by reconstruct and the relevant Blender helper. Preserve full logs and numerical observations in the asset directory.

## Rounded support envelopes

Use reference_volume.transverse_spans on calibrated, axis-aligned orthographic masks and rounded_field with space.surface for a support volume with one contiguous cross section per station. Upper and lower powers, height of maximum width and lateral drift are explicit priors. Bounds alone cannot determine them. Split branched forms first. Inspect transverse sections on the evaluated mesh plus overhead, lateral and frontal views. Do not infer outer layer thickness or metric anatomical accuracy from a smooth silhouette.

## Optional calibrated image refinement

Call operators.asset_surface.fit with aligned depth observations and images keyed by the same camera IDs.

```python
result = asset_surface.fit(p, f, target, radius=.026, limit=.013,
    views=views, images=images, validation=withheld,
    feedback={"scales": (2., .7), "sharp": 1.05})
```

Example distances assume metres. The first view anchors screen coordinates. Use at least two overlapping views with parallax and similar exposure. Supply registered gray or RGB arrays (uint8 or float in [0,1]). The solver uses luminance, camera depth and the topology transfer proposal. Mesh boundaries, pins and creases above the dihedral threshold in radians stay fixed. Regions weight mobility. Displacement follows primary rays, so this pass cannot repair the primary silhouette or reconstruct hidden surfaces.

Feedback logs count accepted vertex updates per scale before validation. With independent depth observations, validation compares capped depth error at baseline-visible inliers and penalizes lost coverage. A rejected fit keeps the input positions and exposes the proposal as candidate. Without validation only the fitting views are checked. Omit images and views for geometry-only fitting and its additional guard options.

## Joint observations and interior forms

For a carrier recipe set fit.silhouette to a positive weight, fit.inset in metres (positive inside the mask), and optionally fit.outside_only to penalize exterior violations only. The existing depth and normal contributions remain active. The silhouette term acts along surface normals near projected outlines and is not an in-plane warp. Recompute visibility after displacement. Check per-view depth_trust before interpreting a fit. Clothing is a weak observation of anatomy. Use segment_clearance for a rig support prior, transfer_support for metric-scale smoothing of estimated offsets, and support_envelope for rigid registration and continuous directional bounds on longitudinal convex sections. Check signed distances after meshing and smoothing. This soft envelope does not guarantee containment.

## Adaptive topology from observations

Use operators.asset_surface.reconstruct(views, images, voxel=.01, radius=.04, limit=.02, validation=held) for registered RGB-D without a mesh. Use grow(p, faces, views, images, radius=.04, limit=.02, validation=held) with a seed. Distances must match the observation units. Pass calibrated sRGB images with matching keys. The first view anchors the image refinement. The geometry stage can move in XYZ. It splits shared edges based on non-linear residuals in depth clouds. rounds and budget bound passes and total new vertices. pins protect original vertex positions. Always consume returned faces together with positions. UVs, rig weights and materials are not transferred.

layers maps each camera to approximate diffuse sRGB and linear scalar shading. This normal-based regression assumes diffuse illumination and can confuse pigmentation with lighting. It does not recover specular parameters. Depth validation can miss severe normal errors, especially where adjacent sheets meet. Inspect reflections under a fixed area light and inspect holes before using output. A rejected candidate and candidate_faces remain diagnostic only.

## Remeshing and rendered selection

Use asset_surface.finish(p, f, views, edge=spacing, limit=distance) for a registered triangular seed and depth observations. The optional PyMeshLab backend (tested 2025.7.post1) is imported at remesh time only. feature is in degrees. This changes connectivity and does not transfer UVs or bindings. Local tangent planes and squared graph Laplacian regularize discrete geometry. The fold check is local, not an intersection test.

Render all candidates with identical cameras, color management and lighting. asset_surface.select_finish(reference, renders, masks) takes condition-to-RGB uint8 maps, a name-to-condition-map dictionary with the baseline first, and condition-to-named-weight maps. Use the returned winner to choose both positions and faces. Conditions can include multiple lights, material variants and cameras. The specular score emphasizes bright pixels and is not a separated specular pass. Without matching target images this gate cannot establish fidelity.

In Blender asset_patina.microfinish(material, scale=..., colors=..., metallic=..., roughness=..., height=..., grain=(1,1,1)) edits the Principled shader in place. Supply ordered (position,value) stops, linear RGB tuples for color. Apply on a material copy. Object-space grain and bump work without UVs on rigid geometry. Bake or bind rest coordinates before deforming.

## Components, materials and light

asset_surface.finish_parts(parts, views, labels, edge=..., limit=...) takes ID to (points, triangles) and registered per-camera ID arrays. Mixed edge normals are excluded. Unseen parts retain their input mesh. Use asset_look.seat(part, support, outward_axis, travel=..., gap=...) in Blender for translation against a designated receiver. The first visible sheet and sampled vertices do not guarantee collision-free assembly. Check labels, clearance and occlusion from the final camera.

On an evaluated single-user rigid mesh use asset_look.weather(obj, scale=..., steps=3) to publish aw_wear. Inspect ridge density after beveling. Use mapped(material, maps, pitch=..., wear=..., uv=False) on a fresh Principled material. Box projection reads diff and rough, using roughness as approximate relief. UV mode also needs nor_gl. Do not share a patterned substrate across unrelated surfaces without inspecting the pattern size. Inspect curvature highlights for flat shading and excessive wear at bevels.
Use studio(scene, hdr, power=..., lights=..., target=...) on a node world, with softbox dictionaries. flag(position,target,size) adds negative fill. Compare matched frames before and after lighting.

## Repeated details and material interfaces (Blender)

Use asset_structure.turn with an ordered closed cross section (positive radius, axial offset), or solid with vertices and faces. Angles are radians. polar returns local frames. place composes each frame with the original local transform and keeps the prototype. cut consumes a list of non-overlapping frames, applying a single exact Boolean before the target bevel. Keep a private unbound target and remove the prototype after placement. Check lettering clearances against all repeated parts.

Use relation(target, sources, material=source_material, reach=distance, name="joint", refine=True, require_hit=True) on a private resolved static mesh. This optionally subdivides long edges before baking and emits aw_joint. Prepare the finest spacing first, before publishing other layers. Sample count is bounded. Check coverage even after refinement. With require_hit=False an empty field emits a warning. Distances are Euclidean to specified surfaces, not simulated chemistry. Use layer(target_material, "joint", color=linear_rgb, metal=0, rough=.6) for a spatial shader mix. Re-bake after relative motion or topology changes.

## Calibrated material-pass reconstruction

operators.asset_reference.build(records, lo, hi, jump=..., tolerance=...) returns an independent dense surface, simplified geometry with per-corner UVs, eight texture channels, tangent normals and coverage. Optional dependencies include PyMeshLab and xatlas. Each record holds camera (2x4 affine orthographic, pixel axes right/down), mask, depth (world coordinate along View.axis toward viewer), normal (camera right/down/away) and channels (normalized sRGB base, linear roughness and metallic, sRGB emission). Supply bounds that enclose the surface and fully framed cameras. jump marks depth edges. tolerance controls projection agreement in world units.

Features identify silhouettes (3), discontinuities (2), and contrast edges (1). They are not semantic labels. Coarse depth carving can bridge thin openings. Inspect an oblique view and the untextured mesh. Atlas gutters and missing samples use nearest valid colors with distance fade, which can leak across islands. Coverage measures chart texels with evidence. This path needs registered material passes, not ordinary photographs.

## RGB-only turntable

Use operators.asset_rgb.build(images, span=1, poles=True) with equal-size square uint8 RGB arrays in angular order, constant orthographic scale, a clear border and flat background. Start looking along +Y and orbit toward +X. Append top and bottom if poles=True. span is the width of the frame in world units. Arbitrary handheld views need registration first. Use the headless Python environment with OpenCV, SciPy, scikit-image, PyMeshLab and xatlas. In Blender use asset_components.patches(positions, faces, uv, labels, names) to assemble the editable sheets. Provide each part its own baked maps.

Automatic graph partitions are surface patches with pinned borders, not semantic solids. For independent objects, parts maps free-form names to lists of complete silhouettes aligned with the frames. segment(rgb, prior) can refine trimaps via GrabCut. Do not use truncated visible masks where parts occlude each other. Coverage is observed chart area, not correctness. Lighting, roughness and metal are appearance estimates. Specular reflections can cause stereo drift, false holes and baked highlights. Check clay and withheld views. An enclosed silhouette hole now requires two supporting views. Inspect the shape before trusting that assumption on perforated objects.

### Named observations on RGB views

Use asset_rgb.turntable on ordered uint8 RGB frames (equal orthographic angles, known span and optional poles), then asset_rgb.carrier. Supply visual judgments as image regions, with the first rule covering unassigned surfaces.

```python
from operators import asset_intent
rules = [{"name":"body"}, {"name":"panel", "regions":[{"view":0,"mask":panel_probability}],
         "bend":8, "smooth_shell":0.4, "stereo":0.3}]
q, labels, report = asset_intent.solve(p, f, views, images, rules,
    ring=ring_count, limit=limit, joints=[("panel","body",groove_depth)])
```

Use a view-sized probability mask or a normalized box [left,top,right,bottom] from the upper left. Optional dark is a 0..1 intensity threshold. Visibility gates observations before graph diffusion. Bend controls smoothing, stereo weights image offsets, smooth_shell fits a local quadratic on a single facing. Groove depths use mesh units below limit. Labels index rules per triangle. Use asset_components.bind_rules on separated patches in rule order. Shared boundaries cannot recover hidden gaps or separate solids. Compare against the fallback rule alone on identical geometry. Retained measures guarded step acceptance, not accuracy.

### Independent reliefs and assembly

Use asset_parts.assemble(p, f, views, specs, masks) after asset_intent.solve. Supply one connected, simply connected binary image mask per name, at the selected view resolution. Declare parent first. Example spec dict(name="cap", on="root", view=0, fit=dict(step=3, thickness=.05, embed=.01)). Use a previous name instead of root to stack parts. Step is pixel pitch. Thickness, embed and gap are world distances along the camera axis. Choose either a gap or an allowed embed depth. The backing surface is inferred from thickness. Unsupported pixels interpolate and are excluded from gap statistics. Check supported/samples and back_gap before use. This does not test sibling collisions or recover hidden cavities. Feed the resulting vertices, faces and per-vertex UV to asset_components.spawn in Blender. Single-view projection can retain highlights and stretches on sidewalls. Inspect under neutral clay and oblique relighting.

### Cross-view fitting and appearance

asset_consensus.rebuild((p,f), views, images, specs, masks, ring=ring_count, limit=search_distance) reuses the parent-first specs above. Use an evenly spaced orthographic ring followed by optional poles. Stereo uses the ring only. Per-part surface can be auto, plane, barrel (parabolic cylinder) or quadratic. The observed outline stays fixed. A robust fit estimates front depth and the back conforms to the resolved parent. Check clamped/samples per part. Frequent bounds indicate disagreement with the support. Preserve the baseline when rims flatten or intersections appear. Confidence counts do not measure accuracy.

Pass results to asset_consensus.atlas((p,f), parts, views, images, size=1536). Use returned UVs on spawn and feed base (sRGB), rough, metal and height (linear) into bind_rules materials. Atlas coverage counts front chart texels, not hidden backs. Sidewalls reuse border UVs. Lighting removal and reflectance are estimates. Compare clay and shaded results independently at oblique angles.

### Joint rim and hard-surface pass

After rebuild and before atlas, call asset_mechanical.solve(root, views, images, specs, parts). Set each profile to smooth, lip or ring. These are edge treatments for existing height charts. Use a ring only on a near-circular face. Camera-invariant world displacements are affine in each part chart. Robust edge-normal residuals over visible views and relative displacements at parent attachments share one linear solve. Root stays fixed. Reproject backs to parents, then bake with atlas. Report rim_views counts candidate matches, not verified semantic edges. rim_motion excludes the profile treatment. The method cannot change topology, recover missing contours or resolve unrelated sibling collisions. Check oblique clay for thin borders and sharp turns. Parent-first order is required.

### Fit construction parameters

Use asset_construct.branches(views, span, resolution) for calibrated binary silhouettes obtained from RGB. Requires optional networkx and scikit-image. Pass the medial lines to routes(lines,(p,f,labels),region). Use asset_components.conduit in Blender with the resulting centerline and radius. Corrugation pitch is a convention derived from radius. Inspect junctions before using recess on the carrier. Recess tapers the scan and does not subtract a solid. Intersections may remain.

For an asset_parts chart use section_fit(p,f,view,sides) for zero (circle) or a known polygon side count. Pass the record to asset_components.axial with relative section dimensions. Axis follows the chart view. Depth is a percentile span and can overestimate protrusion on slanted supports. Check an oblique camera before adopting the result. Use edge_path to extract measured border trim. Material choice and section profiles are authored separately.

### Inverse fit and final-render selection

For a nested axial pair, asset_inverse.fit_stack(views,images,body,cap,hue=(low,high)) expects registered RGB views and a distinctive end landmark in OpenCV hue units. Requires at least three observations with parallax. Check the landmark against occlusion and other marks of similar hue. The shared rotation, center, relative offsets, depths and radii use silhouette and edge residuals. The landmark eccentricity is estimated in the initial profile frame. Datum, partial and fit are discrete candidates.

In Blender, weld_carrier merges registered surface patches, then socket_cut seats a fitted profile. subtract consumes the cutter in target-local coordinates. It audits volume and edge incidence, retries closed inputs with Manifold if available and restores the original on failure. Keep the previous assembly as a separate baseline. Render all candidates with identical registered cameras, then use asset_inverse.feedback with baseline first, common projected regions and an optional valid crop mask. Gain is local relative render error reduction, not reconstruction accuracy. Save the selected construction parameters with the render report.

### Continuous panel finish

For a single simple relief chart from asset_mechanical, call asset_fillet.panel(p, f, uv, view, thickness=t, width=w, tol=w/20). Use 0 < w < t/2 in world units. The source has paired front/back vertices and affine UVs. It needs a single closed boundary and no overhang in the chart view. Preserve the old layer on trim or fold errors. A periodic cubic spline and tensor cubic height fit replace discrete point-distance lips. Curvature limits the section radius. Inspect the returned radius and lift. High curvature can narrow the entire rim. The analytic normal field joins the front and back to the roundover without averaging across nearby parts. This is local tangent continuity, not a global surface stitch.

Use asset_fillet.seat(child,parent,view,clearance) for stacked finished panels. In Blender pass the mesh dictionary to asset_components.install_panel on a copy of the previous assembly. This replaces modifiers and uses the first material for the face and edge_material for the section. Remove the old separate trim. Check grazing highlights and color separately from clay. The original trim width and brightness may change.

### Continuous shell and material detail

Use asset_field_blender.cage on an independent copy of a static identity-transform mesh. Clears modifiers and custom normals. Select mobile regions by material. Use asset_skin.continuous for guarded shell fairing or supply a calibrated chart and spline pitch for a facing panel. Then asset_field_blender.refine applies crease-preserving Catmull-Clark subdivision. Use the initial cage as occlusion proxy for asset_skin.consensus with registered RGB views. The two signed contrast bands produce tentative relief and shared pigment, roughness, grain and wear attributes via asset_skin.relief.

Persistent pigment and reflections can produce false ridges even in many views. Always call asset_skin.corroborate before committing relief, using independent stereo offsets and confidence transferred from the proxy (asset_rgb.stereo_offsets for ordered turntables). No support means zero displacement. Publish the accepted offsets in the relief field and use asset_field_blender.bind with the measured appearance fields. Inspect clay separately. Confidence and amplitude are not accuracy measures. The appearance is a prior, not measured reflectance.

### Joint assembly from calibrated RGB
Use asset_whole.radial_skin for star-shaped sectors around Z, in radians
from +Y toward +X. Use the same local frame and increasing regular samples
for bed_sector and sector_exposure. Keep removable fittings out of the
carrier samples. Feed all world-space point arrays to asset_whole.register
with shared group IDs for nested hardware. Apply each returned matrix once
to the original world transform. Contact springs preserve initial relative
offsets, including existing intersections. Check sector_exposure on the
transformed grid and parts before export. Negative median clearance on
exterior trim warrants inspection. Vertex counts do not measure visible area.
The fit estimates translation and axis scale only. Profiles and section
boundaries are fixed during registration.

For disconnected subjects, check projected carrier coverage per foreground
component before stereo and registration. A high aggregate coverage can
hide a missing foot. The outer boundary in robust_hull intersects all
filled silhouettes, so a missing exterior component in one mask can carve
away valid geometry. Compare unfilled masks against RGB, especially for
neutral metal against a gray background. Registration cannot restore
absent triangles. RobotExpressive is a regression example for this case.
### Part-first orthographic reconstruction
Use asset_layout.pair_windows on equal sets of visible candidate regions
with shared class and calibrated vertical scanlines. Supply visible side
labels for mirrored duplicates. Height alone cannot resolve identical
overlapping candidates. Feed layout() RGB images, asset_rgb.turntable views,
and semantic window records (see productions/Separate/observations.json).
Use a front and a perpendicular side view for size, additional turntable
images for registration. Pixel boxes are left, top, exclusive right, bottom.
Meridian profiles require an unobstructed outer silhouette. Use bridge only
for straight members. Curved links require multiple sections or a sweep.
Review report observations for zero-support groups. Shared attachments
can move without direct edge matches. Colors are author-selected.

### Part-level section candidates and render feedback
Use asset_trials.candidates with layout results and the calibrated views.
Render each proposal with matching lighting, camera, RGB background and
resolution. Pass the ordered component dictionaries and frames to feedback.
It compares visible regions, selects alternatives and estimates bounded
base-color gains. It does not estimate metalness or roughness. Adjacent
proposals can contaminate a region. Inspect the final mixed assembly.
Section fits assume one dominant island per horizontal slice. Concave
grips, thin bars and overlapping links may need separate semantic windows.

### Dressing an animated blocking mesh
Use asset_mount.bounds in local coordinates on a volume mesh. section,
relief and bezel create children of the measured object. Faces use signed
one-based axis indices. UV offsets are fractions measured from the face
center along the remaining axes in ascending order. Hide the proxy only
if its replacement provides a complete outer skin. seam_response samples
existing trim in world coordinates at the current frame and writes a
corrective shape key. Apply on the fitted rest pose. This does not solve
time-varying pressure or collisions.

For a single-view architectural plate asset_relief_stage.profile measures a
high-contrast axial region and reuses asset_layout.sections. Fit the image
window first. Only use turn for plausible rotational symmetry. parallax
extracts a softened wall mask with an interior foreground seed. The mask
is not metric depth. Check unseen edges when shifting planes.
