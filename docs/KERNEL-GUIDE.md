# AnimWeaver 3D foundation

Use GLB/glTF as the asset boundary. AnimWeaver keeps the loaded `Object3D`, `BufferGeometry`, `Material`, `Camera`, `Skeleton`, morph targets and `AnimationClip` objects native to Three.js.

## Modules

- `project-3d.mjs` validates and serializes asset references, instances and shots.
- `three-runtime.mjs` loads GLB, assigns stable semantic identities, drives `AnimationMixer` and builds `three-mesh-bvh` queries.
- `three-project-runtime.mjs` opens a project, shares asset loads, clones instances and samples an explicit shot.
- `three-asset-pipeline.mjs` runs Khronos validation and explicit glTF Transform optimization.
- `three-refs.mjs` resolves serializable instance/node and instance/clip references back to native Three objects.
- `three-controller.mjs` defines a minimal ordered per-frame controller protocol. Execution order is always the caller's order.
- `three-shot.mjs` owns setup, frame-exact sampling, events, reset and disposal for project-specific shot code.
- `three-camera-ops.mjs` provides perspective framing and follow operations over native `PerspectiveCamera` and `Object3D` values.
- `three-surface-anchor.mjs` stores triangle plus barycentric anchors and samples the current deformed Three surface.
- `three-shot-inspector.mjs` reports non-finite transforms, singular transforms, camera overflow and anchor drift.
- `three-rig-ops.mjs` applies shot-authored FK, contact-target matching and Three's official `CCDIKSolver` to native glTF bones and skinned meshes.
- `three-render-pipeline.mjs` configures native `WebGLRenderer`, HDR/PMREM environments, mesh and light shadows, official `EffectComposer` passes and factual RGBA inspection.
- `three-material-ops.mjs` isolates selected instance materials while keeping source glTF geometry and textures shared, and inspects PBR texture color-space bindings.
- `three-render-session.mjs` connects frame-exact shot sampling, diagnostics, composer rendering, RGBA inspection and optional PNG encoding, and streams contiguous frame ranges without concurrent session mutation.

## Project shape

A Project3D contains:

- assets: URI, SHA-256 and optional glTF scene index;
- instances: asset reference, optional parent, transform and visibility;
- shots: duration, frame rate, optional camera node, animation clips and visible instances.

Camera nodes and animation clips must already exist in the referenced glTF. The project does not translate them into an AnimWeaver camera or animation format.

## Shot code

Use `defineThreeShot3D()` for the decisions that belong to one work: which native objects participate, which generic controllers run and in what order, and which events occur on exact frames. `openThreeShot3D()` first runs controller `before_source` hooks to restore deterministic poses, then samples source `AnimationMixer` actions, project-specific shot code, ordered mutating controllers, the spatial-index refit and finally read-only inspectors.

Surface anchors are stable references, not retained ray-hit objects. They store an instance/node reference, triangle index and barycentric coordinates, then read the current `Mesh.getVertexPosition()` result on every frame. Camera operators alter the referenced native Three camera; the inspector measures its actual projected bounds. No scheduler graph, second animation format or render graph is introduced by this layer.

Rig operators resolve existing glTF bones and `SkinnedMesh` objects. FK values come from shot code as native `Quaternion` values; AnimWeaver does not add a keyframe-track format. CCD IK is an adapter over Three's addon and requires its target, effector and ordered parent links to belong to the same native skeleton. A contact marker may drive the IK target before solving. The Inspector measures the resulting effector/target world-space residual independently.

## Rendering

`createThreeWebGLRenderer3D()` establishes an explicit output profile: sRGB output, ACES filmic tone mapping, exposure and PCF soft shadows by default; callers may replace the color space, tone mapping and shadow-map type with native Three constants. It does not add lights, materials or effects.

Radiance HDR bytes are parsed by Three's `HDRLoader` and prefiltered by `PMREMGenerator`. Existing native environment scenes can use the same PMREM path. `applyThreeEnvironment3D()` only assigns the resulting texture and declared intensity/background values. Shadow helpers only set native light map parameters or mesh cast/receive flags under the explicitly supplied object.

`createThreeRenderPipeline3D()` builds `RenderPass → caller passes → OutputPass` with Three's official `EffectComposer`. No bloom, grading, fog or other style is silently inserted. `inspectThreePbrScene3D()` and `inspectThreeRenderFrame3D()` report material/light/shadow counts and RGBA coverage/range; they do not calculate an aesthetic score.

`createThreeRenderSession3D()` samples one `ThreeShot` frame, rejects controller or inspector errors in strict mode, renders through the supplied pipeline, captures the actual drawing buffer, reports RGBA facts and optionally returns encoded PNG bytes. Its `renderSequence()` path renders one validated contiguous range in ascending order, streams each result to a caller sink and returns aggregate event, diagnostic and pixel facts. A session serializes rendering and rejects concurrent frame or sequence calls. It does not own or silently dispose the shot, project runtime, pipeline or renderer. Starting a range after frame zero does not warm temporal passes; temporal history and preroll remain the caller's responsibility.

## Instance materials

Three glTF instance clones intentionally share geometry, textures and materials. Before changing one instance's material values, call `isolateThreeInstanceMaterials3D()` for that instance or selected nodes. It clones each selected native Material once, keeps geometry and Texture objects source-owned, and returns a disposable scope that restores the originals. Dispose this scope before disposing the project runtime. `inspectThreeMaterialSharing3D()` reports remaining cross-instance material identity; `inspectThreeMaterialBindings3D()` checks sRGB color textures versus data texture slots without rewriting them.

## DCC work

Use `animweaver blender build.py` to run a script in the configured Blender installation. Exchange GLB/glTF with the Three.js runtime. See [Blender integration](BLENDER-INTEGRATION.md).

## Agent rules

1. Validate a source asset before using it.
2. Preserve the source GLB and identify objects by the semantic node key returned by the runtime.
3. Store only explicit asset, instance, shot, camera and action choices in Project3D.
4. Sample the project through Three.js and inspect the resulting scene or query hits.
5. Optimize only a copy intended for delivery; validate it again afterward.
6. Put work-specific behavior in a shot module and compose only the generic controllers it actually needs.
7. Treat inspector output as evidence. Do not silently widen tolerances or replace a failed relation with an approximation.

The MCP resources `reference-materials://guide/kernel` and `reference-materials://guide/project-3d` expose this same boundary. `inspect_animweaver_3d_project` validates and summarizes a project; `normalize_animweaver_3d_project` writes deterministic JSON without inventing decisions.

The shot/operator API is a JavaScript API. MCP exposes project inspection and deterministic normalization only. Agent-facing shot planning, asset preparation and creative iteration belong to a separate workflow layer; they are not implicit obligations of this foundation.

## Optional production layer

`reference-materials preview <entry.mjs>` and `reference-materials render <entry.mjs> --out <new-directory> --video` host caller-owned Three render sessions. These commands do not change Project3D or the core lifecycle. See `PRODUCTION-GUIDE.md` for the entry contract, optional native assembly/studio operations, soundtrack handling and delivery boundaries. `reference-materials paths` locates these installed files; `reference-materials skill --out <new-skill-directory>` copies the optional Agent skill.


## Absolute-time motion editing

`three-motion.mjs` exports `createThreeMotionSequence3D(root, segments, {mixer?})`.
Each segment contains a unique `key`, a native `AnimationClip` in `clip`, and the
editing options below. The same options can be serialized on Project3D shot
clips, where `clip` remains the source clip name/index and `instance` names its
asset instance. Version-2 projects without editing options remain supported.

- `start_time` and optional exclusive `end_time` are shot seconds. Before/after
  that segment window its influence is zero.
- `source_range: [first,last]` selects source seconds. Default is the whole clip.
  `time_scale` maps local segment time at constant speed, including zero/reverse.
  Existing once/repeat/pingpong and repetition/clamp options still apply.
- `time_map: [[localSeconds,sourceSeconds], ...]` explicitly maps time, using
  linear interpolation by default. Times start at zero and increase; source values can
  hold or reverse inside source_range. End values hold outside the curve.
  A time map replaces speed/loop/clamp options; they cannot be combined.
- `weight_curve` uses local segment seconds and non-negative weights, linearly
  interpolated and held at both ends. It multiplies the constant `weight`.
  Native normal blending normalizes overlapping influences; weights below one
  can retain contribution from the original binding state.
- `time_interpolation: 'monotone'` / `weight_interpolation: 'monotone'` opt into
  shape-preserving cubic interpolation for the corresponding curve. Omission
  retains linear behavior. Cubic interpolation stays within each segment's
  endpoint values, preserves holds/reversals, and shares first derivatives at
  interior keys. Acceleration need not be continuous. Outside the key range
  values hold constant, so boundary derivatives can change; repeat endpoint
  values in an adjacent interval when a smooth stop is intended.
- `tracks` selects exact existing native track names, rather than inferring
  anatomy or requiring a humanoid mask. Omitted selection retains all tracks.
- `blend_mode: 'additive'` converts a private clip with native
  AnimationUtils.makeClipAdditive, using `reference_time` source seconds
  (default zero). Supply an absolute source clip for this conversion. Omitted
  mode retains the source clip's native mode; explicit normal overrides it.

```js
const sequence = createThreeMotionSequence3D(character, [
  {key:'base', clip:idle},
  {key:'gesture', clip:gesture, start_time:1, end_time:3,
   tracks:['Arm.quaternion'], blend_mode:'additive', reference_time:0,
   time_map:[[0,0],[.6,.2],[.8,.7],[2,1]],
   weight_curve:[[0,0],[.2,1],[1.8,1],[2,0]]},
]);
sequence.sample(2.5);
sequence.sample(.25); // independent of the previous request
sequence.dispose();
```

Every use clones native tracks before filtering or additive conversion. Source
clips/buffers stay unchanged. Sample reports contain each key's source time,
weight and active window. Zero-weight bindings restore their original values.
Owned bindings reactivate on each sample so unchanged/held source poses still
reapply after prior FK/IK modifications. This adds native binding activation
work; it is a correctness choice, not a performance optimization claim.

A supplied mixer must have the same root. The sequence owns evaluation of its
segments; do not also advance it using native fades/warps or overlapping
external actions. Express such layers in segments, or keep a separate native
animation workflow. Disposal stops/uncaches only its private actions/clips.

This sampler does not advance native loop/finished events or reconstruct
physical root trajectories. Shot events remain in three-shot.mjs. Legacy
ThreeRuntime.sample rewinds its configured actions explicitly; native
continuous mixer/update workflows remain available for accumulated fades/events.
Contact phases, full-body balance, phase matching and motion warping are not
provided by this slice. Editing existing motion is not new motion generation.

## Composable camera queries

`three-camera-ops.mjs` also exports these optional native helpers:

- `createWeightedTarget3D([{sample,weight?}, ...])` returns a position sampler.
  Weights may be non-negative constants or functions of seconds; positive weights
  are normalized. Zero-weight sources are not evaluated. An all-zero mixture is
  an error, rather than an implicit target jump to the origin.
- `createTemporalPositionSampler3D(sample,[{offset,weight}, ...])` combines explicit
  second offsets. It has no previous-frame damping state. Positive offsets query
  the future; use a private trajectory/table or another pure sampler, not a live
  Object3D populated only at the current frame. Tap definitions are copied.
- `createCameraRigController3D({key,camera,position,target,fov?,roll?,up?})` composes
  independent world-space position/target queries with optional FOV in degrees,
  roll in radians and an up vector/query. It implements the normal controller
  contract. Samplers receive `(time,out)` and must write out or return a Vector3.
  It validates all queried values before changing the camera. A parented camera
  supports positive uniform world scale/rotation; shear, reflection and nonuniform
  scale are rejected because native lookAt does not support them reliably.

These helpers do not infer editing, safe camera paths, framing or attention
weights. Position queries must be independent of mutable prior-frame state when
arbitrary seeking matters. A callback can still have side effects: composing it
does not make it a pure function. A target equal to the camera position or an up
vector parallel to the view is an explicit error. Choose a different up query
when crossing a pole. Framing and fixed-offset follow helpers remain available.

## Queryable trajectories

`three-curves.mjs` exports `createScalarCurve3D(keys, {interpolation?})`, returning
`valueAt(t)` and `derivativeAt(t)`. Keys are copied. Modes are `linear` (default)
and `monotone` (shape-preserving PCHIP). Values clamp outside the time domain;
derivatives there are zero. At the first/last exact key the derivative is the
one-sided interior derivative. Constant single-key curves are supported.

`three-trajectory.mjs` exports `createThreeTrajectory3D({curve, distance, up?,
closed?, divisions?})` and `createThreeTrajectorySample3D()`. `curve` is a native
cloneable Three `Curve<Vector3>`; `distance` is a pure scalar sampler in world
units versus seconds. The native curve is cloned, and its approximate arc-length
table and transported frames are built once. Defaults: 1024 divisions, open
path, initial up `[0,1,0]`. Editing the source curve requires building a new
trajectory. A custom Curve subclass must implement independent native cloning.

```js
import {CatmullRomCurve3, Vector3} from 'three';
import {createScalarCurve3D} from 'animweaver/three-curves.mjs';
import {createThreeTrajectory3D} from 'animweaver/three-trajectory.mjs';
const curve = new CatmullRomCurve3([
  new Vector3(0,2,0), new Vector3(4,3,8), new Vector3(-2,5,20),
]);
const trajectory = createThreeTrajectory3D({curve,
  distance:createScalarCurve3D([[0,0],[1,0],[4,12],[6,curve.getLength()]],
    {interpolation:'monotone'}),
});
const pose = trajectory.sample(2); // fresh result; alternatively pass a reusable result
subject.position.copy(pose.position);
subject.quaternion.copy(pose.quaternion);
const futurePosition = trajectory.sample(2.3).position; // does not modify subject
```

Samples contain `position`, `velocity`, `tangent`, `up`, `right`, `quaternion`,
`distance` and signed `speed`. Canonical local axes: +Z along increasing path
distance, +Y transported up, +X right. Negative speed reverses velocity, not
orientation; choose facing/banking or an asset-axis correction explicitly.
Frames use parallel transport, including a stable fallback for a vertical start.
Closed paths distribute seam roll correction and wrap signed distance. They
require coincident endpoints and continuous seam tangents. Open paths clamp
distance at either end, with zero speed when the distance sampler lies outside.
Arc length and frames are numerical approximations controlled by `divisions`;
cusps and degenerate paths are not smooth trajectories.

This is a scene-independent query, not a native mixer future-pose evaluator,
automatic camera director, vehicle physics or environmental effect generator.
Agents may query the same trajectory for a camera target or build nearby-event
tables. Effects with a lifetime should evaluate their age `t - birth_time` and
spatial influence, rather than relying solely on markers emitted at exactly one
frame or accumulating `delta_time`. A change to the path invalidates derived
event tables. A symmetric camera filter may query future samples for authored
shots, but is not a causal live-follow filter. Do not sample a future animation
into the current native scene merely to calculate a camera target.

Shared trajectory data supplies coherence of space/time, not camera collision
avoidance or occlusion-aware framing. Neither arc-length correctness nor a clean
export establishes readable lighting/materials. Native environment reflections,
direct/fill lights, fog and tone mapping still interact in the final image;
inspect their combined result rather than treating each enabled feature as an
independent quality improvement. The kit does not impose exposure values or a
house style.
