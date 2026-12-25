# Native Blender simulation and motion delivery

## Review the dressed actor in motion

Start from the active scene, a neutral upright frame in world metres (+Z up,
−Y forward) and a uniformly spaced set of source times. Use single-sided
outward cages with fixed topology. Supply hair root indices from the groom.

```python
from operators.body_bind import dressed_motion
from operators.surface_finish import audit_layers

copies, report = dressed_motion(scene, body, [
    dict(name="coat", obj=coat, gap=.004),
    dict(name="locks", obj=cards, kind="hair", pins=roots),
], times, rest_frame=neutral)
checks = audit_layers(scene, copies["body"], [copies["coat"], copies["locks"]], times)
hair_checks = audit_layers(scene, copies["coat"], [copies["locks"]], times)
```

The source stays visible. Isolate one revision for rendering, including
accessories. The copies keep trailing render modifiers. The trunk response
estimates volume from capped skin patches and stretch projected along rest
fibres. Supply a zero-to-one vertex mask to exclude unrelated surfaces.
Use `body_options` for stature, displacement limit and strength. Inspect
`report["trunk"]` for signed relative volume errors and flips.

`garment_motion.fit_layers` applies lag, ordered contacts and local strain
limits. A layer can name earlier colliders. For guides, supply points
shaped [time, strand, knot, 3] directly to that operator. Roots stay fixed.
Read the residuals in `report["layers"][name]["frames"]`, especially pinned
conflicts, strain_limited, and remaining triangle pairs. The solver can
trade clearance for strain limits. It omits swept and self collisions.
Evaluate again after subdivision and thickness. Viewport and render levels
must match to make the evaluated BVH counts comparable.

For an optional still candidate, `groom_finish.card_fibres(cards, collection)`
follows open quad strips on the current evaluated surface. Keep the cards
as backing. Regenerate the fibres when the cards deform. Compare each
candidate in the delivery cameras using the procedure in [SPACE.md](SPACE.md).

## Vary body shape, then drive a free reach

This optional branch precedes wardrobe fitting. It works on a metre-scale Z-up, -Y facing MakeHuman body with Section fit and a basic Rigify FK rig. Begin with an unanimated neutral skin or an existing clip parked at a neutral frame. Use a copy without baked tissue keys. Preserve the original action for lower-body motion. This authoring path takes over the action for a stationary stance.

1. In Blender, `body_sections.morphology(obj, core, targets, variants)` adds independently adjustable shape keys. Each label maps to a pair containing a full replacement target list and a nonnegative coefficient. Their sum must be at most one. The remainder preserves the original body. This changes flesh on fixed bone lengths. Keep the original atlas target list in `targets`. Sample two frames starting at neutral using `tissue_rig.sample(obj, rig, neutral_path, frames=(1, 2))`. Save the character.
2. In AnimWeaver Python, call `girdle_fit.prepare(neutral_path, atlas_dir, core, targets, registration_path, profile=profile)`. The atlas needs both Scapula.l and Scapula.r and the superficial muscles. A profile maps muscle name fragments to triples of signed surface offset in metres, belly peak in (0,1), and a positive falloff exponent. The principal axis increases toward its upper or lateral end. More specific fragments override shorter matches. The support and size of the muscle vary by character.
3. Back in Blender, import the registration with `atlas = dict(np.load(registration_path))` and author a fresh take. Arms maps L and R to ordered rows of frame, elevation from the resting arm, plane measured from lateral toward forward, elbow flexion and inward twist in degrees. Chest rows contain frame, pitch and yaw. Use consecutive frames and a relaxed first pose. Posture controls are pitch, shoulder advance and slope in degrees.

```python
from operators import shoulder_motion, arm_clearance, tissue_rig
bindings = shoulder_motion.bind(obj, rig, atlas)
motion = shoulder_motion.bake(rig, atlas, frames, arms, chest, **posture)
adjustments = arm_clearance.separate(obj, rig, frames)
tissue_rig.sample(obj, rig, motion_path, frames=frames, bindings=bindings)
```

4. Save the new action. Run steps 2–3 of the upper-body motion section below on the new sample and rig. Then run `arm_clearance.audit(obj, rig, frames)` on the final evaluated character. This reports arm lengths, wrist positions and arm–torso and arm–arm triangle intersections. Strongly weighted patches omit the shoulder blend zone. Check oblique and rear views for residual folds. Recompute registration after editing morphology and motion caches after changing the clip.

The search minimizes fractional endpoint excursion over candidate shoulder rotations with a soft pose prior. The independent scapula bones glide over an approximate chest surface. These coefficients are animation controls. The solver does not infer biological joint forces. Clearance rotates free upper arms and preserves local elbow articulation. It can move a wrist off a target. For held contacts solve the hand and object constraints together and audit the result instead of using free-arm separation.

## Two-foot support and lower-body muscles

Use the same neutral carrier and upper-body inputs as above. With both soles planted, give shoulder_motion.bake a pelvis track of ordered (frame, lateral, back, vertical) offsets in metres from bind. Start at zero. For a pre-bent Rigify FK leg the reference must be the rest bones even if the file opens mid-action. The optional branch replaces lower-body animation. It clips height to the common reachable interval and rejects excessive horizontal travel. It assumes a fixed heel and toe, no step or turn. Check knee alignment and torso balance separately.

In Blender, use the following in place of step 3.

```python
from operators import shoulder_motion, arm_clearance, tissue_rig
bindings = shoulder_motion.bind(obj, rig, atlas)
motion = shoulder_motion.bake(rig, atlas, frames, arms, chest, pelvis=offsets, **posture)
arm_clearance.separate(obj, rig, frames)
bindings.update(tissue_rig.LEG_BINDINGS)
tissue_rig.sample(obj, rig, motion_path, frames=frames, bindings=bindings)
```

For the numerical step add `include=tissue_transfer.UPPER + tissue_transfer.LOWER` to reconstruct. Then install and run `footwork.planted_audit(obj, rig, frames)` in Blender. The ground plane is the initial lowest surface. The report measures the same sole vertices throughout, using metres. Check this plane against the stage before assembly. Use stance.pressure separately with masses and active support polygons for dynamic balance. A locked ankle does not establish balance.

## Upper-body motion on a registered support

Use a duplicate of the fitted carrier before fitting garments. The current adapter requires a metre-scale MakeHuman core with matching connectivity and vertex order, static relative shape keys, Rigify DEF bones in shared mesh space and consecutive frames starting at neutral. The sampled action must already be on the rig. Keep the original mesh, armature and static corrective layers. Run the following in order.

1. In Blender call `operators.tissue_rig.sample(mesh, rig, motion_path)`. This samples the evaluated cage with subdivision and geometry nodes excluded, plus the relative DEF transforms.
2. In AnimWeaver Python with SciPy call `operators.tissue_transfer.reconstruct(motion_path, atlas_folder, core_folder, targets, cache_path)`. The atlas needs the registered map.json and mapped.npz from the Z-Anatomy study, with local triangle indices, tendon flags and per-part binding palettes. Supply the same core targets used for the registration. The optional atlas is external to the package. Preserve its CC BY-SA attribution and license for adaptations.
3. Back on a fresh source at the neutral frame call `operators.tissue_rig.install(mesh, cache_path)`. This writes linear Tissue shape key tracks and adds a final Tissue tension modifier using animated scalar fields. The last stage tests projected triangle area over the sampled action and fades unsafe patches in material space. If it cannot converge, it disables tension and raises, keeping the keyed layer. Save a new blend. For a baseline mute the Tissue keys and disable the tension modifier together.

These correctives are clip-specific. Changes to timing, anatomy or rig pose require a fresh solve. Shared support, transverse scaling, tangential drag and crease relaxation approximate soft tissue motion. Section endpoints are inferred from the registered meshes and weights. The guard checks incremental face distortion, not self-contact or anatomical accuracy. Inspect the final evaluated surface before cloth simulation. Bake evaluated deformation for delivery to runtimes without geometry nodes.

### Upper arm and forearm on a finished take

For an existing skin with a driven elbow shape key, capture the **reference key** in armature coordinates, not a posed frame. Keep joint heads and the matched registration cage in the same bind space. Use the calibration targets of the atlas. The render mesh can be denser than the cage. Work in external Python with SciPy for the first step.

```python
from operators import arm_envelope
parts = arm_envelope.register(atlas, core, calibration_targets, cage, unit=metres_per_unit, right=True)
base, flex, stations = arm_envelope.envelopes(rest, triangles, edges, arm_weights, joints, parts)
np.savez_compressed(cache, rest=rest, base=base, flex=flex)
```

The two weight columns are upper arm and forearm. The three joint heads are shoulder, elbow and wrist. `stations` gives the longitudinal range and centre of exposed muscle in units of the relevant segment length. Check the named muscles against the limb, especially when multiple muscles share a short name. Pass the output to `arm_profile.bind_envelope(skin, rig, cache_data, channel=key_name)` in Blender with the loaded cache. Apply once to the original bind. It preserves the existing driver and adds flex only to that channel.

Check the same arm at rest, halfway through the action and at full bend under one neutral light. Compare joint positions, triangle orientation and the outer arm outline. The atlas supplies shape cues. The key controls contraction. Neither computes force or tissue collision. Preserve the registration credits with the study.

To check highlights, `look_response.skin_grain` takes dimensions in metres and stores a metric point attribute on the source mesh. Propagate this attribute through any geometry nodes. `practical_light.edge_strip` accepts the power of the open panel. Its flag reduces flux as the beam narrows. Use `receivers` for local lighting on a moving subject.

## Registered body sections

Use `operators.body_sections` in Blender before wardrobe fitting. For a MakeHuman body with the original body face order already registered to a basic Rigify rig, keep both in the same space. Supply explicit target files relative to the folder containing base.obj, default.mhskel and default_weights.mhw. Read the actual source target mix, never glob all targets as a single identity.

```python
from operators.body_sections import adapt_support, body_channels
key = adapt_support(mesh, rig, folder, targets)
body_channels(mesh, folder, targets, channels)
```

The first step requires a mesh without shape keys. It preserves the basis and adds Section fit. Optional depth is four positive ratios at hips, shoulders, head pivot and apex. Unmeasured depth is estimated. The second step accepts a map from channel name to (list of matching target paths, initial weight in [0,1]). Deltas are rotated into local bind frames. Turn off all channels and Section fit for the original. Check evaluated silhouettes and contact in the original action. This changes a support mesh only. It does not fit a costume or simulate muscle contraction.

`blender_motion.py` is an optional production module to import **inside an external Blender process**, through its CLI or a connected Blender service. It accepts native bpy objects and invokes existing native operators. It adds no launcher, MCP tool, simulator, scene model or animation codec to the AnimWeaver server.

The native operations and slotted-action handling are exercised against Blender 5.2.5 LTS. Run the native conformance tests against the actual DCC version used by a production; this is not a version-independent Blender API replacement.

```python
import importlib.util
spec = importlib.util.spec_from_file_location('motion', '/installed/kit/operators/blender_motion.py')
motion = importlib.util.module_from_spec(spec)
spec.loader.exec_module(motion)

# Caller authors the scene, solver parameters, range, forces and collisions.
bpy.ops.wm.save_as_mainfile(filepath='/project/assets/simulation.blend')
facts = motion.bake_point_caches(scene, [
    (None, scene.rigidbody_world.point_cache),
    (cloth_object, cloth_modifier.point_cache),
])
bpy.ops.wm.save_as_mainfile(filepath='/project/assets/simulation.blend')

frames = range(1, 98)  # 97 endpoint-inclusive samples at 24 fps = 4 seconds
cloth_delivery = motion.bake_deformation_motion(scene, cloth_object, frames, delivery_collection)
rigid_delivery = motion.bake_transform_motion(scene, rigid_mesh_objects, frames, delivery_collection)
motion.export_motion_gltf(scene, static_objects + [cloth_delivery] + rigid_delivery,
                         '/project/assets/motion.glb', first=1, last=97)
```

The functions do not choose resolution, solver settings, forces, material parameters, contact geometry, render engine or visual style. Source clips, native rigs, authored object animation and these evaluated results may participate in the same production.

## Assemble a character for Three.js

### Use existing files

```sh
animweaver inspect body.blend
animweaver inspect head.blend
animweaver tools body
animweaver assemble body.blend --parts bindings.json --out actor
animweaver inspect actor/shot
animweaver preview actor/shot/production.mjs
```

Save the `bindings` object returned by the body catalog as `bindings.json` after selecting the actual names and offsets. A minimal example follows.

```json
{
  "rig": "Body",
  "body": "Torso",
  "frames": [1, 48],
  "mounts": {"face": {"portrait": "head.blend", "bone": "neck"}},
  "skins": {"coat": {"object": "Coat", "reach": 0.03}},
  "solved": {"hem": {"object": "Hem"}}
}
```

Only `rig` and `body` are required. The body must already use that armature. The inclusive frame range defaults to the scene range. Set `fit_frame` if fitting happens before playback. Source simulations need valid caches. All object names identify current scene objects unless the entry includes a `file` pointing to another .blend with a free, independent object. File paths are relative to the JSON. A mount takes a portrait library or a free object, a bone, and optionally a row-major 4×4 `fit` matrix in world units. The default is identity. Choose `reach` in scene units. Use each hierarchy once. A wardrobe cut NPZ can be inspected for panels and sockets. Run `wardrobe.dress` and solve it before handing off its mesh.

The command writes `actor.blend` before baking, then `actor.glb` and a `shot` directory. It refuses an existing output. If baking fails after saving, the editable assembly remains available. Keep referenced dependencies and caches with the Blender source. Native import disables script auto-execution. Use trusted asset files. Dense grooms and long morph sequences may require substantial memory.

### Use native Python

In Blender, work at the fitting pose. Supply a weighted body, its armature, an unbound close-fitting garment and an already animated hem. Use the same units for the garment, body and transfer distance. Choose a head socket and a world-space fit delta for the portrait's scale, orientation and position.

```python
from operators import body_bind, blender_motion

portrait = body_bind.append_portrait(portrait_file, scene.collection)
parts = body_bind.assemble(
    rig, body,
    mounts={"face": (portrait, "head", fit_delta)},
    skins={"coat": (coat, 0.03)},
    solved={"hem": hem},
)
# Animate the body and native face controls, then capture the evaluated result.
delivery = bpy.data.collections.new("Delivery")
scene.collection.children.link(delivery)
objects = blender_motion.bake_character(scene, parts, range(1, 49), delivery)
blender_motion.export_motion_gltf(scene, objects, "/project/actor.glb", first=1, last=48)
```

The socket preserves local animation, including jaw, eyes and driven keys. Native hair travels with the portrait. Use a separate mount for rigid props. Weight transfer uses world-space rest triangles. Solved layers keep their own motion without an additional skin or parent. Supply each hierarchy once. The fit matrix does not weld the neck or solve collisions.

Keep the source .blend for editing. The GLB contains sampled object transforms and fixed-topology morphs. UVs and material slots come from the first sample. Native strands become swept meshes (`hair_sides=4`). Dense moving grooms can be expensive. A shorter range or an authored lighter groom reduces delivery size. For editable native skeleton tracks use `bake_armature_motion` separately.

Use `materials={source_material: portable_material}` on `bake_character` for explicit PBR replacements. Otherwise standard glTF properties pass through. Known conversions include a PBR approximation of hair, alpha for transparent/glossy film, and fixed Gamma applied to an image's RGB. Blender bump nodes are omitted. Supply a baked normal map for this detail. Animated node graphs and Cycles lighting are not reproduced.

Run `animweaver init actor.glb --out shot`. Check `asset-info.json` for source objects, roles, material conversions and animations. A single synchronized capture includes the final Blender sample and source FPS. Other timed clips receive independent shots with the first active by default. In Three.js, `runtime.instances.get('subject').parts` maps roles to node arrays including groups for multi-material meshes.

```js
import {isolateThreeInstanceMaterials3D} from 'animweaver/three-material-ops.mjs';
const coat = isolateThreeInstanceMaterials3D(runtime, {instance:'subject', parts:['coat']});
coat.apply(material => { material.roughness = 0.65; });
const {exportThreeInstanceGLB3D} = await import('animweaver/three-project-runtime.mjs');
const glb = await exportThreeInstanceGLB3D(runtime.instances.get('subject'));
// Call coat.dispose() to restore shared materials after the shot.
```

Save the returned ArrayBuffer as a GLB and use Blender's native glTF importer at the source FPS. The browser export includes the asset's current material overrides and native source clips. Supply an array of asset-local Three.js AnimationClips as the second argument for replacement motion. Project-level camera moves, instance placement, clip mixing schedules and procedural callbacks stay with the shot. Importing the delivery mesh does not reconstruct the original rig.

## Native bake persistence

For fixed-topology clothing, use `guided_cloth.capture(obj, cache["xyz"], first)` on a mesh with matching vertex order and local coordinates. Use `bake_deformation_motion` if the exported surface should include the evaluated modifier stack. The bake samples existing shape keys and writes the result only once on a separate mesh. Export that object with `export_motion_gltf`. In Three.js, load the GLB with `parseThreeGltf3D`, play the baked clip with `createThreeRuntime3D` and sample elapsed seconds from the first exported frame. For an end-to-end regression set `ANIMWEAVER_BLENDER` to the executable and run `npm test`.

`bake_point_caches(scene, [(owner, cache), ...])` requires an already saved `.blend`. Object-owned PointCaches use native disk caching. `owner=None` identifies the scene's rigid-body world, which uses its native bake stored with the saved `.blend`. Toggling the rigid-body world's disk flag is not supported by this operation. Object cache flags are configured before advancing the dependency graph for any world bake. Save the `.blend` after baking to persist the state.

The result reports each cache's range, baked flag, disk flag, storage and native info string. An existing native bake is reported rather than freed. Rebuilding a changed simulation requires explicit native cache invalidation/freeing and rebaking. The helper preserves the caller's scene frame. It is not a general cache manager for fluids, geometry-node simulation zones or every DCC solver.

Keep `simulation.blend` and its native `blendcache_simulation/` directory together when transferring a source. Images can be packed into the `.blend`; point-cache files remain dependencies. Test by reopening in a new Blender process and querying out-of-order frames. The included production retains source evaluated fingerprints and spatial probes for that check. Baked-state booleans alone do not establish that a delivery is reproducible.

## Evaluated motion to native animation

`bake_transform_motion(scene, objects, frames, collection)` captures evaluated mesh objects' world transforms into new, parentless native objects with ordinary location/quaternion/scale keyframes. It captures geometry at the first frame and retains materials. Use it for rigid/static geometry, not a mesh whose shape also changes. Animated shear is rejected because the written TRS tracks cannot preserve it. Original objects, constraints, physics and source mesh data remain in place.

`bake_deformation_motion(scene, source, frames, collection, progress=None)` samples evaluated geometry, including its declared modifier stack. It requires a stable vertex/index layout and rejects changed topology. A new native mesh retains first-sample UVs/materials; subsequent positions become relative shape keys with linear one-hot interpolation. World transforms are captured as TRS tracks. Source geometry, modifiers and solver settings are not replaced. Failed capture removes helper-created delivery objects/meshes and restores the scene frame.

`frames` must contain at least two increasing integer frame numbers. The native scene's fps determines time. Capture densely enough for the requested motion; this helper does not invent missing intermediate physics. The original physics source can still be resimulated at a different quality or time step and recaptured.

This is a finite, fixed-topology delivery representation. Storage and evaluation grow with vertices multiplied by samples. It does not establish a scalable long-form geometry-cache solution, changing-topology transfer, animated UV/attribute delivery, or a general Alembic/USD importer. Those can remain native DCC/offline workflows until a suitable explicit interchange is chosen. The bpy source and native cache remain authoritative and editable.

`evaluated_mesh_digest(scene, object, frame)` fingerprints actual evaluated local positions/index order and reports its world matrix. This is a factual inspection helper, not an assessment of motion or appearance.

## Evaluated armatures to native bone animation

`bake_armature_motion(scene, source, frames, collection, tolerance=1e-5)` copies a native armature's rest hierarchy and captures its evaluated object and pose-bone transforms. Blender's own `bpy_extras.anim_utils.bake_action_objects` performs the visual bake. IK, constraints, drivers and animated parents can contribute to the evaluated source without remaining dependencies of the returned rig.

```python
captured = motion.bake_armature_motion(scene, source_rig, range(1, 182), delivery_collection)

# The caller retains the existing mesh, vertex groups and Armature modifier.
# For this example the source mesh is parented directly to source_rig.
mesh = source_mesh.copy()
mesh.data = source_mesh.data.copy()
delivery_collection.objects.link(mesh)
mesh.parent = captured
mesh.matrix_parent_inverse = source_mesh.matrix_parent_inverse.copy()
mesh.modifiers['Native skin'].object = captured
```

Preserve the actual skinning relationship, including object transforms, parent type/bone and parent inverse. Assigning a different parent can reset Blender's parent inverse; copying just vertex weights is insufficient. Bone-parented attachments need the same care. The helper creates only the armature/action. Copying meshes, remapping their native modifiers, and capturing independent object, morph or other animation channels remain explicit caller operations.

The returned armature is parentless, with ordinary object and bone location/quaternion/scale keys and linear interpolation. It has no source constraints or animation drivers. Source objects, controls, actions, rest data and weights remain unchanged. The helper restores the caller's frame/subframe, and removes its own object, armature data and action if capture fails. It checks every requested sample against the evaluated source's object and world-space bone matrices, rejecting nonfinite results or a residual above `tolerance`. Constraint-produced shear can exceed what native TRS keys represent and is not silently accepted.

As with the mesh helpers, use increasing integer frames and enough samples for the requested performance. Exact agreement at samples does not establish exact motion at unsampled subframes. This captures TRS, not B-bone curvature, custom-property animation, animated rest data or arbitrary modifier/material channels. It does not generate a rig or weights, infer anatomy, retarget a different skeleton or establish universal rig compatibility. Existing native skinning remains the delivery representation; it does not become one mesh shape key per frame.

## Export, preview and offline frames

`export_motion_gltf(scene, objects, filepath, first=..., last=...)` uses Blender's native selected-object glTF exporter with Scene sampling, morph animation and camera export. It combines the selected objects into one animation and shifts the start to zero. A source frame range 1–97 at 24 fps yields a 4-second native glTF clip. A 96-frame movie samples source frames 1–96; the endpoint remains available for interpolation. Selection, active object, frame and playback range are restored.

Only glTF-compatible material/animation properties survive export. Unsupported procedural shader graphs or light types need explicit conversion/baking or a renderer-specific source. The example uses an image-textured Principled material and retains the original area-light setup for Cycles; its Three.js light/environment setup is separately authored. Matching motion does not imply identical shading between renderers.

For offline output, use Blender directly on the saved source, for example:

```sh
blender --background assets/simulation.blend --render-output /new/frames/frame-##### --render-format PNG --frame-start 1 --frame-end 96 --render-anim -- --cycles-device OPTIX
ffmpeg -framerate 24 -start_number 1 -i /new/frames/frame-%05d.png -c:v libx264 -crf 16 -pix_fmt yuv420p -movflags +faststart /new/film.mp4
```

`OPTIX` is the example workstation's Cycles backend, not a kit requirement; select an available backend for the actual machine. Resolution, samples, color management and camera are declared in the `.blend` or the caller's native command/script. Render into a new directory and retain PNG/EXR frames when those are the required delivery. An MP4 does not replace the editable source, cache or full-resolution frames.

### Releasing a rigid prop

For opposing pads on an articulated hand, use `operators.pad_clearance.seat_on_mesh(skin, prop, frame, groups)` inside Blender on a copy of the skinned mesh. Each group is a pair of bone-name prefixes and a displacement sign along the prop's local Y axis. Use a closed, single-layer prop, metric transforms and render-level subdivisions. An example group is `(("finger2-1.L", "finger2-2.L", "finger2-3.L"), -1)`. This changes rest vertices. Check evaluated triangle overlaps and tip distances through release, including side edges where the projection can miss rim contact. Start free flight at loss of opposing contact. Carry forward the actual pose and angular velocity at that instant.

For collision after fracture, use `operators.impact.rigid_contacts` in a Python environment with SciPy and optional MuJoCo (tested with 3.3.7). Pass separate local convex point clouds, masses, origin positions, WXYZ orientations, origin velocities, world angular velocities and an increasing time array, in SI units. For a rotating parent with center C and velocity V, each fragment origin P inherits `V + cross(omega, P - C)`. Author cut geometry separately. Avoid overlapping convex proxies at initialization. Sample the bake at the shot's physical times, which can be nonuniform during slow motion. The contact list contains time, body indices (ground is -1), position and normal impulse. Group persistent contacts before driving sound or spray. See `tests/test_impact.py` for a minimal drop and a two-body collision.


## 双人接触与落地

paired_motion.shared_anchor 接收世界坐标、两条链的可达半径和各自末端相对接触点的偏移。先求共同目标，再用 stance.hinge 做两链 IK。不可达时根据返回残差改步距和躯干，不要靠拉长肢体消除间隙。plant_height 给出平踩时根节点高度上限，蹬地换用 stance.pivot，flight 传入实际飞行秒数和重定时相位。重力弧线只驱动指定点，不包含整身动量守恒。

交付前从求值网格跟踪同一批鞋底顶点，排除主动滚脚和换步。另查手指与衣袖表面，最近顶点距离不能证明没有穿插。相机跨切点跳变时切开快门采样，避免前后两个机位进入同一帧。回归见 tests/check_paired_motion.py。

### 录屏节拍与双人骨架

两名角色使用同一骨骼命名和测量表时，可以在带 SciPy 的 Python 中分别创建 `partner_motion.Partner(rest, face, scale, sole)`。face 取 1 或 −1，scale 是相对于测量表的整体倍率。先以 `beat` 标出节拍上的根位置、重心下沉量、转体和左右手任务，再用 `base` 和 `step` 定支撑转换。手部任务从左到右填写。比如 `pull @chest` 表示左手回收、右手指向对方胸部，`&neck` 在颈侧预留手掌厚度，A 的 `=R` 与 B 的 `=L` 可以共用接触目标。

`solve_pair(rest, (a.setup(), b.setup()), times, sweeps=...)` 返回命名骨骼的局部旋转、根位移、世界空间解剖点和头部方向。输入时钟统一使用秒或统一使用源帧号。采样时间映射到 Blender 帧后，`partner_capture.drive` 写骨骼，`follow` 将头部运动传给已绑定的发束导线。两者均在新装配的角色副本上执行。表情可沿同一时钟用 `portrait_run.action_track.Intervals` 插值，并由 `key` 单独驱动原有表情、眼球和下颌。

焦距和焦平面都逐帧记录时，`partner_capture.protect_lens(camera, action_depth)` 可让近裁剪面穿过遮镜的墙体。action_depth 取焦平面到最靠近镜头的表演物体的最大距离，并留出余量。用 `actor_pass` 从求值网格和毛发提取低分辨率覆盖样本。合成端的 `impact_finish.smoke_plate` 以覆盖样本遮挡烟尘，`exposure_trail.short_shutter` 只在同一镜头内部取相邻帧。切点两侧保留原曝光。投影检查和骨长回归不能代替手指、皮肤和衣物的碰撞检查。测试入口为 `tests/check_duet_pass.py`，可选参数是导出的骨架测量 JSON。

### 录屏驱动的双人打击

1. 用 `combat_clock.observe(video, frames, (x,y,w,h))` 读取游戏画面。源帧号从 0 算，取样间隔由实际画面更新节拍决定。记录画面差分、光流、亮度、高光占比和饱和度。动作意图、手别、支撑和命中部位仍需按原速及慢放判断。
2. 向 `combat_clock.solve` 传入两套 `Partner.setup()`、观测、接触事件、扫腿和切点，fps 填源录屏帧率。事件要落在采样点上。求解器只在锚点之间重排动作进度。先解全身和接触，再按接近速度和质量估算冲量，错开骨盆、胸廓和头部的响应，重新求解双人 IK。换角度回放同一击设置 `replay=True`，保留相机和画面响应。
3. 绑定骨骼后调用 `contact_corrective.install`，仅传入首次接触的真人物事件。将返回的 `world` 写回对应事件。检查受力层、形键前后和翻面。局部压缩与回弹由蒙皮形键近似，指定深度不等于实测穿入量。
4. `impact_lens.direct` 按镜头拟合视角并将受力点投影到画面。双人特写给 `Shot` 指定第二目标 `counter` 和 `readable=("A","B")`。允许头颈协同构图时，把同一份分镜作为 `shots` 参数传给 `combat_clock.solve`，让 `impact_lens.open_pair` 在末次 IK 前调整相应镜头里的朝向。仅用于有硬切的特写。验收时看成片里眼线、下颌和手的实际遮挡，不能只看标记点。
5. `impact_paint.impact_trail` 用投影点、速度方向和命中后秒数绘制冲击或扬尘。切镜前截断残留。另存不含合成特效的画面。用 `pose_compare.pair` 按整数源帧步长并排输出，传入慢速路径可同时生成慢放。检查用 `tests/check_combat_clock.py`，可追加含 Performance.npz、events.json、impulses.json 和 correctives.json 的目录。

### 前景手部与遮挡

- 先在参考画面上量眼、腕、掌指关节和指尖的归一化位置。需要明显透视的抓取可用 `foreshorten.apply`，相机信息和腕部目标必须与该段镜头一致。对已解算且允许改变肩关节方向的手臂，`screen_performance.lead_hand` 会用画面射线与肩到掌指关节的可达球相交。未命中时投向切线，保留误差，保持肘部屈伸和指姿。
- 近景自由手用 `hand_projection.match_hand(tracks, rest, rows, frame=..., knuckles=..., tips=..., trace=..., side="L", dorsal=True)`。rows 采用完整表演时钟上的相机采样。选露出手背的清晰帧，按食、中、无名、小指顺序给出四个掌指关节和四个指尖的二维位置。trace 每行是帧号、腕部 u、v、影响量，左上为原点。视线方向与指序矛盾时会报错。算子联动肘腕、前臂旋转和三节指骨，拇指按内收处理。只用于同一手势段。输出 projections 是锚帧拟合值，reach_error 是各帧腕部目标超出可达范围的距离，最终用 FK 与渲染校对出画和遮挡。不要在承担接触约束的手上套用。
- 对背击等需要覆盖受击者的镜头，`fight_exposure.finish` 的 drive 模式可显式开启 `brush=True`。墨迹沿投影方向铺展，可用事件字段 brush_angle 指定从画面向右顺时针计的弧度。用无特效渲染检查接触。需要冲击模糊时，在落字之前调用 `impact_finish.zoom_exposure`，travel 表示曝光期间的相对推进量。
- `surface_grip.apply` 根据对方颈侧表面确定手腕和指节。拇指外展由 thumb_opposition 控制。输入骨架必须包含实际手指链。通过 `screen_performance.fit_insert` 拟合局部机位时，各关键帧应有对应的可见点和权重。拟合好的镜头设置 Shot.pinned，避免二次单点追踪覆盖构图。
- 要单独核对透视，可先用 `screen_performance.fit_view(tracks, shot, frame, marks, vectors=...)` 联合求解机位、画面倾角、取景范围与焦距。marks 为点名到 (u, v, 权重) 的映射，左上为原点。vectors 接收 (起点名, 终点名, Δu, Δv, 权重)，例如眼线和腰到眼睛的投影。选用不同深度的点，给遮挡点低权重。view 可传 (主体指向镜头的世界方向, 权重)。返回单个 Shot 关键帧，原表演不变。用 `impact_lens.direct` 重新投影接触特效，再用 `ensemble_orbit.key_window` 将指定范围的相机采样写入原四元数相机。若自由手需要另行调整，保留一张只改机位的同帧对照，禁止重定位承受接触约束的手。
- 慢放镜头用 `shot_clock.take_samples` 取得实际曝光时刻，交给 `contact_view.clear_insert` 查遮挡、`contact_window.contain` 校验眼线和指尖边界。两者均保留小数时刻。相机同一通道上不同关键帧应间隔超过 0.01 帧，避免写入时合并。
- 需要压低毛领等柔性配件时，选取稳定接触帧，用 `contact_window.deflect_detail` 在求值网格上作遮挡检测并生成受压形键。测量可用小数帧，压力区间两端仍用整数帧。仅限两端有硬切、接触区域稳定的短段落。重新提取遮罩后检查有无指节穿插，射线统计只覆盖传入的配件。

### 遮挡下的双手与转身背击

- 先看出画前后数帧，标记拳峰、袖口和肘的出现顺序。使用 `hand_arc.trace` 时，每行填源帧、归一化画面横纵坐标、相对肩部向远处的深度（臂长倍数）和混合权重。相机行取自同一曝光表。用 `cover=(开始遮挡, 收紧, 开始露出, 完全露出)` 跟随头部轮廓，用 `sweep=(起, 止)` 调整肘部展开。手掌在遮挡时的深度属于推断，须看完整前后帧。
- `hand_arc.fan` 的每行填写源帧、影响量、闭合量和指间张开倍率。按原指骨各节方向解弯曲，拇指独立对掌。特写中已有一只手在接触时，可对另一只手使用 `foreshorten.counterpose(..., preserve_support=True)`。近身抓取用 `surface_grip.articulate` 再接 `surface_grip.stabilize`，并将新建的掌骨和拇指通道一并交给 `partner_capture.drive`。
- 调整体型后，在安装接触形键之前执行 `catalog_pose.refit_hand_bind(body, rig)`，检查形态键造成的共同平移量。此项适合手骨仍在原始绑定位置的相对形态键模型。若骨架已随形态调整，请先核对静止姿势，避免重复补偿。
- `turn_contact.restage` 按进退步、双方支撑和臂长，把原有的双人转体段改为拳峰触背。击中帧需在双方动作表中。保留后续回放的时间，将新冲量更新进事件表。若背心在击中之前就被压离拳面，安装形键后可用 `contact_corrective.limit_compression` 测量服装外表面并限制正向压缩。最近距离只表示局部接近程度，仍需检查穿插和拳头朝向。
- 重新提取角色遮罩，在 `fight_exposure.finish` 的 drive 段启用 `read_contact=True`，同时检查无合成特效版。运行 `tests/check_hand_arc.py` 时传入本例的成片目录和绑定测量 JSON，核对手腕、拳峰、展开与受力表面。

## 发力、制动和镜头复核

kinetic_chain.distributed_pose 用绝对朝向和静止关节位置串起各段支点，可单独控制骨盆、腰椎与胸廓。锁骨绕胸骨端转动，肩关节起点必须同步进入 IK 与蒙皮。分区使用 Blender Corrective Smooth，避开已锁定的手脚和脸。

normal_impulse 以 A 到 B 的接触法线、接触前相对速度及两个有效质量求一对反向冲量。接触前需统一时间基，不能用慢放帧数直接代替物理时间。recoil 对各支撑部位给出临界阻尼响应。该近似不处理摩擦、长时间挤压或全身逆动力学。时序验收须看不切镜的全身动作和鞋底顶点，特别检查预备动作、末端制动、反作用、落脚四段。见 tests/check_kinetic_chain.py。

眼部近景要同时复核上下睑、睫毛线、虹膜遮挡与角膜高光。若使用独立角膜反射通道，按光源与相机半向量在动画法线上找高光，用场景射线检查遮挡。逐帧对照眼眶轮廓，避免只移动瞳孔导致露白。

## Rigify 人体压力测试

在 Blender 内调用 operators.rigify_fit.basic_rig，输入米制八点脊柱，左右肩带到手掌、髋到趾端及脚跟标记。内部启用随 Blender 安装的 Rigify Basic Human，保留元骨架和控制器。world_fk 按父子依赖分批键控，使用世界空间静止姿态旋转差。只绑定 DEF 骨骼。轴向分段用 split_weights。参考流程在 productions/Rain/Plumb 与 Balance。

- 用 mh_core.read_core 和 costume_bind.bind 获取连续支撑体。surface_skin 仅在预筛选的同侧同层网格间传权，避免腋下跨层。极限外展时，双四元数会使混合胸廓和上臂的点向外鼓，使用 layered_skin 局部混合线性蒙皮，排在矫正平滑前。
- 短靴和长靴通过 rebind_footwear 单独传入左右顶点。collar 是踝点上方的过渡起止高度，超过上界的靴舌即使前探也跟随胫骨，低处仍按前掌轴分配鞋底。按实际楦形设 toe_width，提踵必须转动后足，保持趾端朝向。使用 footwork.sole_audit 检查实际支撑面、间隙与穿地。
- 回归 tests/check_rigify_fit.py 覆盖旋转后的脚轴、靴舌、后跟、趾缝及权重和。压力测试至少看同一控制架的灰模与穿着、前侧后视及活动全过程。与胫骨刚性变换的差异不是可见裂缝距离。
## 动作代理与渲染资产分离

导出运动控制网格时，保留原始渲染资产的层级、材质槽、UV、毛发及细件映射。用代理传递姿态，细件跟随裁片、发根跟随头皮。先在同一静止姿势下对比原工程和绑定输出，固定镜头、照明与采样核查外观，再检查运动。雨寺 Optics 中，合并网格和统一基础材质丢失了原皮革、羊羔绒及五金；提高采样无法补回。未完成外观回接的工程须注明仅为动作测试。

### Balance a planted take

With the Blender cage sample in AnimWeaver Python, call `stance.volume_balance(skin, tri, fps)` on a closed, consistently wound surface. It estimates pressure margin in metres from the motion of its uniform-density volume centre. A negative margin indicates that the predicted pressure centre leaves the initial sole hull. Do not use for steps, lifted heels, changing support, carried loads or contacts with the environment. Rapid changes in angular momentum and moving mass distribution are omitted.

If needed, call `stance.support_shift(skin, tri, fps, margin=0.024)` with SciPy and OSQP to estimate bounded, temporally coupled horizontal corrections. Save the array. In Blender run `stance.replant(rig, frames, correction)` on the free take before installing tissue. The adapter needs a translation-only torso control on an existing FK action. The prior action remains stored. Re-sample the full cage, measure the new margin, reconstruct tissue from the corrected transforms, then install and check the evaluated soles. Do not report the linear predictor as the achieved margin.

## Moving support, muscle contact and joint volume

This branch uses the same registered bodies and FK controls as the two-foot example. Read the rest hip, knee and ankle heads in L/R order, in metres. The volume input is the absolute signed volume of the closed neutral cage in cubic metres. The reference_volume keyword sets the baseline for the cube-root size ratio. The clipped ratio changes stride length, lateral stance, centre preview smoothing and brake depth. It does not estimate strength. Timing remains authored.

```python
from operators import stride, shoulder_motion, arm_clearance, tissue_rig
plan = stride.travel(legs, volume, frames, steps, fps=fps, braking=sink)
bindings = shoulder_motion.bind(obj, rig, atlas)
shoulder_motion.bake(rig, atlas, frames, arms, chest, stride=plan)
arm_clearance.separate(obj, rig, frames)
bindings.update(tissue_rig.LEG_BINDINGS)
tissue_rig.sample(obj, rig, path, frames=frames, bindings=bindings)
```

Steps contain side, last stance frame, landing frame, forward route increment in leg lengths, absolute heading in degrees, and swing height in leg lengths. The initial facing direction is -Y. Positive yaw rotates toward +X. Brake keys contain frame and positive drop in leg lengths. Plan a level floor with at least one support throughout. Feet stay level, with yaw changing only during swing. Save plan fields except controls for later stages.

In scientific Python use stride.support(skin, tri, active, fps, correct=True) on the cage sample. In Blender, stride.redirect(rig, frames, plan, xy) applies the returned XY correction to a duplicate action using original foot targets. Resample once, then use tissue_transfer.reconstruct with include=UPPER+LOWER, contacts=True, joints=True. The pressure solve uses uniform volume density and ignores angular momentum. Check achieved margins with the resampled cage and actual active windows. Use footwork.audit_steps(obj, frames, active) after installation to measure fixed sole vertex drift.

Contacts resolve additional overlap between moving muscle section spheres, then transmit the corrected centre curves through the fascia driver. Radii and excursion caps are approximations. Joint modes close the open boundaries of elbow and knee patches with centroid fans. They correct volume relative to the first sample with bounded normal displacement. Inspect the installed cage with tissue_contact.territories and capped_volume. Do not treat pre-install predictions as measured errors. Topology and weight labels must match the registered MakeHuman carrier.

## Load-aware planted motion

For a metre-scale, Z-up Rigify FK carrier with a consistently wound closed skin, neutral first frame facing -Y, and planted start/end, capture using effort_rig.capture in Blender. Keep an L/R boolean support schedule from stride. In scientific Python run effort.evaluate(data, active), effort.timing(result, fps), then effort.plan(data, stride_path, result, times). Apply via effort_rig.apply_plan to a fresh copy of the original action. Capture again and use effort.refine to correct the pelvis against the moving support patches. Reapply from the original, evaluate with the initial mass_model, and pass excitation=result["drive"] to tissue_transfer.reconstruct. Use footwork.audit_steps with flat windows for active and all planted windows for rolling. See productions/Rain/Impulse.

Uniform density and segment quadrature approximate mass and rotational inertia. Contact distribution uses nonnegative friction rays. Inspect residual forces and moments, especially at contact switches. Joint loads are net moments, sagittal drives use editable lever arms and shared strength priors. No airborne intervals, external loads, or measured muscle recruitment. The heel/arch/ball solver feeds an ankle and hinged toe on this rig.

## Captured gait on the Rigify carrier

Use operators.mocap.read_bvh on the CMU MotionBuilder ZYX release with its initial registration frame. The reader removes that frame, unwraps Euler channels and filters before integer decimation. Use carrier(mesh,rig) in Blender after shoulder_motion.bind. In scientific Python call retarget(p,r,rest,fps=24) on level walking clips. Use the same fps for import and transfer. The output retains source timing and adapts the contact trajectory to the soles. lock_flat=True holds flat-foot heading, leave it off for intentional planted pivots. No flight detection. Use short local paths in metres, with neutral target facing -Y.

Pass the result to mocap.bake and arm_clearance.separate. Keep frame 1 as the neutral registration for effort_rig.capture and tissue_transfer. Render from 2. For inverse dynamics of an excerpt already in motion, build inertia on frame 1, exclude frame 1 from the motion arrays and pass reference=skin[0], mass_model=model and moving_edges=True to effort.evaluate. Prepend a zero to each muscle drive before reconstruction. Check final mesh contacts after muscle application. Coordinate the light rig with long camera moves.

locomotion_features returns pelvis-local feet, velocities, support flags and future path/facing. Call match(rows, pose, travel, facing, contact) to retrieve a compatible frame index, adding two only for Blender playback. A match is a candidate, not a synthesized transition. Inspect the retained distance and available directions before using a sparse library. See productions/Rain/Cadence.

## Continuous walk, run, turn and brake

Use locomotion.sequence(paths, fps=24, overlap=9, search=12) for CMU MotionBuilder BVHs from the same registered skeleton. It checks bind offsets, searches overlapping ankle, toe, knee, elbow and wrist trajectories, aligns the direction of travel, blends global rotations along the shortest arcs and reconstructs positions down the tree. Horizontal root velocity is blended separately. Match windows must contain travel to infer heading. The return values are world positions, rotations and inclusive zero-based cut windows. Inspect the estimated transitions before adding constraints. See productions/Rain/Relay.

Capture target rest geometry with mocap.carrier. Use mocap.retarget(p, r, rest, lock_flat=True, running=True) on level-ground locomotion. Running allows empty contact frames, and holds the measured heading over each support when locked. Leave locking off for a planted pivot. Swing and flight come from capture with a pelvis arc prior. Contact detection uses low marker speeds and toe height. It does not support stairs or external loads.

For matching MakeHuman vertex order, add locomotion.hand_fields(core, targets, neutral) to the take. Call mocap.shape_hands(mesh, take) before arm clearance and sampling. Reserve animated=True for after tissue_rig.install because it creates animation channels. Hand opening is inferred from speed and elbow flexion. Audit the final deformed body for contact after the hand keys are attached. The arm audit excludes the blended armpit and does not measure finger-to-finger overlap.

For a continuous excerpt, pass moving_edges=True and allow_flight=True to effort.evaluate with the neutral reference and mass model. During flight both reactions are zero. The residual is the unresolved wrench and can be large on noisy or blended capture. Do not interpret an empty support patch as a valid center of pressure or feed it into the planted balance solver.

Free arms on wider bodies can use arm_clearance.separate(mesh, rig, motion_frames, limit=9, girdle_travel=0.032) on a disposable FK take in metres. This shares clearance between shoulder translation and upper-arm opening. Exclude the calibration frame and restore the source FK rotations before changing strategies. Travel is an optional geometric correction, not a clavicle dynamics model. Leave at zero for locked shoulders. Audit evaluated triangles after modifiers. If applied after tissue sampling, the tissue fields retain their previous activation history. Resample before making force claims.

After skin and muscle modifiers, arm_clearance.compress_contacts(mesh, motion_frames) measures triangle contacts, projects them onto the neutral cage at frame 1, and keys a bounded normal displacement. It requires a registered cage, outward normals, unchanged topology, metre units and a short contiguous sequence. It caches evaluated points for the whole take. Check the returned after and rejected counts. When a contact persists, use separate with margin=0 on free arms for the residual, then reopen and audit. The surface adjustment is a local approximation with one activation curve. Check the finished clip for popping and unintended compression. No finger collision or momentum model is implied.

For adult MakeHuman studies use mh_core.build_core(core, mh_core.body_mix(core, muscle=-0.4, weight=0.6, female=0.0, senior=0.2)). Supply the required CC0 macrodetails files in core or core/macrodetails. Muscle and weight span [-1,1], female and senior span [0,1]. These are target interpolation factors, not physical quantities. The rest skeleton uses the morphed helper vertices. In Blender use mh_core.follow_segments(rig, source_rigify, frames) for in-place direction studies. Ground separately. This does not lock feet, transfer finger motion, simulate fat, or select age-dependent posture.

### Body interaction studies

Use body_tasks.regional on registered mh_core vertices for bone-relative thickness offsets and a lower abdomen mask. It leaves joint markers unchanged. step_targets holds support yaw and moves one foot at a time. paired_reach calls stance.hinge for independent arms and legs. Inspect the returned endpoint residuals before baking local_keys via mh_core.bake_task. The transfer_task example uses the same timing for all bodies, interpolated torso rotations, inferred finger closure and a damped displacement field. It is a kinematic example, without a friction or balance solve.

For props whose dimensions may change, rail_fit takes a local vertex sweep (x,y,z,frame), a hold interval and a nominal lateral distance in metres. Check both sides separately after fitting. This measures a square rail clearance using sampled vertices, not triangle intersections, contact forces, finger opposition or perceived load. Keep authored prop dimensions locked when the brief requires the same object.

For fixed furniture use body_tasks.transfer_task with capture=(seat_bvh, box_bvh), payload in kg, and seat_offset calibrated using a neutral trial. The optional capture_channels mapping uses CMU 143_18 and 143_11 at 24 Hz, phase resampled to the study. Only trunk pitch, pelvis height and bilateral hand-height timing are transferred. Lateral support shifts, steps and grasp are procedural. supported_load integrates a damped vertical spring with gravity and level support, with prescribed horizontal motion. Forces act at virtual bilateral supports. This is not a free rigid body or a finger friction solve. lumbar_load is the external moment of the box about spine05, not a muscle-force or safety estimate. Re-run the solver after changing payload before rebaking.

### Optional load transfer
With MuJoCo (tested 4.2.0) in the authoring Python, use the 9 s, 24 fps transfer task in metres, Z up. No Blender Python install of MuJoCo needed for playback.

```python
from operators.body_tasks import transfer_task
from operators.lift_dynamics import attempt, arm_inverse
take = attempt(lambda opts: transfer_task(core, mix, capture=clips, payload=mass,
    seat_offset=offset, dynamics=opts), mass, limit)
left = arm_inverse(bones, take, "L")
```

The two handle pads share a carrier. The box is free. Limit (Nm per side) bounds vertical drive using the larger planned horizontal lever. It does not clamp inverse dynamics or contact impulses. Inspect trials, success, pad_loads and errors. Failed plans use a short withdrawal. This planner assumes transfer_task timing and handle geometry. Use simulate separately for contact analysis. No physiological strength inference.

### Cross a low rail and stop
Use operators.mocap.read_bvh at 24 fps, then operators.clearance.cross_stop(core, targets, p, r, distance=1.7, height=.18). Pass its result to mh_core.bake_task with the same body mix. Coordinates are metres, forward -Y, origin at initial projected pelvis. Requires an alternating straight walk with double support and space for a recovery step. See productions/Rain/Clearance and CMU 16_15 in Rain/Relay. The timing is captured walking, not recorded obstacle traversal. IK adjusts swing and stance. No impact or fall simulation. Check evaluated skin at subframes before using other heights or clips.

### Sparse motion without BVH
Use operators.intent.solve(core, targets, point=[.19,-.40,1.97], axis=[0,-.36,1], side="L") and pass the take to mh_core.bake_task. Target is fingertip, or middle knuckle with closed=True. Alternatively supply ceiling=1.305 for an overhead clearance event. SI units, 24 fps, -Y forward, peak near midpoint. Sample in productions/Rain/Intent. Requires the same registered MakeHuman core as body_tasks.
The planner ranks stance, heel raises and a reversible forward step with either foot. Root, spine and active shoulder are optimized over 17 knots with acceleration regularization. Distal IK follows. Inspect plan, scores (plans order), tip/goal and foot_error. Nearest feasible attempt may miss. Validate final mesh against the prop. This uses a trunk projection proxy, authored timing envelopes and a flat floor, not forward dynamics, automatic threat detection or impact simulation.

### Forward impulse and timing
Use operators.intent.solve(core, targets, point=[-.09,-.99,1.32], closed=True, frames=72, peak=36, impulse=dict(energy=50,tempo=1,count=1,withdraw=False)). peak is the reference pose knot. Read events for actual peak times in frames. 24 fps, forward -Y. For an absent contact set withdraw=True and move the rendered target clear before arrival. count accepts one or two strikes.
operators.impulse.transfer simulates four axial effective masses with internally paired drives and a compliant 4 kg target. Energy is a timing input, not measured impact energy. The reduced coordinates map to optimized pose groups before limb IK. Inspect pad, impulse, base_impulse, momentum and tip. Contact is modelled along one axis only. Verify reach, mesh clearance and support separately. This does not solve full-body torques or infer human capability. See productions/Rain/Pulse.

### Multistage two-hand tracking without capture
Use operators.tool_path.carry_path(core, targets, times=seconds, controls=poses, steps=contacts) and bake via mh_core.bake_task. See productions/Rain/Sweep for six body profiles. Z up, forward -Y, SI, radians, 24 Hz. Input events begin at t=0. Each pose has pelvis offsets XYZ, trunk yaw/pitch/roll, reach from spine, handle height relative to hip, handle yaw and elevation. Each nonoverlapping step gives foot index (0 left), start, landing, relative XY displacement and absolute yaw. The clip supplies foot choices. Optional world_path=(timestamps, xyz, xyzw) accepts a rigid path in actor stage coordinates. Inspect path_error for projection onto the two arms' reachable region, plus residual for limb closure. The tool is centered at tool with axis along rotated X. orientation is Blender WXYZ.

pace rescales time, attack eases each segment (0.5 to 2), amplitude scales torso and tool angles, lead advances pelvis yaw relative to torso in seconds, brake damps corrections. Test changes against contact margin. preview_control.sample_path also works independently with arbitrary control dimensions and optional quaternion keys.

predict uses receding-horizon linearized ground wrench tracking with a terminal center of mass capture objective. Acausal filtering and stance.balance_fk follow offline to project support with the actual sole hulls. Requires OSQP and SciPy. Inspect initial_margin vs margin, force and residual. The point masses include limbs and two samples preserving a uniform rod's transverse inertia. No individual muscle torques, no reaction to unexpected collisions and no automatic step search in this adapter. Failed support should be addressed in the path or timing. Avoid assuming feasibility from a good grip alone.

### Choreography search

Use Python from the package root. Pass the same MakeHuman asset directory and target mix as for carry_path. Units are metres, seconds, kg, +Z up. The default generator faces -Y and expects a ball moving toward +Y across y=0 in 0.95–3 seconds.

~~~python
from operators.choreography import compose
solutions, log = compose(core, targets, [0,-5.355,1.38], [0,4.5,0],
                         [0,-1.14,1.02], budget=12, count=3, seed=11)
~~~

Each solution includes the rig tracks, ball, tool, axis, selected end, lane, candidate index and 1-based nearest target frame (contact). Each log row records the candidate metrics or rejection. Fewer solutions may survive than requested. Lanes may repeat. Inspect the lane values before building a comparison grid.

Default proposals sample footfalls, depth, timing, attack inclination and tool end within a dodge, swing and recovery sequence. For new sequences supply generator(origin, velocity, target, *, radius, length, seed, budget) yielding (recipe, (lane, end, loft)). Recipe contains carry_path keyword arguments including times, controls, steps and length. Optional tip_event=(seconds, end, xyz, window_seconds) constrains one end (+1 or -1) in playback time. For this task keep lane in {-1,0,1} and loft in radians. Use preference=lambda metrics, motion: -0.01 * metrics["frame"] to favour earlier contact after feasibility filtering. Ranking adds motion-space separation to the score. choose also works independently with (score, same_size_feature_vector, payload) rows.

At 24 Hz the tests sample body proxies, thigh clearance, support margin, reach, tool floor clearance, endpoint distance and settling. They cannot guarantee continuous surface clearance, grip pressure or impact dynamics. Check the final deformed mesh and evaluate the rendered motion separately.

### Search event order, contacts and expression

Use operators.motion_search.search with the same first five arguments as compose. It returns a mapping of measured motion classes to solutions and a candidate log. The default bounded grammar permits overlapping or sequential loading, optional planting and recovery steps, and axial hand slides while keeping both hands closed. Provide expression=(4.5,2.7,0.03) to rank by desired tip speed (m/s), arrival time (s) and residual speed (m/s). The default samples timing, torso lead, brake and acceleration without an explicit style target. carry_path accepts grip_track with two signed axial offsets per timestamp (metres). For final selection in Blender use shortlist(log, load_take, lambda take: surface_check(core, targets, take)) in a disposable scene. This checks evaluated vertices at whole frames and falls back within each class. It does not check swept surfaces, friction or free hand catches.

### Timed goals and handover

Use operators.timed_goals.Goal(point, start, stop, value, kind, relative, tolerance, weight). Times are playback seconds. Targets may be constant or sampled per frame. Kinds are position, velocity (m/s), direction (unit-vector chord error), distance and clearance (minimum distance). Use relative for a second named point. Supply a frame-local forward model to solve_tracks. coupled adds multiple movable or fixed RigidTrack objects with XYZ plus rotation vectors and named local sockets. A timed equality with zero offset links two sockets. Use three non-collinear pairs to constrain rotation. These are soft constraints, so inspect explain after subsequent corrections. target_delta is measured minus requested, not a guaranteed repair. Frame numbers start at one.

For carry_path use goals on pelvis, chest, head, thigh/shin/foot/upper/fore/wrist suffixed .L or .R, tool, tip or butt. A handover uses windows=[(side, start, stop), ...] with left 0, right 1. Supply orbit with three bearings per knot (shaft, left hand, right hand) in radians relative to torso heading. wrap_tracks generates the bearings and grip_track from a tangent orbit and stationary transfer knots at pace 1. Keep one hand attached throughout. Use bake_task for independent hand closures. Hand contacts follow prescribed grip locations, including sliding. There is no free flight, frictional grasp or impact solve. Check deformed surfaces independently.

### Sparse two-hand choreography

Use operators.action_score.perform(core, targets, events, duration=..., length=..., mass=...) to return (take, timeline). Use compile_score to inspect or override the generated carry_path arguments. Via("behind","R") carries a tangent tool around the actor's right side to a two-hand catch. Via("front","L") returns on the opposite side. Strike((x,y,z), turn=145) supplies a terminal target in metres and signed torso excursion in degrees, with end=-1 by default. The actor initially faces -Y. Durations round to 24 fps. The timing model budgets for length, mass and angular travel. It is a heuristic. Inspect goal_report, speed at the requested frame and the baked mesh separately. These events support front/back passages with at least one hand on the shaft and an optional terminal strike. They do not infer arbitrary actions from text or model impact.

### Endpoint motion and verification

For a new two-hand sequence start with action_score.perform. Use the same body mix in Blender and the solver.

~~~python
from operators.action_score import Via, Strike, perform
take, timeline = perform(core, targets, [
    Via("behind","R"), Via("front","L"),
    Strike((.49,-1.23,1.04), turn=145, speed=6.)
], duration=6.25)
~~~

Speed in m/s requests tangential velocity at the strike and reserves angular travel for braking. Omit for legacy position control. Zero requests a stop. For general interactions use timed_goals.motion_event(point,time,position). Supply velocity for a pass-through, zero velocity relative to a moving anchor to match it, or incoming and outgoing for a change of direction. These are soft targets at the event and one frame before and after. They do not exchange momentum or attach objects.

Inspect goal_report for final vector errors, margin for support and residual for limb reach. close.L/R indicate grip intent. curl.L/R drive detached hand shape separately. Bake with mh_core.bake_task. In Blender motion_search.surface_check returns shaft-body and ball-body gaps or shaft-hand gap when no ball is present. Vertex samples do not certify continuous contact or prevent self-intersection.

## 两人灰模预演

- 入口 `ensemble_preview.clock(events, fps)` 复用 `action_score.allocate`，按事件顺序将各段时长分配为整帧。时间数组从零起，若 Blender 从第 1 帧起播，帧号需加一。两个角色共享同一事件时钟。
- `step_track` 输入足踝初始点和按时间排序的摆动区间，每段给出起止秒、落点和净抬高。双脚分别调用，沿第 1 轴堆叠得到 N×2×3 轨迹及 N×2 摆动权重。当前适用于地面步态。
- `balance` 的 N×5 输入为骨盆 XYZ 和胸相对骨盆的水平位移 XY，单位米。另传足踝、摆动权重、两髋相对骨盆偏置、两腿可达长度及腕相对胸的世界轴偏置。用九个质量点近似，滚动预测 14 帧，并限制骨盆高度。结果供肩、肘、髋、膝的 FK/IK 求解使用。未求解地面摩擦锥或逐肌发力。
- 两人相遇时用 `paired_motion.shared_anchor` 联合投影两侧末端目标。用接触窗口混合目标后再由 `rigify_targets.bake_targets` 烘焙。需单独检查可达误差和表面接触，骨骼中心有间距并不代表蒙皮没有穿插。
- `secondary_swing.follow` 只对没有接触约束的 FK 链使用，先按父骨局部坐标采样单位四元数，再按链节设置跟随延迟。旧镜头里的世界空间附件可先在校准姿态通过 `rebind_take.attach` 迁入骨骼空间。该操作会移除附件已有的动画和约束，使用独立工程执行。

## 更换已绑定体型与近景抓握

1. 保留原始绑定和表情笼，在副本中将 MH 骨架切到 REST，调用 `athlete_fit.build(rig, body, skin, layers)`。body 是含原始形态键和权重的载体，skin 是细分后的统一渲染表面。layers 传入需要跟随胸腰的衣片和饰品。函数同时写入基础形体、肌肉区域属性和细分后的几何起伏，每个副本只执行一次。服装尺寸变化后用 `bound_trim.necklace` 在更新后的表面重新定位贴身链条，再恢复姿态。用正侧面和同材质截面核对，不能从输入系数推算实际围度。
2. 先在动作时钟上执行 `spinal_arc.articulate(tracks, rest, curve, free=free)`。曲线各列依次为时间、伸展角、转向角、扩胸量和腹部收紧量，角度单位为度，两项强度范围均为 0 到 1。接触期 free 取 0，转身放手时可渐变至 1。返回的第二项是两腕可达误差。掌部姿态更新后再用 `hand_projection.flex_digits` 处理末节。把第一项的最后两列传给 Blender 侧的 `spinal_arc.attach`，按烘焙顺序写入胸腹形态键。`hand_relief.apply` 在载体上添加手背形态键和材质细节。
3. 在 FK 烘焙后调用 `pad_contact.project(scene, rig, hand, target, frames, influence, side="L", details=True)`。hand 传顶点顺序稳定的蒙皮，target 传已变形、法线向外的表面，场景单位为米。时间步长为一帧，进入与离开时权重平滑降到 0。保持拇指和其余四指的末节弯曲，求解腕部和近端两节。
   - 看 `measured_mm`，它是平滑、加权、写入骨骼后从同一批指腹顶点重测的最小有符号间距。1–4 对应食指到小指，正值表示间隙，负值表示压入。对照初始值 `baseline_mm` 和求解估计 `candidate_mm`。`missing` 中的手指缺少采样，需检查蒙皮。省略 `details` 时只返回各帧实测值。
   - 默认 `max_penetration_mm=0.1`。若穿透超限且比初始更深，先在该帧按原权重取消平滑重测，仍超限就撤回该帧的手部校正。`guarded` 记录触发保护的手指，`applied_influence` 为最终权重。设为 `None` 可仅复测。撤回可能恢复原有悬空或穿插，仍需查看前后帧和指间接触。
4. 换体型后重新计算每个活动帧的遮罩。需要瞬间冲满画面的背击时，在 `fight_exposure.finish` 的 drive 段打开 `brush` 和 `engulf`。保留一版无合成画面，分别检查接触、亮度峰值、轮廓恢复和音效落点。

### 给已烘焙的双人镜头接前奏

1. 先用 `gesture_window.fit_window` 在原时钟上联解局部姿势和摄影机。每个观测时刻提供至少四个同一画幅的 `[u, v, weight]` 点，左上角为原点。把眼睛、肘腕和掌根一起作为参照。输入如 `finger3.pip.L`、`finger3.dip.L`、`finger3.tip.L` 可联解对应手指的展开与三节弯曲。默认只调整有观测的食指至小指。左手持道具时传 `free_hands=("R",)` 保留左手手指的局部旋转，腕部仍可移动。镜头用 `ensemble_orbit.key_window` 写回。
   - `report[t]["residuals"]` 按点返回初始和写回骨骼重新投影后的误差，乘画面高度得到像素。默认 `max_regression=0.002` 限制每个观测点可新增的误差。`guarded` 列出触发回退的点。冲突时保留满足限制的整身和镜头修正，再单独求解手指。仍要检查最大剩余误差，尤其是互相矛盾的目标。这个限制仅对观测时刻生效。
   - 烘焙时保持相同的画幅、无偏移的透视相机、竖向传感器尺寸（默认 24 mm）和四元数旋转。`partner_capture.drive` 的时刻与 `ensemble_orbit.key_window` 首列一致。写入前由 `shot_clock.key_times` 检查重复时刻和过密键。密集观测可在较疏的关键帧之间读取。设置 `ANIMWEAVER_BLENDER` 后运行 `python -m pytest -q tests/test_gesture_window.py`，在新建骨架和运动镜头上对照 Blender 的指尖投影。
2. 对采用 `portrait_socket` 的双载体角色，在身体定型后调用 `cervical_fit.apply(scene)`。它从肩宽、锁骨与接缝求出颈部坐标，重贴衣领和挂饰，用左右骨段的相对运动驱动颈侧起伏。脸和下颌保持原绑定。顺序为贴合、`groom_balance.apply(scene, beats=...)`、平移动画、`groom_balance.lead(scene, tracks)`、`groom_balance.ground(scene)`。beats 以平移前的 Blender 帧为准。未绑定的纯角色工程只需前两步。发丝触地按水平支撑面计算。
3. 用 `combat_clock` 保留命中帧，`partner_motion.solve_pair` 得到两人轨迹。连续翻转可接 `floor_rotation.layer`。明确进入、承重、左右脚和对手标记。骨骼到位只能说明目标可达。接触间距须在穿鞋、穿衣且已摆姿势的网格上测量。
4. 在专用镜头副本中调用 `take_lead.prepend`。它平移活动动作的关键帧与时间标记，借用指定双人镜头的可见性和灯光，再以 `partner_capture.drive(..., replace=False)` 写入前段。适用普通关键帧动作，不处理 NLA、动力学缓存、按绝对帧数写的驱动表达式、序列编辑器或声音偏移。`take_lead.ringside` 使用竖向传感器和四元数相机，输出按画幅归一化的轨迹。用 `action_trail.trace` 在镜头切点以内绘制随动笔触。
5. 自由滑行时，沿进入方向调用 `strike_surface.probes` 采样工具和目标服装，逐帧保存两脚的间距与命中位置。以 Blender 帧号从 1 起连续编号，最前两帧须留空。用 `strike_surface.seat` 在离线端分配根位移和腿链修正。它保持足部朝向，保留未受力腿的自由度。落地定桩应使用原脚底锁定求解。若方向改变须分段。重新求值后再读回接触间距，将实测位置投到相机后绘制冲击，不能把方向间距当成最短三维距离或连续碰撞保证。
6. 前奏补渲可用 `lead_edit.boundary` 和 `lead_edit.assemble`。成片和补渲必须有相同画幅与帧率。后段从下一个独立关键帧开始，保留原有完整混音。拼接后逐帧解码核对，两段画面都一致才发布。用 `pose_compare.pair` 和 `verify` 独立核对源片时钟和慢放。
