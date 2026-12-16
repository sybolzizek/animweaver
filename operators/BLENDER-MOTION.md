# Native Blender simulation and motion delivery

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

## Native bake persistence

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

