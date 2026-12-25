# Blender motion integration

Use an external Blender CLI or configured Blender service. AnimWeaver does not add a DCC transport or a second simulation system.

`operators/blender_motion.py` composes native cache baking, evaluated mesh/TRS capture, native visual armature action baking and glTF export. Read [motion delivery](../operators/BLENDER-MOTION.md) for supported representations and boundaries.

Keep editable sources, rig controls, cache dependencies and asset credits with the production. For skeletal actions, prefer delivered native bone animation when the source supports it. Capture fixed-topology deformation only when required by the actual motion. Unsupported non-TRS deformation or topology changes need an explicit delivery decision.

Native Blender material graphs do not automatically match glTF/Three materials. Retain supported PBR data or bake the required contribution when delivering assets, and inspect target-renderer playback.

For head, face and hair work, see the [portrait pipeline](../operators/portrait_run/PIPELINE.md) and the [assembly guide](../operators/BLENDER-MOTION.md#use-existing-files). Supply the required models and external data separately.

## Retiming a shot

Use the [shot clock](../operators/shot_clock.py) once per continuous take. For example, 24 source poses from frame 254 through 277 can cover 83 display frames by evaluating the rig, lights and camera between keys. Run each pass in a fresh scene. Select the source camera before clearing any camera markers that would override the insert during rendering.

```python
import bpy
from operators.shot_clock import take_samples, set_source_time, sample_window
from operators.clay_review import square_camera

def render_take(scene, source, crop_camera, windows, output, *, final):
    times = take_samples(254, 277, 83, ease=(.06, .24))
    for i, t in enumerate(times):
        set_source_time(scene, t)
        bpy.context.view_layer.update()
        square_camera(scene, source, crop_camera, sample_window(windows, t),
                      film=(1440, 608), inherit_focus=final)
        bpy.context.view_layer.update()
        scene.render.filepath = str(output / f"{i:04}.png")
        bpy.ops.render.render(write_still=True)
```

Set square output dimensions first. Each crop track maps source frame numbers to `(center_x, center_y, side)` in pixels measured from the top left. The clock includes both endpoints. The two ease fractions specify how much of the display interval to spend accelerating and decelerating. Split the track even when the same camera jumps to a new position at the cut.

With `inherit_focus=True`, [square_camera](../operators/clay_review.py) crops the sensor while preserving focal length, aperture and focus. Use a separate camera for a sharp clay pass. For a held detail, [surface_insert](../operators/contact_view.py) takes a sequence of angles in degrees, locates the center ray on an evaluated mesh and returns the anchor and camera matrices. Check other objects for occlusion separately.

For bound cloth, pass the same times to [evaluate_folds](../operators/garment_grain.py) and give its sample dictionary to `pose_copy`. Render the copy at those exact source times. Subframe keys preserve distinct folds as the shot slows down. If two times are too close for Blender to distinguish, `pose_copy` raises a `ValueError` before creating the copy. Reduce the easing near that endpoint or move a shot with large frame numbers closer to frame zero.

Check source animation at a fractional time before committing a long render. Stepped animation and integer-only caches may require a denser bake. [Inspect the finished edit](PRODUCTION-GUIDE.md#reviewing-cuts-and-slow-motion) to catch accidental holds.
