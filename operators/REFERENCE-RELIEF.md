# Registered relief and set extensions

Use this route for surfaces with one approximately rectified view and a measured
support. Take the dimensions, mounting plane and depth limit from the layout.
Keep the original actor, contact plane, animation and lens for the action test.
A separate level camera can match a composition reference.

## Build a surface

Run `aw.cmd evidence new-fields wall.png` in the project root with the depth
model configured. The source RGB must be registered to the output array.
Run the following in a script with `aw.cmd python`. Dimensions are metres.

```python
import cv2
import numpy as np
from operators.reference_relief import build

rgb = cv2.imread("wall.png")[:, :, ::-1]
with np.load("new-fields/view00.npz") as fields:
    report = build(rgb, fields, (2.9, 2.9), .165, "wall-panel",
                   pitch=.021, error=.0018, support="edges")
```

The solver removes camera tilt in inverse depth, uses the borders to estimate
remaining drift, integrates normal slopes with a depth prior and refines shared
triangle edges. Use `support="plane"` for paving with dark recessed joints.
Inspect `surface.npz` alongside `diff.png`, `rough.png` and `nor_gl.png`.
The depth span is a design input. Shadows can leak into the material estimates.
An unobserved back needs a real architectural support.

Load the result via `aw.cmd blender` using the same absolute asset directory.

```python
import bpy
from operators import relief_blender as rb

surface = rb.panel("wall-panel", back=True)
ob = rb.place(bpy.context.scene.collection, surface, (0, 0, 1.45),
              normal=(0, -1, 0), up=(0, 0, 1))
```

Local X is right, Y is up and Z is outward. The origin is the centre of the
mounting plane. Share the mesh between instances. Use `asset_look.seat` for
contact against an evaluated receiver.

## Joining an arcade to a wall

Place supports before distributing infill. A wall relief can repeat only as
a complete bay. A post needs a footing, a shaft and a bearing at the measured
spring line. Check where each arch actually lands from the inside and from
the return. A matching view through the shot lens can hide missing returns.

Use `operators.masonry_layout` in the source Python environment. Pass the
centreline runs of the surveyed sills as pairs of stations and give all
dimensions in the same units.

```python
from operators import masonry_layout as layout

openings = layout.spans(sill_runs, wall_station, seat=cap_width,
                        ring=arch_thickness, plinth=base_width,
                        repeat=panel_width, edge=bearing_margin)
for bay in openings:
    stations = bay.grid  # Includes both end stiles, inside the plinths.
    for foot, axis in zip(bay.seat_edges, (bay.start, bay.end)):
        assert layout.bearing_fraction(foot, (axis-cap_width/2, axis+cap_width/2)) > .999
    section = layout.reveal(bay, depth=wall_depth, lip=moulding_width)
    haunch = layout.spandrel(bay, crown_z-spring_z)
```

The terminal wall must meet a support. The solver rejects disconnected runs,
overlapping rings and unusable clear widths. When a single measured elevation
describes a repeating four-sided post, pass its point UVs, positive relief
depths, width and height to `layout.relief_post`. Save the returned arrays
with `numpy.savez_compressed`. The closed mesh has shared corners and loop UVs.
Its sides are symmetric reconstructions from one elevation. For uneven sides,
use independent observations. Geometry checks cover bearing contact only.

In Blender, `operators.masonry_blender.fit_return(scenes, roles, data, stone)`
fits this particular type of open gallery. Use metre units, Z up, the wall
facing −Y and the arcade facing −X. Supply the same stage objects shared by
all shots, with the wall behind the last spring and the front at ground level.
The adapter expects a relief with plain side margins, a single stone bench,
a drain with clamps, two hanging lamps and one ordered set of plant runners.
See `productions/Rain/Foundry/Vault/roles.py` for role selection and
`sections.py` for preparing the shaft. Only call it on an unmodified input
scene. Save the result under a new path. For other layouts use the independent
span, profile, wall course, deck trimming and mount ray functions.

If a static arch has a world-position texture and Blender box projection,
call `set_projection.register_box_axes(obj)` after placement to give texture
coordinates and projection normals the same frame. Use only on independent
rigid meshes without parents, animation or axis-dependent modifiers. The
operation keeps world vertices fixed. For a wider vertical gate, evaluate the
camera at that gate and call `set_projection.frame_elevation(scene)`. Pass
the resulting angle to `set_projection.sky_margin(instances, collection,
angle=angle)` when the top strip of the horizon contains only sky. This
mirrors the upper band and leaves the original skyline and its depth intact.
Check edge rays against the added panels before publishing.

Run `aw.cmd python -m unittest tests.test_masonry_layout` for the synthetic
fixtures. For the measured fixture set `AW_MASONRY_FIXTURE` to the Vault
directory and run `aw.cmd blender media-tools/reference-materials/tests/check_masonry_return.py`.
The check reads the original environment, inspects the actual spring cuts,
traces the rails to their sockets and checks the deck and film edges in memory.

## Fittings and cameras

* Use `reference_silhouette.pierced` on a dark connected lattice against a
  bright background. Supply a grayscale byte image and an exclusive pixel box.
  Store the returned loops with `np.savez_compressed(path, **loops)`. Build
  with `relief_blender.cutwork`. It welds the extruded mesh before bevelling
  and checks the evaluated bounds. Curve bevels on hairpin corners can create
  long spikes that look like rain streaks.
* For isolated RGB subjects use `axial` for a repeated strip around a measured
  profile, or `sheet` for UV-registered foliage. The latter accepts existing
  stem frames via `stamp_sheets`.
* Fit at least four well distributed anchors at different depths using
  `reference_relief.frame_vertical`. Inputs are world XYZ, image XY in pixels,
  (width, height), and an initial (x, y, z, heading, lens, shift). The camera
  stays level. Heading is radians from +X toward +Y. Apply the fit with
  `relief_blender.vertical_camera`. Use `mount_point` to intersect a normalized
  screen pin with an existing support. Check residuals individually before
  moving props. `reference_relief.meter` estimates exposure differences between
  corresponding masked sRGB regions.
* Use `horizon` for distant imagery only. Set travel to the maximum distance
  between the camera and the projection centre across all shots. The inverse
  depth limit reduces folds. Hidden background pixels remain unknown.
  `rain_surface.film` adds an animated Fresnel layer at the measured water
  line. `rainfall` uses metres per second, exposure duration in seconds and
  the shot frame rate. Both approximate visible effects.

For a two-scene render set `bpy.context.window.scene` to the intended scene
before calling `scene.frame_set(frame)`, update the view layer, and then render.
An inactive scene can evaluate its camera at the other shot's frame.
Check both a neutral oblique render and the actual animated camera.
Run `aw.cmd python -m unittest tests.test_reference_relief` and
`aw.cmd blender media-tools/reference-materials/tests/check_reference_relief.py`
for the numerical and evaluated geometry checks.
