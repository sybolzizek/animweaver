# Character studies · shot notes

[Clay vs. final](../README.md#character-studies)  /  [Clay renders](README.md)  /  [中文制作说明](PRODUCTION.zh-CN.md)

Each title opens a full-length comparison MP4 with clay on the left and the final render on the right. Both views retain their original resolution, frame timing and camera cuts. Open [the player](../index.html) from a local checkout, choose **Compare**, then **Wipe** to drag the boundary across the same frame. Both halves come from one decoded comparison frame. In **Wipe**, **Open MP4** opens the fixed 50% split. **Clay** and **Final** show the standalone renders.

| Shot | Frames | Time | What to watch |
| --- | ---: | ---: | --- |
| [Jamie](compare/jamie.mp4) | 474 at 30 fps | 15.80 s | The sweep, close-range hits, Critical Art and recovery follow the full edit. Check the planted foot before the turn and the hold on the last impact. |
| [Mo Yuan](compare/mo-yuan.mp4) | 156 at 24 fps | 6.50 s | The camera moves from one three-quarter view through the front to the opposite side. Follow the brow, nose and cheek of the Donnie Yen portrait. |
| [Tifa Lockhart](compare/tifa.mp4) | 150 at 24 fps | 6.25 s | The eyelids close, the mouth relaxes and the eyes refocus. A second angle follows the head through the dodge and turn. |
| [Johnny Silverhand](compare/johnny.mp4) | 156 at 24 fps | 6.50 s | Removing the tinted lenses reveals the reconstructed eyes. The final lighting picks out the rims, the lighter and the hand shielding the flame. |
| [Leon S. Kennedy](compare/leon.mp4) | 156 at 24 fps | 6.50 s | Two short camera arcs reveal the collar fibers, shoulder seam and folds inside the elbow. |

Jamie’s comparison is 2304 × 648. The four portrait comparisons are 1600 × 800. The silent WebP previews sample the comparisons at 10 fps for Jamie and 12 fps for the portraits. Use the MP4s to review timing.

The [homepage](../README.md#character-studies) uses a fixed 50% split. The left half of the clay render and the right half of the final render meet at the same pixel position in each frame. The [split films](wipe/) retain the original frame size, 1152 × 648 for Jamie and 800 × 800 for each portrait.

Jamie’s split, side-by-side and final MP4s share the same AAC effects mix made with two Sound stems. All clay passes and all versions of the four portraits are silent. The closing **剧终** lettering uses an alpha mask extracted from frame 1331 of the supplied recording. The gallery contains no gameplay track or game audio.

## Shot timing

The following display ranges are zero-based and inclusive. The [shot clock](../operators/shot_clock.py) evaluates the original Blender keys at fractional times within each cut. The clay and final cameras use the same framing. The final passes for Tifa and Johnny also inherit the source lens and focus.

| Study | Display frames | Source |
| --- | --- | --- |
| Tifa | 0–71, 72–149 | Reaction 1–8 and Clearance 99–129. The crop follows the measured eye track through the second shot. |
| Johnny | 0–34, 35–54, 55–72, 73–155 | Ember 166–177, 178–185, 186–192 and 254–277. The first three cuts share a camera object with distinct positions. |
| Leon | 0–29, 30–61, 62–108, 109–155 | The 30 existing entrance plates play once each. Draw 44–53 supplies the turn. Two 8° arcs around separate points on the jacket show the held pose at source frame 51. |

In Leon’s two detail shots, the camera holds a point on the jacket in the center of the frame. Watch the highlights move across the leather and the background shift relative to the sleeve.

## Regenerating the comparisons

Use a repository checkout with Node.js 22 or later, `ffprobe` and `ffmpeg` on the path. FFmpeg needs `drawtext`, `libx264` and `libwebp_anim`. The [comparison script](compare.mjs) looks for Consolas Bold, DejaVu Sans Mono Bold or Courier New Bold at standard locations. To choose another font, set `ANIMWEAVER_LABEL_FONT` to the path of a bold monospace font file.

Run this from the repository root.

```sh
node showcase/compare.mjs
node showcase/compare.mjs --wipe
```

The first command builds the side-by-side films in `showcase/compare/`. The second builds the split films and animated previews in `showcase/wipe/`. Run `npm run test:gallery -- --wipe-cover` with H.264-capable Chrome installed to refresh the homepage banner from frame 99 of both passes.

To build a subset in a separate directory with its own `clay/` and `final/` files, run `node showcase/compare.mjs --root path/to/review tifa johnny`. This writes only those studies under `path/to/review/compare/`.

For each matching pair in `showcase/clay/` and `showcase/final/`, the script checks the dimensions, duration, frame rate and every frame timestamp. It then writes the labeled MP4 and looping WebP to the selected folder, replacing previous comparisons. It copies any audio from the final pass and verifies the output video against the source timing. The two input files stay unchanged.

## Rendering a clay pass

Use the [clay review helper](../operators/clay_review.py) from a fresh Blender session. Open the original file again for the final pass. The helper changes materials, lights and visibility in memory. Saving that session would overwrite the production look.

- For a portrait, call `sculpt(objects, retain=("Eyes", "Corneal"))` with the material name prefixes you want to preserve. The eyes and fine hair help reveal the pose.
- For a close-up, call `isolation(scene, subjects, keep=("Corneal",))` once. It hides the set. The first call to `square_camera` positions three neutral lights that stay fixed in world space across the shot.
- For action, call `coat(scene, stage=stage_collection, powers=lamp_powers)` in a separate session. Supply a mapping from the names of the lights to keep to their power values. The set gets a darker material so you can see foot contact.

To render a square insert from a widescreen perspective camera, use a separate camera object and camera data. Evaluate the source at each frame before taking the crop. The window uses the center and side length in pixels, measured from the upper left of the original frame.

```python
import bpy
from operators.clay_review import square_camera

scene = bpy.context.scene
source = scene.camera
film = (scene.render.resolution_x, scene.render.resolution_y)
insert = bpy.data.objects.new("Insert", bpy.data.cameras.new("Insert lens"))
scene.collection.objects.link(insert)
scene.render.resolution_x = scene.render.resolution_y = 800
scene.frame_set(scene.frame_start)
square_camera(scene, source, insert, (film[0] / 2, film[1] / 2, film[1]), film=film)
bpy.ops.render.render()
```

This example assumes square pixels, a horizontal sensor fit and a single source camera. The [Blender check](../tests/check_clay_review.py) compares off-center projections against the original film and checks that linked meshes can receive independent materials.

## Leather close-ups

The [set-in sleeve fit](../operators/set_in_fit.py) uses the sewing form, shoulder and elbow joints, and four connected panel grids. It measures the torso separately from the arms and distinguishes the open jacket’s outer circumference from the length of the fabric. The front opening and the space below the armhole are separate measurements.

In the bent-arm shot, the fitted jacket measures 286 mm deep at chest height. The shoulder adjustment adds 10 mm on each side, bringing the distance between the two sleeve seams from 445.5 to 465.5 mm. The sleeve caps follow the shoulders while the chest, waist and cuffs retain their fit. The skeleton and animation stay the same.

Use `widen_shoulders` on the fitted displacement field before binding the jacket and its trim. Pass the total increase in metres as `extra_width`. Check clearance on the sewing form after adjusting the shoulders. The ten sampled poses in this shot were also checked for intersections between the outer shell and the knit layer.

Leon’s jacket uses [garment_grain](../operators/garment_grain.py). The leather shader samples dye and grain from the garment’s three-dimensional rest coordinates. It measures wear along the actual seam meshes. The collar and fasteners keep their own materials.

For the bent sleeve, `evaluate_folds` samples the posed mesh, relaxes overstretched edges and sharpens folds under compression. The paired-shell option requires matching outer and inner vertex order. Both layers receive the same offset and seam vertices stay pinned. `pose_copy` puts the sampled poses on a separate render mesh. The [Blender test](../tests/check_garment_grain.py) checks the grain coordinates, pose playback and shell spacing.

## Credits

These are unofficial studies of characters from *Phantom Blade Zero*, *Final Fantasy VII*, *Cyberpunk 2077*, *Resident Evil 4* and *Street Fighter 6*. The respective owners retain their rights to the characters and designs. The code license covers the software. The source recordings and character files are not distributed here.

The project credits **DeepSeek Flash** for driving Johnny's face reconstruction with AnimWeaver. The reference set used the Hot Toys VGM47 figure and views inferred with Gemini via WaveAPI. Details behind the glasses are estimates. The model credit applies to the face reconstruction only.

The portrait workflow uses [FLAME 2023 Open](https://flame.is.tue.mpg.de/) from the Max Planck Institute for Intelligent Systems, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The trimmed model retains the template, triangles and first 50 identity components, converts coordinates to millimeters with Z up and quantizes the components to 16 bits. T. Li, T. Bolkart, M. J. Black, H. Li and J. Romero, *Learning a model of facial shape and expression from 4D scans*, ACM Transactions on Graphics, 2017.

Body studies use MakeHuman Community's CC0 mesh, targets and rig. Johnny's right arm uses 15 muscle regions registered from [Z-Anatomy](https://github.com/Z-Anatomy/Models-of-human-anatomy). The original BodyParts3D model is by Kousaku OKUBO and team. Gauthier KERVYN contributed design, 3D and anatomy. Marcin ZIELINSKI and Z-Anatomy contributors developed the Blender add-on. Selected skeletal and muscle meshes were extracted, triangulated, registered, skinned and shaded, with additional corrections during contraction. The adapted anatomy and its study renders are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). This attribution excludes the pre-existing characters and settings.
