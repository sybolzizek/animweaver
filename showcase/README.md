# Character studies

The left panel uses neutral materials on the animated 3D scene. The right panel uses the production materials, lighting and effects. Each pair shares a camera view and timeline. The loops on the [project page](../README.md#character-studies) sample the silent MP4s at a lower frame rate.

| Clip | Duration | What to look for |
| --- | ---: | --- |
| [Mo Yuan](mo-yuan.mp4) | 3.63 s | The camera moves around the portrait of Donnie Yen. Follow the brow ridge, nose and cheek as they change silhouette. |
| [Tifa Lockhart](tifa.mp4) | 3.00 s | The eyelids close, the mouth relaxes and the eyes refocus. The head and lashes follow the same performance in both panels. |
| [Johnny Silverhand](johnny.mp4) | 3.42 s | The clay pass removes the tinted lenses to reveal the reconstructed eyes. The final pass restores the reflections and lighter flame. |
| [Leon S. Kennedy](leon.mp4) | 4.21 s | The sleeve bends with the shoulder. Two close-ups of the same pose show the collar fibers, leather grain, stitching and cuff. |
| [Jamie](jamie.mp4) | 4.50 s | The sweep leads into the opening of the Critical Art. Watch the contact frames before the composited effects fill the frame. |

## Rendering the comparison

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

## Credits

These are unofficial studies of characters from *Phantom Blade Zero*, *Final Fantasy VII*, *Cyberpunk 2077*, *Resident Evil 4* and *Street Fighter 6*. The respective owners retain their rights to the characters and designs. The code license covers the software. The clips do not include the source recordings, character files or audio.

The project credits **DeepSeek Flash** for driving Johnny's face reconstruction with AnimWeaver. The reference set used the Hot Toys VGM47 figure and views inferred with Gemini via WaveAPI. Details behind the glasses are estimates. The model credit applies to the face reconstruction only.

The portrait workflow uses [FLAME 2023 Open](https://flame.is.tue.mpg.de/) from the Max Planck Institute for Intelligent Systems, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The trimmed model retains the template, triangles and first 50 identity components, converts coordinates to millimeters with Z up and quantizes the components to 16 bits. T. Li, T. Bolkart, M. J. Black, H. Li and J. Romero, *Learning a model of facial shape and expression from 4D scans*, ACM Transactions on Graphics, 2017.

Body studies use MakeHuman Community's CC0 mesh, targets and rig. Johnny's right arm uses 15 muscle regions registered from [Z-Anatomy](https://github.com/Z-Anatomy/Models-of-human-anatomy). The original BodyParts3D model is by Kousaku OKUBO and team. Gauthier KERVYN contributed design, 3D and anatomy. Marcin ZIELINSKI and Z-Anatomy contributors developed the Blender add-on. Selected skeletal and muscle meshes were extracted, triangulated, registered, skinned and shaded, with additional corrections during contraction. The adapted anatomy and its study renders are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). This attribution excludes the pre-existing characters and settings.
