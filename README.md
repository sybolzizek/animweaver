# AnimWeaver

AnimWeaver is an agent-facing kit for making high-quality motion with 3D assets across geometry detail levels. Low-poly, stylized, scanned, generated and detailed assets can use the same native scene and shot tools. Mesh detail is not an animation-quality criterion.

## Character studies

Each pair shows a Blender clay render on the left and the finished shot on the right. Select a preview to open the MP4 at 24 or 30 fps.

| [**Mo Yuan** · Donnie Yen portrait](showcase/mo-yuan.mp4) | [**Tifa Lockhart** · Facial expression](showcase/tifa.mp4) |
| --- | --- |
| [![Camera moving from the front of the face to a three-quarter view](showcase/mo-yuan.webp)](showcase/mo-yuan.mp4) | [![Tifa blinks and her smile settles into a focused look](showcase/tifa.webp)](showcase/tifa.mp4) |
| [**Johnny Silverhand** · DeepSeek Flash face reconstruction](showcase/johnny.mp4) | [**Leon S. Kennedy** · Leather and shearling](showcase/leon.mp4) |
| [![Johnny's eyes and aviators as he shields a flame](showcase/johnny.webp)](showcase/johnny.mp4) | [![Leon's jacket in motion followed by collar and sleeve details](showcase/leon.webp)](showcase/leon.mp4) |

[**Jamie** · Timing and impact](showcase/jamie.mp4)

[![Jamie sweeps low, closes the distance and starts his Critical Art](showcase/jamie.webp)](showcase/jamie.mp4)

[Shot notes, Blender workflow and credits](showcase/README.md)

## Current tools

The development focus is character/body coordination, timing, weight, contact, interaction, motion transfer and dependable playback/delivery. These are development goals, not a claim that arbitrary assets already animate well without suitable structure or authoring.

- Native Three.js assets, skeletons, clips, morphs, controllers and frame-exact shots.
- Explicit skeleton correspondence and reference-pose retargeting; native FK/CCD contact adjustment and deformed-surface attachments.
- External Blender evaluated armature capture, native cache baking and glTF motion delivery.
- Cameras, materials, lighting, render sessions and video delivery supporting those actions.
- Existing image/2.5D compositing remains available as a compatibility path.

Experimental portrait fitting, grooming and material operators ship as source. See [portrait workflow](operators/portrait_run/PIPELINE.md) for external Blender, Python, model and lab dependencies. These optional experiments require separate assets and are excluded from the standard motion workflow.

## Use

```sh
reference-materials setup --workspace /absolute/workspace --client codex
reference-materials paths
reference-materials asset /absolute/asset/model.glb --out /absolute/new/production
reference-materials preview /absolute/new/production/production.mjs
reference-materials render /absolute/new/production/production.mjs --out /absolute/new/render --video
```

The generated production is an editable starting point; action is authored in its source. Use original asset credits and licences. Browser rendering uses installed Three.js and Chromium; MP4 export requires FFmpeg. Blender is external.

Read [production hosting](PRODUCTION-GUIDE.md), [native APIs](KERNEL-GUIDE.md), [motion transfer](operators/RIG-RETARGET.md) and [Blender motion](operators/BLENDER-MOTION.md). Build with `npm run check`.
