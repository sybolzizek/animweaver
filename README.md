# AnimWeaver

AnimWeaver is an agent-facing kit for making high-quality motion with 3D assets across geometry detail levels. Low-poly, stylized, scanned, generated and detailed assets can use the same native scene and shot tools. Mesh detail is not an animation-quality criterion.

The development focus is character/body coordination, timing, weight, contact, interaction, motion transfer and dependable playback/delivery. These are development goals, not a claim that arbitrary assets already animate well without suitable structure or authoring.

## Current tools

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
