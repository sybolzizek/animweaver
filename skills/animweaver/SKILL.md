---
name: animweaver
description: Author, transfer and refine motion on native 3D assets with AnimWeaver, Three.js and external Blender, and produce editable shots and rendered delivery. Use for character actions, rigged animation, contact, interaction and motion playback across asset detail levels.
---

# AnimWeaver

The development focus is high-quality motion on 3D assets of any geometry detail. Asset detail, source and visual style do not dictate the action. Agents choose the subject, performance and workflow.

Run `reference-materials paths` to locate the active installation. Read only the relevant references:

- [Motion and interaction](references/motion.md): native clips, rig correspondence, FK/IK contact, morphs and Blender action capture.
- [Shots and delivery](references/delivery.md): native project/shot interfaces, preview, deterministic sampling and rendered output.

Use existing assets, native rigs and clips where appropriate. Missing articulation or correspondence needs an explicit production decision; polygon count does not supply it. Meshes without suitable skeletons can still use object hierarchies, morphs or source-specific deformation where the intended action supports them.

For convincing movement, consider the action's timing, weight, coordination and changing contacts. These are authoring dimensions, not a mandatory style, fixed sequence or required camera treatment. Playback reveals motion quality; importing successfully, rendering a frame or passing numeric checks alone does not establish it.

For experimental portrait fitting, grooming or materials, read operators/portrait_run/PIPELINE.md under the installed root. Source is bundled. Blender, models and the external lab modules are required separately.

Preserve editable production sources, source assets and credits. Keep authored motion separate from camera/appearance choices so each can be changed deliberately.
