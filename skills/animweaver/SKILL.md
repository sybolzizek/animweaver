---
name: animweaver
description: Make animation with code, from drawing, images, SVG, 2.5D cutouts and motion graphics to 3D scenes, procedural modeling, portrait fitting, hair, clothing, character motion, effects, cameras, compositing and video delivery. Use AnimWeaver, Three.js, Python and Blender together or independently.
---

# AnimWeaver

Start with one area. Run `animweaver tools groom --brief` or call `animation_tools(area="groom", brief=True)`. Check the returned root against the intended checkout. Use the same executable throughout. From source, replace `animweaver` with `node <root>/reference-materials.mjs`. MCP resolves asset paths in its workspace.

- List areas with `animweaver tools`. Omit `--brief` for code, bindings, modules and direct MCP names. Resolve guides under root. Read only the relevant guide. Diagnose dependencies with `animweaver doctor`.
- Inspect existing assets before binding. Preserve approved layers, credits and editable sources. Improve shared operators before another study. Keep shot-specific decisions in the production. Mark proxy geometry and inferred surfaces.
- For new 2D or Three.js work use `animweaver init [source] --out shot` and edit production.mjs. For calibrated reconstruction see operators/REFERENCE-ASSET.md. For native actors see operators/ASSEMBLY.md and operators/BLENDER-MOTION.md. Run operator scripts with `animweaver python` or `animweaver blender`.
- Check protected geometry with `animweaver compare-mesh baseline.blend candidate.blend Portrait`. Inspect unobstructed matched views and the moving shot. Mesh comparison cannot verify appearance or performance. Revert only a regressing layer.

[Motion](references/motion.md) · [Delivery](references/delivery.md)
