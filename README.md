# AnimWeaver

AnimWeaver helps people create animation with a coding agent. Draw from scratch, animate illustrations, build and dress characters, stage a 3D scene, or combine those methods in a single production. The agent authors the performance, framing and style in editable source.

## Start

For one workflow use `animweaver tools groom --brief` or `animation_tools(area="groom", brief=True)`. Verify the returned root before loading source. The brief describes the starting command. The full catalog's input and output describe its code example, which can target a lower-level API.

From this checkout, run `npm ci` then `npm run build` with Node 22 or later. Use `node reference-materials.mjs` in place of `animweaver` when working directly from source. To install the built package, run `npm pack` and `npm install -g <path-to-tgz>`. The npm package name remains `reference-materials-mcp`. Both command names run the same entry.

```sh
animweaver tools
animweaver tools motion
animweaver init --out shot
animweaver preview shot/production.mjs
animweaver render shot/production.mjs --out delivery --video
```

Edit `shot/production.mjs` to create the animation before rendering. Start with `animweaver init artwork.svg --out layers` to preserve an illustration or `animweaver init actor.glb --out scene` for a native 3D project. The blank and image starters have an editable canvas timeline. A model project retains the original assets, rigs and clips. Preview and export accept the same entry.

## Find and combine tools

Use `animweaver doctor` to see the active Python, imports, portrait lab, local model files, Blender, Chromium and FFmpeg. Run `animweaver configure --python /path/to/python --blender /path/to/blender --lab /path/to/lab` once for an existing installation. Optional `--moge` and `--parsing` select model files. Settings persist in `~/.animweaver/runtime.json`. Command options and explicit `ANIMWEAVER_PYTHON`, `ANIMWEAVER_BLENDER`, `ANIMWEAVER_LAB`, `AW_MOGE` and `AW_PARSING` override saved selections. External dependencies and licensed assets are supplied separately.

For a rigged character, use `animweaver inspect body.blend` and adapt the bindings from `animweaver tools body`. Run `animweaver assemble body.blend --parts bindings.json --out actor` to create editable Blender and Three.js sources plus a GLB. MCP exposes `animation_runtime`, `inspect_animation_asset`, `build_portrait` and `assemble_character` through the same local commands. See [the assembly guide](operators/BLENDER-MOTION.md#use-existing-files).

Use `animweaver init path/to/scene.json --out shot` or pass a scene ID to MCP `init_animation` to move a layered shot into an editable production. The [production guide](PRODUCTION-GUIDE.md) shows how to use the live layers in Canvas and Three.js. For character work, the [body and clothing guide](operators/SPACE.md) connects a solved pose sequence to Blender, skin deformation and garment attachments.

Use `animweaver tools <area>` for commands, guides, module paths and MCP tool names. Use `animation_tools()` or `animation_tools(area="cloth")` from MCP. Both read [the same catalog](tools.json). Choose any combination.

| Area | Authoring options |
| --- | --- |
| canvas, layers | Drawing, SVG, images, cutout animation, 2.5D rigging and compositing |
| scene, geometry | Three.js scenes, assets, assemblies, procedural forms, surface editing |
| portrait, groom, body, cloth | Multi-view heads, hair and fibers, skeletons, muscles, pattern cutting and garments |
| motion, camera, look | Clips, retargeting, IK, support, trajectories, cameras, materials, lighting and effects |
| blender, delivery | Simulation, baking, audio, shot assembly, preview and export |

Run `animweaver python build.py` for Python operators or `animweaver blender build.py` for background Blender scripts. Both expose the package root for `from operators import ...`. Use `animweaver portrait views.png head --lab <directory>` for the [multi-view pipeline](operators/portrait_run/PIPELINE.md). Supply the external lab, model files and required Python dependencies. [Blender](operators/BLENDER-MOTION.md) is installed separately. Select executables with `ANIMWEAVER_PYTHON` and `ANIMWEAVER_BLENDER`.

Use `animweaver setup --workspace <directory> --client codex` to configure MCP, or `animweaver skill --out <new-directory>` to copy the [skill](skills/animweaver/SKILL.md). Python 3.11+ is required for MCP. Browser exports use Chromium and MP4 uses FFmpeg. See [production hosting](PRODUCTION-GUIDE.md), [2.5D compositing](AGENT-GUIDE.md), [3D interfaces](KERNEL-GUIDE.md) and [operator guidance](operators/SPACE.md).

## Checks

Run `npm run test:entry` and `npm run test:motion`. The browser tests use Chrome or Chromium. Rendered motion still needs visual review in the intended shot.
