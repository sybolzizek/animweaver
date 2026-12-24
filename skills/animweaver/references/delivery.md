# Shots and delivery

Read the installed `docs/KERNEL-GUIDE.md` for native APIs and `docs/PRODUCTION-GUIDE.md` for the executable production entry and preview/export contract.

`animweaver init <model.glb|model.gltf> --out <new-directory>` preserves the source asset and creates editable production code. Use `--asset-root` for explicitly enclosed external resources and `--include` for credits or other dependencies. No modeling or automatic performance is implied by staging.

Canvas entries use `createCanvasSession` for absolute-time drawing, including mixed image and rendered layers. Native entries export `createProduction({canvas,width,height})` and return a render session. Author actions through native clips/controllers; use the project/shot layer where its ownership and timeline help. Cameras, lights, materials and passes support the action without imposing a house style.

For independent camera position, attention, FOV and roll, see the composable camera queries in `<root>/docs/KERNEL-GUIDE.md`. Weighted targets and explicit temporal taps may share scene-independent trajectory queries. They do not make current-frame native objects safe for future-pose queries. The production guide also documents explicit GLB reserialization/repair through `operators/asset-repack.mjs`; ordinary staging continues to preserve original bytes.

`animweaver preview <production.mjs>` provides local playback/seek. `animweaver render <production.mjs> --out <new-directory> --video` exports the requested frame range. Absolute-time sampling supports deterministic seeking; simulations and temporal passes need explicit caches/reset/preroll. Output correctness and natural action quality remain separate judgments.

Keep editable code, assets, source rigs and required cache files. Old bundled productions and the example/geometry CLI commands are retired; no example assets are assumed present in a fresh installation.

## Optional structured SVG source studies

An authored SVG may supply reusable shape definitions, placed instances, local
pivots and independent CSS/SMIL motion. Inspect those structures before splitting
paths or converting the artwork to an image. Nested static placement and animated
transforms can deliberately use different groups; flattening them changes the
coordinate system and may break the motion. Shared `<defs>`/`<use>` geometry can
support multiple instances while instance groups carry their own timing.

For editable browser studies, inline the inspected SVG so its DOM and animations
remain addressable. An image/texture of it does not provide editable subparts.
CSS animations can be paused and sampled through Web Animations `currentTime`;
wait for animation readiness and rendering before capture. Preserve upstream
timing, IDs, gradients and transform origins for a baseline. Test a local edit
against unrelated animations' computed transforms instead of assuming grouping
alone establishes independence. A successful transform check is not a guarantee
of bit-identical browser rasterization or physically correct articulation.

This is a source-authoring technique, not a new AnimWeaver SVG playback API or a
promise that SVG animations survive glTF/texture conversion. Keep third-party
examples and attribution outside the installed package. Do not attribute their
asset quality to the kit or claim model inference when replaying supplied files.

For production learning, separate asset quality from authored motion. Reusing
reference artwork and rebuilding its timing tests choreography, not the ability
to generate similarly detailed assets. Inspect which contour features carry
recognition, where secondary marks are concentrated, and which shapes remain
readable when foreshortened. More paths alone are not evidence of better art.
In layered wing motion, the hinge/veins/markings should move coherently; a slight
hindwing lag can preserve a layered read. Timing of contraction, extension and
body displacement is an authored relationship, not an automatic consequence of
independent tracks. Compare the same reference interval at playback speed.

`poseAt` defaults to smoothstep per segment. That gives zero velocity at each
key, which can be useful at a wing reversal but cause repeated braking on a
continuous body path. Choose segment easing deliberately or use the existing
continuous scalar/trajectory queries where appropriate. Do not blanket-smooth
every motion channel, and do not impose a fixed flap rate or timing template.

## Optional checks for externally authored parametric meshes

When a facial profile or other centerline controls transverse sections, isolate
local changes from the broad envelope. Inspect a neutral side-lit turn before
texturing. A highlight stripe extending from a small feature across unrelated
surfaces can expose a section-wide depth change. Compare neighboring surface
normals as well as silhouettes. For paired front/back grids, compare actual
boundary vertices in world space after all offsets, weld intended joins, and
inspect open edges before rigging. Matching row counts alone cannot establish
continuity. Preserve the same mesh and scale across diagnostic views.
