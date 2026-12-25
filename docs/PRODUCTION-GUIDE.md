# Native production modules

Canvas drawing and native Three.js productions share a frame clock, inspection, PNG capture, audio and video delivery. Keep the editable production source and assets together.

## Starting a shot

An editable cutout scene can supply a whole production or one moving layer. Use `animweaver init path/to/scene.json --out shot`, or pass the material ID from `prepare_cutout_scene` or `revise_cutout_scene` as `source` to MCP `init_animation`. This copies the referenced JSON and PNG files, including child scenes, into a new directory. Later edits to the material store do not update that snapshot. The starter uses the scene duration and 30 fps. To render at native size, set the output width and height to the scene dimensions.

For an existing production, put the snapshot under a subdirectory and open its scene once in `createProduction`.

```js
import {openSceneLayer} from 'animweaver/cutout-layer.mjs';

const layer = await openSceneLayer(new URL('./shot/scene.json', import.meta.url), {
  clock: {mode:'repeat', duration:2, scale:0.5},
});
// In the drawing callback, time is in seconds.
ctx.drawImage(layer.sample(time), 0, 0);
```

For a Three.js material, create a `THREE.CanvasTexture(layer.canvas)` once, then call `layer.sample(time)` and set `texture.needsUpdate = true` before drawing each frame. Dispose the texture and layer when the production closes. Omit the optional clock for unmodified source time. Children keep their local clocks. Audits, single exports and film shots accept the same backend choices. Auto selects Three for nested sources and Canvas2D for flat scenes. Set `backend` on a film shot to reproduce a particular render path.

Use `animweaver init --out shot` for a blank canvas or supply an image (PNG, JPEG, WebP, SVG) or a GLB/glTF before `--out`. Existing directories are protected. The initial canvas is blank or shows the supplied artwork. Author movement in `production.mjs`. The default canvas timeline is 180 frames at 30 fps.

`createCanvasSession({canvas, fps, frameCount, draw})` from `animweaver/three-render-session.mjs` calls `draw({frame, fps, time, delta_time})`. Frames start at zero and time is in seconds. Draw from absolute time for reliable seeking. The callback can return a Promise. Composite separate drawing surfaces or a rendered 3D canvas with drawImage before returning. For MP4 supply an opaque background. For transparent PNGs remove the background fill.

Run `animweaver tools` for the other production paths. The previous command name `reference-materials` remains an alias.

## Commands

```sh
animweaver paths
animweaver asset /path/to/model.gltf --asset-root /path/to/asset-folder --out ./asset-study --include CREDITS.md
animweaver preview ./production/production.mjs --width 1920 --height 1080
animweaver render ./production/production.mjs --out ./render --video --frames 30,150,200,270
animweaver skill --out /absolute/path/to/skills/animweaver
```

`paths` locates the active installation, motion operators and bundled skill. `preview` prints a loopback-only URL and stays running until interrupted. Its play/seek controls sample the same session used for export. `render` launches local Chrome/Chromium, writes explicit still frames and, with `--video`, streams consecutive RGBA frames directly to FFmpeg. It preserves the requested dimensions. H.264 uses `yuv420p`, CRF 17 and faststart by default; `--crf` changes the delivery quality. Native RGBA capture, PNG stills and source assets remain uncompressed by the video encoder.

Additional options: `--browser /path/to/chrome`, `--ffmpeg /path/to/ffmpeg`, `--audio /path/to/soundtrack.wav`, `--start FRAME`, `--end EXCLUSIVE_FRAME`, `--width`, `--height`, and preview `--port`. Defaults are 1920×1080 and the production's own fps/duration. Video subranges seek the soundtrack to the matching source time, pad short audio and end at the selected frame duration. The renderer refuses an existing output directory. A failed render may leave partial files; retry into a new output directory.

`preview` and `render` also accept `--root /path/to/project` for entries such as `project/src/production.mjs` that import shared code or assets elsewhere in the same project. The entry and served files must stay within that explicitly selected root. Without it, the entry's own directory remains the root.

The host requires installed `playwright-core`, a supported Chromium executable, and FFmpeg for MP4. Existing `REFERENCE_BROWSER_EXECUTABLE`, `REFERENCE_FFMPEG` and `REFERENCE_NODE` setup remains usable. A production does not need a second npm install: browser import maps resolve `three`, `three/addons/`, `three-mesh-bvh`, `meshoptimizer` and `animweaver/` from this installation.

## Entry contract

Export `async function createProduction({canvas, width, height})` from an `.mjs` file. Return:

```js
return {
  session, // createThreeRenderSession3D({shot, pipeline, renderer})
  artifacts: { 'asset.glb': bytes, 'project3d.json': JSON.stringify(project) }, // optional
  audio: pcmWavBytes, // optional, saved as sound.wav
  dispose() { /* dispose caller-owned resources */ }, // optional
};
```

The session exposes its native `shot.context.fps` and `frame_count`. Export uses `session.renderFrame(frame, {png:true})` and `session.renderSequence({start_frame,end_frame,on_frame})`. A different authoring system may supply a compatible shot sampler to `createThreeRenderSession3D`; use `openThreeShot3D` for Project3D/controller ownership. Read KERNEL-GUIDE.md for the native shot/session interfaces.

`artifacts` values are UTF-8 strings or Uint8Arrays. Names are single filenames. Artifacts are optional explicit outputs, not an automatic dependency-closure archive. Keep referenced textures, external assets and editable DCC sources with the production when copying it elsewhere. Run custom entry modules only from trusted source: these are executable JavaScript, not a sandboxed document format. The local HTTP host exposes files inside the selected entry directory and installed library directories, and rejects paths that resolve outside those roots.

Ordinary authored transforms are functions of absolute time so random seeks reproduce the pose. This does not establish arbitrary seek support for simulation caches or temporal postprocessing; those require their own reset/preroll semantics. Export always samples a contiguous range in order. Set an opaque scene background for H.264; PNG can retain alpha.

## Reviewing cuts and slow motion

An MP4 can report 24 fps while showing the same pose for three consecutive frames. To inspect a constant-rate edit with FFprobe and OpenCV, run the following from a checkout. Supply the zero-based first frame of each new shot after the first.

```sh
python -m operators.pose_compare showcase/final/johnny.mp4 --cuts 35 55 73
```

The [cadence report](../operators/pose_compare.py) excludes transitions at those cuts. It counts adjacent pairs whose mean absolute difference is below 0.5 gray levels on a reduced frame. Use `--threshold` to adjust this. For a long hold it also checks drift from the first frame in the run. Review the reported intervals against the edit. Noise can mask a repeated pose, a slow camera can trigger near matches, and deliberate hit stops should remain in place.

When a hold is unintentional, sample the source scene over the available frames of each continuous take. See [Blender integration](BLENDER-INTEGRATION.md#retiming-a-shot). Keep the source times, crop track and cut list identical for the clay and final passes.

## Optional native operators

`operators/asset-repack.mjs` is a Node-only, explicit GLB repair helper using
glTF-Transform's reader/writer. `repackGlbAsset3D(bytes, options?)` returns derived
`bytes` plus a report of input/output SHA-256 and Khronos validation. Write to a
new file and preserve the source. It does not run mesh optimizers, change vertex
positions, resize/re-encode textures or silently repair ordinary asset staging.
Unknown extensions and external resources are refused. Compressed inputs need
their native decoder support; no decoder/download is inferred here.

Default behavior only reserializes the data and requires a valid result. Explicit
options are `remove_unused_tangents:true` (only attributes without normal maps or
anisotropy), and `duplicate_times:'identical'|'last'` (default `'reject'`). Identical
mode only removes equal values at equal times. Last mode deliberately retains
the last source key at a duplicate time, including conflicts; that is an
authoring choice, not lossless preservation of every original key. Reports
record removed keys, conflicts and maximum component differences. Retained
sampler values are verified exactly after serialization. A valid result still
does not establish the intended motion or appearance.

`animweaver asset <model.glb|model.gltf> --out <new-directory>` creates an editable external-asset production. It copies original bytes without optimizing, rescaling or replacing materials. Local external buffers/images are included, with their original URI layout, and checked by the official Khronos validator using their actual bytes. `--asset-root` declares the enclosing source directory when a glTF uses `../textures/` or `../buffers/`; referenced files must stay within it. Use repeated `--include <relative-file>` options for credits, licenses or editable `.blend` sources. No model is downloaded or generated by this command. Inspect `asset-info.json` for dependency hashes, source clip/material names and unmodified validation warnings. Each timed clip gets its own shot in `project3d.json`. The first plays by default. See `operators/BLENDER-MOTION.md` to assemble a character, preserve Blender timing and change materials on one part in Three.js.

The generated project contains `assets/`, `project3d.json`, `asset-info.json`, and ordinary editable production code. Copy that whole directory for handoff. Manifest entries for explicit non-rendering `--include` sources have `runtime:false`: these files are preserved and fingerprinted for delivery, but the browser does not fetch or parse them. The starter camera uses existing native bounds framing for horizontal and vertical aspect ratios, and leaves the asset's coordinate system intact. Replace the camera/light code to direct a different shot. `render` does not copy this source tree into every output.

`operators/project-assets.mjs` exports `openProductionProject3D(projectUrl,{resources?,loader_factory?,fetch?})`. It returns the original persisted `project`, native `runtime`, and `dispose()`. Asset/base URIs are resolved in a temporary runtime declaration relative to the project URL. With an explicit resource manifest (the generated `asset-info.json`'s `files` array), bytes are SHA-256 verified and served to Three's native loader through Blob URLs. The loader consumes those exact bytes, including external buffers and textures; a missing or changed declared resource raises a concrete error. Without a manifest it uses normal native URL loading. Supply `loader_factory(manager)` to configure native Draco/KTX2/custom loader support. The default loader includes the installed Meshopt decoder. Native animation, PBR semantics, node identities and instance ownership remain with the existing Three runtime. Dispose the returned scope when finished to release its native runtime and Blob URLs.

`operators/assembly.mjs` exports `createExplodedAssembly3D([{object, offset:[x,y,z]}])`. It captures the current native local positions and applies `rest + offset * amount` on `sample(amount)`. It neither chooses easing nor changes rotation/scale. `reset()` restores rest positions. Offsets are in the captured parent's coordinates; reparenting invalidates that capture.

`operators/studio.mjs` exports `createSoftboxStudio3D(renderer,{cards,background,sigma})`. Each card declares position, target, width, height, intensity, color and optional reflection radiance. It creates native RectAreaLights plus matching emissive reflection cards in a separate PMREM scene. `apply(scene,{intensity})` attaches those lights and environment; `dispose()` releases the helper-owned resources. This is a configurable assembly operation, not a prescribed lighting look. RectAreaLight does not cast native shadows: configure a suitable native shadow light separately or use a DCC renderer when area-light shadow fidelity is required.

The production owns its geometry, rigs, shot timing and sound. See `BOUNDARY.md` for runtime responsibilities.


## Cel animation with two actors

For sheets with different stances, store a support point per cel and index the cel with a held integer key. Interpolate the actor root separately. During a planted interval use the planted sole as the support point and keep its world position fixed until the pivot changes. At impact, solve the attacking root from the other cel's contact landmark minus the attacker's local contact vector, before applying camera motion. Drive the hit pause, effects and sound from that frame. Review the frames immediately before and after contact without effects as well as the exported cut. Leave overscan for both the camera and distant plates at the tightest crop. In PowerShell quote comma-separated still indices, e.g. `--frames '20,21,22'`.

## Swapping a held prop for a different material

Retain the socket coordinate system and transfer the new mesh with its UVs before evaluating the finger pads. For a closed rigid shell use pad_clearance.seat_on_mesh with opposing bone groups. In a separate evaluated mesh check use polygon BVHs for quads, or triangulate explicitly. Report intersecting face pairs separately from the signed depth at vertices. Edge contacts can cross a face with every vertex outside.

Hand off the last sampled pose to the rigid body in world space. Correct the linear velocity by the angular velocity crossed with the change in center of mass. Recompute the first contact time from the new support surface. Use a single unbroken body for intact props. Map contact impulses to the shot clock once for both sound and secondary effects.

## Water reflection handoffs

To continue from a baked shot, freeze the last evaluated rigid transforms before clearing animation. Transform the settled camera across the water plane and size a reflection-only environment card in that virtual camera's frustum. Reserve overscan for displaced normals and check the entire camera sweep, including the reflection of any actor waiting outside the direct view. Keep the environment transition centered at the projected contact and key the depth of field to the virtual image distance. Use the same frame clock for heel and forefoot contacts, expanding rings, spray and sound. Preserve the source negatives before fades and record any final crop for the next camera.
