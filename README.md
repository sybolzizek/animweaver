[![AnimWeaver · Jamie’s Critical Art, with clay and final renders split across the same frame.](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/wipe/cover.jpg)](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/wipe/jamie.mp4)

<p align="center">
  <a href="https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/wipe/mo-yuan.mp4"><img src="https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/wipe/mo-yuan.webp" width="24%" alt="Mo Yuan · Clay on the left, final on the right"></a>&thinsp;<a href="https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/wipe/tifa.mp4"><img src="https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/wipe/tifa.webp" width="24%" alt="Tifa Lockhart · Clay on the left, final on the right"></a>&thinsp;<a href="https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/wipe/johnny.mp4"><img src="https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/wipe/johnny.webp" width="24%" alt="Johnny Silverhand · Clay on the left, final on the right"></a>&thinsp;<a href="https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/wipe/leon.mp4"><img src="https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/wipe/leon.webp" width="24%" alt="Leon S. Kennedy · Clay on the left, final on the right"></a>
</p>

[**Watch Jamie**](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/wipe/jamie.mp4) &nbsp; / &nbsp; [All five films](#character-studies) &nbsp; / &nbsp; [How it works](#how-it-works) &nbsp; / &nbsp; [Quick start](#quick-start) &nbsp; / &nbsp; [npm](https://www.npmjs.com/package/animweaver) &nbsp; / &nbsp; [Agent setup](#agent-setup) &nbsp; / &nbsp; [中文](showcase/PRODUCTION.zh-CN.md)

**AnimWeaver lets coding agents produce high-quality 3D animation under human direction.** A director supplies references, calls the performance and reviews the renders. The agent builds or adapts the characters, fits clothing, choreographs the action, operates the camera and renders the shot. The production stays editable in code, Blender and Three.js.

Our launch film set a goal at 01:59. “Next, I want the plugin to help agents build detailed 3D models.” The five studies below show how far that work now reaches, from a change in gaze to two fighters moving through a complete sequence.

## Character studies

**Clay on the left · Final on the right.** Both halves share the same camera and frame timing. Select any preview to open the full split-screen MP4.

[![Jamie · Sweep, close-range hits, Critical Art and recovery.](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/wipe/jamie.webp)](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/wipe/jamie.mp4)

| Film | Length | What to watch | MP4 |
| --- | ---: | --- | --- |
| **Jamie** | 15.80&nbsp;s | Watch the sweep, turn and final impact in the full Critical Art sequence with sound. | [Split](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/wipe/jamie.mp4) · [Side&nbsp;by&nbsp;side](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/compare/jamie.mp4) · [Clay](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/clay/jamie.mp4) · [Final](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/final/jamie.mp4) |
| **Mo Yuan** | 6.50&nbsp;s | Follow the brow, cheek and jaw of the Donnie Yen portrait as the camera moves. | [Split](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/wipe/mo-yuan.mp4) · [Side&nbsp;by&nbsp;side](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/compare/mo-yuan.mp4) · [Clay](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/clay/mo-yuan.mp4) · [Final](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/final/mo-yuan.mp4) |
| **Tifa Lockhart** | 6.25&nbsp;s | Watch the eyelids, gaze and lips change through the dodge. | [Split](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/wipe/tifa.mp4) · [Side&nbsp;by&nbsp;side](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/compare/tifa.mp4) · [Clay](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/clay/tifa.mp4) · [Final](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/final/tifa.mp4) |
| **Johnny Silverhand** | 6.50&nbsp;s | DeepSeek Flash reconstructed the face. The clay pass reveals the eyes behind the glasses. | [Split](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/wipe/johnny.mp4) · [Side&nbsp;by&nbsp;side](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/compare/johnny.mp4) · [Clay](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/clay/johnny.mp4) · [Final](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/final/johnny.mp4) |
| **Leon S. Kennedy** | 6.50&nbsp;s | Track the shoulder seam, leather grain and shearling as the jacket turns. | [Split](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/wipe/leon.mp4) · [Side&nbsp;by&nbsp;side](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/compare/leon.mp4) · [Clay](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/clay/leon.mp4) · [Final](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/final/leon.mp4) |

[Clay gallery](showcase/README.md) · [Shot notes and credits](showcase/NOTES.md)

Open [index.html](index.html) from a local checkout to step through the films. Choose **Compare** for both passes side by side or **Wipe** to drag the boundary across one frame. **Clay** and **Final** show each pass on its own. The films live in [showcase/](showcase/). Individual character files and reference recordings stay with the productions.

## How it works

A model, a rig and a list of editor commands still leave a director’s question open. **What has to happen on the frame the punch lands?**

The agent chooses the motion and camera for this particular performance. AnimWeaver supplies reusable operations for making those choices work together.

| Direction | What the agent can do with AnimWeaver |
| --- | --- |
| Keep the supporting foot down while the torso turns. | Calculate [foot support](operators/footwork.py), align [two performers](operators/partner_motion.py) and check [contact distances](src/three-shot-inspector.mts). |
| Let the hit register before the opponent falls back. | Anchor the [timing](operators/combat_clock.py), compress the [posed surface](operators/contact_corrective.py) and add [follow-through](operators/strike_response.py). |
| Keep both faces readable as the camera moves in. | Frame [moving landmarks](operators/impact_lens.py) and place the [impact effect](operators/impact_finish.py) at the projected contact. |
| Give the jacket more room at the shoulder. | Refit the [connected panels](operators/set_in_fit.py) on the posed character and keep the [grain and seams](operators/garment_grain.py) attached. [See Leon’s measurements.](showcase/NOTES.md#leather-close-ups) |

### Working with other tools

- **Assets.** Start with references, construct geometry in code or import a GLB from a tool such as [Tripo](https://www.tripo3d.ai/product-doc/studio/module-post-processing/rigging-animation). Use its existing rig and clips where suitable. The agent can adapt the performance to a particular partner, prop, costume and camera.
- **Editors.** An editor’s MCP exposes operations to an agent. AnimWeaver adds production methods the agent can combine across shots. [Blender](docs/BLENDER-INTEGRATION.md) handles native scene work, simulation and rendering. Three.js runs editable scenes in the browser. Studios using [Unreal Editor](https://dev.epicgames.com/documentation/unreal-engine/unreal-mcp-in-unreal-editor) can bring compatible exports into their own pipeline. AnimWeaver ships no Unreal plug-in.
- **Creative decisions.** The agent authors the shot in project code. A solution to a recurring problem, such as keeping a sleeve attached during a shoulder adjustment, belongs in the shared tools. The next character can use the same method with different proportions, clothing and choreography.

## Quick start

Use Node.js 22 or later. Install [AnimWeaver from npm](https://www.npmjs.com/package/animweaver) and start an editable shot.

```sh
npm install -g animweaver
animweaver tools motion --brief
animweaver init --out ./shot
animweaver preview ./shot/production.mjs
```

Open the preview URL and edit `shot/production.mjs`. Press Ctrl+C to stop the server. To start from your own model, use `animweaver init ./model.glb --out ./model-shot`. SVG, PNG and layered scene JSON also work.

With FFmpeg on your PATH and a Chromium browser available, export the shot to video.

```sh
animweaver render ./shot/production.mjs --out ./render --video
```

Pass `--browser /path/to/chrome` to select a browser for rendering. The npm package includes the tools and guides. The videos stay on GitHub. The commands `animweaver` and `reference-materials` use the same entry.

**From source** · Run `npm ci` and `npm run build` in a checkout. Use `node reference-materials.mjs` in place of `animweaver` in the examples. Run `npm run install-browser` if you need Chromium.

## Agent setup

MCP requires Python 3.11 or later. Use the [agent skill](skills/animweaver/SKILL.md) and select the client for your workspace.

```sh
animweaver setup --workspace /absolute/workspace --client codex
animweaver paths
animweaver doctor
```

The CLI and MCP share [13 tool areas](tools.json). Start with `animweaver tools groom --brief` or `animation_tools(area="groom", brief=True)` and check the returned root. Omit the brief option to see examples, guides and modules. Only entries in the `mcp` field are direct MCP calls.

<details>
<summary>Runtime paths, Blender and character assembly</summary>

Run `animweaver configure --python /path/to/python --blender /path/to/blender --lab /path/to/lab` for an existing installation. Optional `--moge` and `--parsing` select model files. Explicit options and `ANIMWEAVER_PYTHON`, `ANIMWEAVER_BLENDER`, `ANIMWEAVER_LAB`, `AW_MOGE` and `AW_PARSING` override saved settings in `~/.animweaver/runtime.json`.

Run `animweaver python build.py` or `animweaver blender build.py` to import Python operators. For an existing rig, use `animweaver inspect body.blend` and prepare bindings with `animweaver tools body`. Then run `animweaver assemble body.blend --parts bindings.json --out actor` to create editable Blender and Three.js sources plus a GLB. See the [assembly guide](operators/BLENDER-MOTION.md#use-existing-files).

Use `animweaver portrait views.png head --lab <directory>` for the [portrait pipeline](operators/portrait_run/PIPELINE.md). Supply the external lab, model files and required dependencies. MCP tools include `animation_runtime`, `inspect_animation_asset`, `build_portrait` and `assemble_character`.

</details>

## Documentation

[Source](src/) · [Runtime](runtime/) · [Operators](operators/) · [Guides](docs/) · [Project templates](templates/) · [Tests](tests/)

Use `animweaver/three-runtime.mjs` and the other `animweaver/` imports in production code. For direct file paths in older checkouts, internal JS and Python modules now live under `runtime/`. The CLI and MCP entry points remain `reference-materials.mjs` and `server.py`.

| Area | Guides |
| --- | --- |
| Canvas and 2.5D | [Drawing and production](docs/PRODUCTION-GUIDE.md) · [Layered animation](docs/AGENT-GUIDE.md) |
| 3D scenes | [Asset template](templates/asset-production/README.md) · [Cameras, clips, lights and morphs](docs/KERNEL-GUIDE.md#shot-code) |
| Characters | [Portraits](operators/portrait_run/PIPELINE.md) · [Body, hair and clothing](operators/SPACE.md) |
| Performance | [Retargeting](operators/RIG-RETARGET.md) · [Blender motion](operators/BLENDER-MOTION.md) |
| Review and delivery | [Matched clay render](showcase/NOTES.md#rendering-a-clay-pass) · [Export](docs/PRODUCTION-GUIDE.md#commands) · [Scope](docs/BOUNDARY.md) |

### Checks

Run `npm test` for the TypeScript build and Node tests. With Python dependencies, pytest and the external programs installed, `npm run test:release` also runs the Python suite and verifies a fresh installation of the packed CLI. Run `npm run test:gallery` with H.264-capable Chrome to check all four playback modes. Test coverage and finished shots still need separate review.

The [software license](LICENSE) covers the code. See [study credits and asset licenses](showcase/NOTES.md#credits) for references, third-party contributions and character rights.
