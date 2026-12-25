[![AnimWeaver · Jamie’s Critical Art, with clay and final renders split across the same frame.](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/wipe/cover.jpg)](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/wipe/jamie.mp4)

[**Films**](#character-studies)　 /　 [Production tools](#how-it-works)　 /　 [Install](#quick-start)　 /　 [Agent setup](#agent-setup)　 /　 [npm](https://www.npmjs.com/package/animweaver)　 /　 [中文](showcase/PRODUCTION.zh-CN.md)

**AnimWeaver is an open-source 3D animation toolkit for coding agents.** A director supplies references and performance notes. The agent writes an editable shot, from fitting a face and cutting a jacket to timing a punch and rendering its impact in Blender. Three.js supports interactive previews and export.

## Character studies

**01　Jamie　 /　 Combat choreography**　 ·　 474 frames　 ·　 30 fps　 ·　 15.80 s

[![Jamie · synchronized clay and final renders](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/wipe/jamie.webp)](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/wipe/jamie.mp4)

[**Play split**](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/wipe/jamie.mp4) · [Side by side](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/compare/jamie.mp4) · [Clay](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/clay/jamie.mp4) · [Final](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/final/jamie.mp4)

The full film includes the sweep, close-range exchange, Critical Art and recovery with sound. Watch the supporting foot as Jamie turns, then follow the fist through contact. Both halves share a camera and clock.

| **02　Mo Yuan**　 ·　 Portrait | **03　Tifa Lockhart**　 ·　 Expression |
| :--- | :--- |
| [![Mo Yuan · synchronized clay and final renders](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/wipe/mo-yuan.webp)](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/wipe/mo-yuan.mp4) | [![Tifa Lockhart · synchronized clay and final renders](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/wipe/tifa.webp)](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/wipe/tifa.mp4) |
| 6.50 s · Follow the brow, cheek and jaw of the Donnie Yen portrait across three angles. | 6.25 s · Watch the eyelids close, lips relax and gaze settle through the dodge. |
| [**Play split**](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/wipe/mo-yuan.mp4) · [Side by side](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/compare/mo-yuan.mp4) · [Clay](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/clay/mo-yuan.mp4) · [Final](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/final/mo-yuan.mp4) | [**Play split**](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/wipe/tifa.mp4) · [Side by side](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/compare/tifa.mp4) · [Clay](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/clay/tifa.mp4) · [Final](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/final/tifa.mp4) |

| **04　Johnny Silverhand**　 ·　 Face reconstruction | **05　Leon S. Kennedy**　 ·　 Costume |
| :--- | :--- |
| [![Johnny Silverhand · synchronized clay and final renders](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/wipe/johnny.webp)](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/wipe/johnny.mp4) | [![Leon S. Kennedy · synchronized clay and final renders](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/wipe/leon.webp)](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/wipe/leon.mp4) |
| 6.50 s · DeepSeek Flash reconstructed the face. The clay pass reveals the eyes behind the tinted lenses. | 6.50 s · Track the shoulder seam, leather grain and shearling as the jacket turns. |
| [**Play split**](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/wipe/johnny.mp4) · [Side by side](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/compare/johnny.mp4) · [Clay](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/clay/johnny.mp4) · [Final](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/final/johnny.mp4) | [**Play split**](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/wipe/leon.mp4) · [Side by side](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/compare/leon.mp4) · [Clay](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/clay/leon.mp4) · [Final](https://raw.githubusercontent.com/sybolzizek/animweaver/main/showcase/final/leon.mp4) |

[Shot notes and credits](showcase/NOTES.md) · [Clay gallery](showcase/README.md) · [Chinese production notes](showcase/PRODUCTION.zh-CN.md)

**Frame viewer**　Open <code>index.html</code> in a local checkout. Select a film and choose **Play split** to drag the boundary or step one frame at a time. **Compare** shows both views in full. The [gallery](showcase/) contains the renders. Character files and reference recordings stay with the productions.

## How it works

When the director moves a fighter half a step back, the agent needs to change the footwork, reach and framing together. AnimWeaver gives the agent reusable calculations for those relationships. The project code holds the choices specific to this performance.

| Direction | What the agent can do with AnimWeaver |
| --- | --- |
| Keep the supporting foot down while the torso turns. | Calculate [foot support](operators/footwork.py), align [two performers](operators/partner_motion.py) and check [contact distances](src/three-shot-inspector.mts). |
| Let the hit register before the opponent falls back. | Anchor the [timing](operators/combat_clock.py), compress the [posed surface](operators/contact_corrective.py) and add [follow-through](operators/strike_response.py). |
| Keep both faces readable as the camera moves in. | Frame [moving landmarks](operators/impact_lens.py) and place the [impact effect](operators/impact_finish.py) at the projected contact. |
| Give the jacket more room at the shoulder. | Refit the [connected panels](operators/set_in_fit.py) on the posed character and keep the [grain and seams](operators/garment_grain.py) attached. [See Leon’s measurements.](showcase/NOTES.md#leather-close-ups) |
| Keep the costume clear of skin through a turn. | Sample [body and garment motion](operators/body_bind.py), measure [layer contact](operators/garment_motion.py) and check visible skin in [Cycles passes](operators/surface_edit/render_gate.py). |

### From an asset to an editable shot

- **Starting material**　Bring a rigged GLB from [Tripo](https://www.tripo3d.ai/) or an artist, or build from [portrait references](operators/portrait_run/PIPELINE.md) and [parametric patterns](operators/SPACE.md). Existing rigs and clips can supply the starting performance.
- **Direction**　The agent chooses the character, action and composition. AnimWeaver connects measurements, rig bindings, constraints and shot timing in code. A change to shoulder width can feed the sleeve fit and the next contact check.
- **Execution**　MCP gives the agent access to tools. [Blender](docs/BLENDER-INTEGRATION.md) handles native scenes, simulation and rendering. [Three.js](docs/KERNEL-GUIDE.md) runs browser scenes. Unreal projects can import compatible exports through their own pipeline.
- **Review on main**　The [render review tools](operators/SPACE.md) compare protected regions across cameras and can trace visible defects back to mesh surfaces. A director still judges the likeness, silhouette and performance. The gallery films predate this review pass.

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
