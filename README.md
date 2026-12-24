[![AnimWeaver — Agent-driven 3D animation. Play Jamie’s complete Critical Art.](showcase/final/cover.jpg)](showcase/final/jamie.mp4)

[**Watch the full sequence**](showcase/final/jamie.mp4) &nbsp; / &nbsp; [Clay pass](showcase/README.md) &nbsp; / &nbsp; [How it works](#how-it-works) &nbsp; / &nbsp; [Quick start](#quick-start) &nbsp; / &nbsp; [Agent setup](#agent-setup) &nbsp; / &nbsp; [中文](showcase/PRODUCTION.zh-CN.md)

**AnimWeaver lets coding agents produce high-quality 3D animation under human direction.** A director supplies references, calls the performance and reviews the renders. The agent builds or adapts the characters, fits clothing, choreographs the action, operates the camera and renders the shot. The production stays editable in code, Blender and Three.js.

Our launch film set a goal at 01:59. “Next, I want the plugin to help agents build detailed 3D models.” The five studies below show how far that work now reaches, from a change in gaze to two fighters moving through a complete sequence.

## Character studies

### Jamie · Critical Art

[![The low sweep, close-range combination, Critical Art and recovery.](showcase/final/jamie.webp)](showcase/final/jamie.mp4)

[**Full final MP4 with sound**](showcase/final/jamie.mp4) &nbsp; / &nbsp; [**Matched clay MP4**](showcase/clay/jamie.mp4) &nbsp; · &nbsp; 474 frames &nbsp; · &nbsp; 15.80 s &nbsp; · &nbsp; 30 fps

Watch the last turn in clay. Follow the planted foot, the opening of the chest and the fist arriving at the opponent’s back. Switch to the final render to see how the camera, hair, fabric and burst of light carry that same movement through the cut.

### Portraits & costume

[All clay passes](showcase/README.md) &nbsp; / &nbsp; [Shot notes and credits](showcase/NOTES.md) &nbsp; / &nbsp; [Local player source](index.html)

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="showcase/final/mo-yuan.mp4"><img src="showcase/final/mo-yuan.webp" width="100%" alt="Mo Yuan. The camera tracks the brow, cheek and jaw from both sides."></a><br>
      <strong>Mo Yuan</strong><br>
      Donnie Yen portrait<br>
      <sub>6.50 s &nbsp; · &nbsp; <a href="showcase/final/mo-yuan.mp4">Final MP4</a> &nbsp; / &nbsp; <a href="showcase/clay/mo-yuan.mp4">Clay MP4</a></sub>
    </td>
    <td width="50%" valign="top">
      <a href="showcase/final/tifa.mp4"><img src="showcase/final/tifa.webp" width="100%" alt="Tifa Lockhart. A blink and a change of focus lead into the dodge and turn."></a><br>
      <strong>Tifa Lockhart</strong><br>
      Facial expression<br>
      <sub>6.25 s &nbsp; · &nbsp; <a href="showcase/final/tifa.mp4">Final MP4</a> &nbsp; / &nbsp; <a href="showcase/clay/tifa.mp4">Clay MP4</a></sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="showcase/final/johnny.mp4"><img src="showcase/final/johnny.webp" width="100%" alt="Johnny Silverhand. Detail around the eyes as Johnny shields the lighter flame."></a><br>
      <strong>Johnny Silverhand</strong><br>
      Face reconstruction by DeepSeek Flash<br>
      <sub>6.50 s &nbsp; · &nbsp; <a href="showcase/final/johnny.mp4">Final MP4</a> &nbsp; / &nbsp; <a href="showcase/clay/johnny.mp4">Clay MP4</a></sub>
    </td>
    <td width="50%" valign="top">
      <a href="showcase/final/leon.mp4"><img src="showcase/final/leon.webp" width="100%" alt="Leon S. Kennedy. Shoulder movement, collar fibers, panel seams and cuff."></a><br>
      <strong>Leon S. Kennedy</strong><br>
      Leather &amp; shearling<br>
      <sub>6.50 s &nbsp; · &nbsp; <a href="showcase/final/leon.mp4">Final MP4</a> &nbsp; / &nbsp; <a href="showcase/clay/leon.mp4">Clay MP4</a></sub>
    </td>
  </tr>
</table>

Open `index.html` from a local checkout to play each study. Pause and switch between **Final** and **Clay** at the same frame. Use the arrow buttons to step through contact or expression changes. The repository includes the finished films and reusable tools. Individual character files and reference recordings stay with the productions.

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
- **Editors.** An editor’s MCP exposes operations to an agent. AnimWeaver adds production methods the agent can combine across shots. [Blender](BLENDER-INTEGRATION.md) handles native scene work, simulation and rendering. Three.js runs editable scenes in the browser. Studios using [Unreal Editor](https://dev.epicgames.com/documentation/unreal-engine/unreal-mcp-in-unreal-editor) can bring compatible exports into their own pipeline. AnimWeaver ships no Unreal plug-in.
- **Creative decisions.** The agent authors the shot in project code. A solution to a recurring problem, such as keeping a sleeve attached during a shoulder adjustment, belongs in the shared tools. The next character can use the same method with different proportions, clothing and choreography.

## Quick start

Use Node.js 22 or later. From a checkout, try a model you already have.

```sh
npm ci
npm run build
node reference-materials.mjs tools motion --brief
node reference-materials.mjs init ./model.glb --out ./shot
node reference-materials.mjs preview ./shot/production.mjs
```

Open the preview URL and edit `shot/production.mjs`. Press Ctrl+C to stop the server. With FFmpeg on your PATH, export the same entry to video.

```sh
npm run install-browser
node reference-materials.mjs render ./shot/production.mjs --out ./render --video
```

You can supply `--browser /path/to/chrome` instead of installing Chromium. Omit the model to create a blank canvas, or start with an SVG, PNG or layered scene JSON. For a global CLI, run `npm pack` and then `npm install -g <path-to-tgz>`. The package name is `reference-materials-mcp`. The commands `animweaver` and `reference-materials` use the same entry.

## Agent setup

MCP requires Python 3.11 or later. Use the [agent skill](skills/animweaver/SKILL.md) and select the client for your workspace.

```sh
node reference-materials.mjs setup --workspace /absolute/workspace --client codex
node reference-materials.mjs paths
node reference-materials.mjs doctor
```

The CLI and MCP share [13 tool areas](tools.json). Start with `animweaver tools groom --brief` or `animation_tools(area="groom", brief=True)` and check the returned root. Omit the brief option to see examples, guides and modules. Only entries in the `mcp` field are direct MCP calls.

<details>
<summary>Runtime paths, Blender and character assembly</summary>

Run `animweaver configure --python /path/to/python --blender /path/to/blender --lab /path/to/lab` for an existing installation. Optional `--moge` and `--parsing` select model files. Explicit options and `ANIMWEAVER_PYTHON`, `ANIMWEAVER_BLENDER`, `ANIMWEAVER_LAB`, `AW_MOGE` and `AW_PARSING` override saved settings in `~/.animweaver/runtime.json`.

Run `animweaver python build.py` or `animweaver blender build.py` to import Python operators. For an existing rig, use `animweaver inspect body.blend` and prepare bindings with `animweaver tools body`. Then run `animweaver assemble body.blend --parts bindings.json --out actor` to create editable Blender and Three.js sources plus a GLB. See the [assembly guide](operators/BLENDER-MOTION.md#use-existing-files).

Use `animweaver portrait views.png head --lab <directory>` for the [portrait pipeline](operators/portrait_run/PIPELINE.md). Supply the external lab, model files and required dependencies. MCP tools include `animation_runtime`, `inspect_animation_asset`, `build_portrait` and `assemble_character`.

</details>

## Documentation

| Area | Guides |
| --- | --- |
| Canvas and 2.5D | [Drawing and production](PRODUCTION-GUIDE.md) · [Layered animation](AGENT-GUIDE.md) |
| 3D scenes | [Asset template](templates/asset-production/README.md) · [Cameras, clips, lights and morphs](KERNEL-GUIDE.md#shot-code) |
| Characters | [Portraits](operators/portrait_run/PIPELINE.md) · [Body, hair and clothing](operators/SPACE.md) |
| Performance | [Retargeting](operators/RIG-RETARGET.md) · [Blender motion](operators/BLENDER-MOTION.md) |
| Review and delivery | [Matched clay render](showcase/NOTES.md#rendering-a-clay-pass) · [Export](PRODUCTION-GUIDE.md#commands) · [Scope](BOUNDARY.md) |

### Checks

Run `npm test` for the TypeScript build and Node tests. With Python dependencies, pytest and the external programs installed, `npm run test:release` also runs the Python suite and verifies a fresh installation of the packed CLI. Run `node tests/check-gallery.mjs` with H.264-capable Chrome to check paired playback. Test coverage and finished shots still need separate review.

The [software license](LICENSE) covers the code. See [study credits and asset licenses](showcase/NOTES.md#credits) for references, third-party contributions and character rights.
