![AnimWeaver · 3D animation tools for coding agents](showcase/animweaver.svg)

[Quick start](#quick-start) &nbsp; / &nbsp; [Agent setup](#agent-setup) &nbsp; / &nbsp; [Documentation](#documentation) &nbsp; / &nbsp; [Clay renders](showcase/README.md) &nbsp; / &nbsp; [Credits](showcase/NOTES.md#credits)

AnimWeaver gives coding agents direct control of 3D characters, motion and cameras in Three.js and Blender. Shots are editable source files. You can retarget a performance, adjust contact, preview a cut and render it to MP4.

## Character studies

**Final renders** &nbsp; / &nbsp; [Clay renders](showcase/README.md) &nbsp; / &nbsp; [Shot notes](showcase/NOTES.md)

### Jamie · Critical Art

[![Jamie sweeps low, closes the distance, lands the finishing strike and recovers.](showcase/final/jamie.webp)](showcase/final/jamie.mp4)

[**Full final MP4**](showcase/final/jamie.mp4) &nbsp; · &nbsp; 15.80 s &nbsp; · &nbsp; 30 fps &nbsp; · &nbsp; Sound effects &nbsp; / &nbsp; [Clay MP4](showcase/clay/jamie.mp4)

### Portraits & costume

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

## Quick start

Use Node.js 22 or later. From the repository root, stage a GLB that you have permission to use. Choose a new directory for each output.

```sh
npm ci
npm run build
node ./reference-materials.mjs asset ./model.glb --out ./shot
node ./reference-materials.mjs preview ./shot/production.mjs
```

Open the local preview URL. Edit `shot/production.mjs` to change the camera, lights or action. Stop the preview with Ctrl+C. For video export, install FFmpeg on your PATH. Then run these commands.

```sh
npm run install-browser
node ./reference-materials.mjs render ./shot/production.mjs --out ./render --video
```

The render writes `render/film.mp4`. To use an existing Chromium installation, pass `--browser /path/to/chrome` to the render command and skip the browser install.

## Agent setup

```sh
node ./reference-materials.mjs setup --workspace /absolute/workspace --client codex
node ./reference-materials.mjs paths
```

See the [agent skill](skills/animweaver/SKILL.md) for tool discovery and the [asset template](templates/asset-production/README.md) for the files an agent edits.

## Documentation

| Task | Guide |
| --- | --- |
| Stage an asset, preview and export a shot | [Production commands](PRODUCTION-GUIDE.md#commands) |
| Animate cameras, lights, clips and morph targets | [Three.js shot code](KERNEL-GUIDE.md#shot-code) |
| Map skeletons and adjust contact | [Motion transfer](operators/RIG-RETARGET.md) |
| Capture evaluated armatures and bake motion | [Blender motion](operators/BLENDER-MOTION.md) |
| Fit a portrait from multiple views | [Portrait workflow · 中文](operators/portrait_run/PIPELINE.md) |
| Render a matching clay pass | [Blender review](showcase/NOTES.md#rendering-a-clay-pass) |

Blender and the portrait pipeline use separate dependencies. The software license and the [study credits](showcase/NOTES.md#credits) cover different material.
