# External asset production

This folder preserves the input asset's original bytes and resource layout. `project3d.json` declares the native asset, instance and shot. `asset-info.json` lists dependency hashes and the source animation/material names. `production.mjs` is editable camera/light/scene code, not a mandatory look or sequence.

```sh
reference-materials preview ./production.mjs
reference-materials render ./production.mjs --out ./landscape --video --width 1920 --height 1080
reference-materials render ./production.mjs --out ./portrait --frames 90 --width 1080 --height 1920
```

The example retains asset coordinates and uses native bounding-box framing to fit the chosen aspect ratio. The slow camera move is authored here; change or replace it. To play a source animation, explicitly add a clip to the shot in `project3d.json`, using the names in `asset-info.json` and the Project3D clip contract in the installed `KERNEL-GUIDE.md`.

`openProductionProject3D` resolves URIs relative to the project and passes native Three objects to the existing runtime. With a supplied resource manifest, external buffers/textures are verified before parsing and loaded through Blob URLs containing those verified bytes. Changing an asset requires updating its hashes or staging a new project; there is no silent material repair, optimization or model generation.

Copy this entire folder, including `assets/`, when handing the production to another agent. Asset licenses and editable DCC sources can be retained with staging `--include`. The original asset's license applies to `assets/`; the host does not assign it a new license. `render` writes images/video to a separate directory and does not duplicate this source tree.
