# Native skeleton correspondence and motion transfer

`rig-retarget.mjs` exports `createSkeletonBinding3D`. It captures caller-selected native rigs and reference poses, then samples Three.js's [SkeletonUtils.retarget](https://threejs.org/docs/pages/module-SkeletonUtils.html) into an ordinary `AnimationClip`. It is an optional production operator; Project3D and the core controller protocol are unchanged.

```js
import {Quaternion, Vector3} from 'three';
import {createSkeletonBinding3D} from 'animweaver/operators/rig-retarget.mjs';

// Put both native rigs in corresponding reference poses before capture.
const binding = createSkeletonBinding3D({
  source: {root: sourceGltf.scene, mesh: sourceSkinnedMesh},
  target: {root: targetGltf.scene, mesh: targetSkinnedMesh},
  bones: {
    pelvis: 'SourceHips',       // TARGET name: SOURCE name
    upper_arm_L: 'SourceArmL',
    forearm_L: 'SourceForearmL',
  },
  hip: 'pelvis',               // optional TARGET bone name
  basis: new Quaternion(),    // optional rotation of the source sampling frame
});

const clip = binding.retarget(sourceClip, {
  fps: 60,
  scale: .85,                 // scales hip displacement, never target bone lengths
  hip_influence: new Vector3(1, 1, 1),
  trim: [.2, 1.8],            // optional source seconds, inclusive final sample
  name: 'Reach-target',
});

// The returned clip can be played on the target SkinnedMesh by AnimationMixer,
// serialized with clip.toJSON(), or followed by existing native FK/IK controls.
console.log(binding.report);
binding.dispose();
```

Each supplied root must contain its mesh and all bones of the chosen skeleton. A character can have several meshes sharing that skeleton; select one representative mesh and keep the complete character root. Bone names must be unique and non-empty in each selected skeleton. `bones` may also be a Map of target names to source names. Multiple target bones may explicitly refer to the same source, for example a foot and a toe with no separate source toe channel. Unmapped target bones are listed in `report`; the output adds no tracks for them.

The current local pose at capture is the reference. Source/target anatomy is not inferred. Use native FK or a suitable external rigging tool to make these reference poses correspond. Copying rotation changes between an A-pose and a substantially different arm pose does not, by itself, make the intended anatomy match. The example's explicit directional alignment is one asset-specific way to prepare those poses. New reference poses or bone correspondences require a new binding.

The operator clones each complete native root and samples only those private copies. It captures per-bone world rotation offsets in the isolated sampling frame and configures Three's `localOffsets`. The private target skeleton restores the captured local pose during sampling, rather than recovering a potentially different pose from inverse-bind matrices. It orders that private sampling skeleton parent-first without changing the live skin indices. Input geometry, materials, textures, bone poses, clips and original bytes are left untouched. Disposal releases helper-owned skeletons, not shared asset resources. Baking is synchronous.

Ancestors outside the declared roots are placement, and are excluded from capture. Transforms inside those roots remain part of sampling. `basis` rotates the source sampling frame; the caller chooses up/forward correspondence. Native rotations are extracted using the upstream method, which discards matrix scale. Shear/reflection equivalence is not established by this operator; prepare suitable native transforms in the source asset when needed.

With a mapped `hip`, displacement is computed in the isolated sampling frame as `target_reference_hip + scale * hip_influence * (source_current_hip - source_reference_hip)`, then converted by the native retargeter to the target parent's frame. The target reference placement is retained. `hip_influence = (0,1,0)` keeps horizontal movement in place while retaining vertical motion. This is not automatic stride-length fitting or root trajectory planning. Without a hip, only quaternion tracks are written and target local bone positions remain authored.

Sampling starts at trim start or zero, uses steps of `1/fps`, includes the requested final endpoint and clamps the source action at its end. Returned track time starts at zero; clip duration is exactly the requested source interval. The result is independent of earlier bake requests. The operator transfers bone rotations and optional hip translation. Source bone scaling, independent joint translation, facial morph channels and scene-object animation are not copied as target channels; their evaluated influence on sampled bone transforms may still contribute. Keep or author those target channels separately.
