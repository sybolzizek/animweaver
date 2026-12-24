# Motion and interaction

Use native Three.js Object3D/Bone transforms, AnimationClip/AnimationMixer and morph targets. The installed `three-runtime.mjs`, `three-controller.mjs` and `three-shot.mjs` retain native objects and explicit controller order.

For time/weight editing and partial additive layers, read the absolute-time motion editing section in `<root>/docs/KERNEL-GUIDE.md`. `three-motion.mjs` accepts native clips directly; Project3D also serializes these edits. Segment time maps allow holds/reversals, weight curves allow transitions, and explicit track names keep unrelated joints out of an overlay. This does not infer action phases or solve contact.

For shared subject/camera/environment movement, read the queryable trajectories section in `<root>/docs/KERNEL-GUIDE.md`. `three-curves.mjs` supplies linear or shape-preserving scalar curves with derivatives. `three-trajectory.mjs` snapshots native Three curves and samples distance, position, signed speed, velocity and transported orientation at arbitrary times without modifying a scene object. Future queries are safe for these trajectories; sampling a native animation mixer into the current scene is not an isolated future-pose query. Rebuild a trajectory after changing its source path. These helpers do not choose choreography, camera framing, banking or environment effects.

For existing source motion on another rig, read `<root>/operators/RIG-RETARGET.md` and use `rig-retarget.mjs`. Correspondence and reference poses are explicit; root displacement and proportions need deliberate treatment. Retargeted clips may need authored contact and pose corrections. This is not automatic rigging or weight creation.

`three-rig-ops.mjs` provides native FK and Three CCDIKSolver adaptation. Declare valid chains on the same skeleton. Compose target movement before contact solving. `three-surface-anchor.mjs` follows actual deformed mesh triangles for props or contact targets. Numeric residuals expose misses; they do not certify weight, balance, timing or natural performance.

`operators/morph-controls.mjs` and `operators/assembly.mjs` can drive explicit morph weights and part offsets. Native transforms and production code remain available; no humanoid or rig template is imposed.

For Blender source rigs, constraints, drivers or simulation, read `<root>/operators/BLENDER-MOTION.md`. `blender_motion.py` runs in the external Blender process and captures native evaluated actions/caches for delivery. Keep original controls and sources. Stable-topology mesh caches, bone animation and simulations have different playback/reset requirements.

Inspect useful moments and actual playback for support changes, prop/hand contact, joint coordination, timing and continuity. Select what matters for the requested action; no fixed check list or cinematic style is required.
