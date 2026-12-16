# Blender motion integration

Use an external Blender CLI or configured Blender service. AnimWeaver does not add a DCC transport or a second simulation system.

`operators/blender_motion.py` composes native cache baking, evaluated mesh/TRS capture, native visual armature action baking and glTF export. Read [motion delivery](operators/BLENDER-MOTION.md) for supported representations and boundaries.

Keep editable sources, rig controls, cache dependencies and asset credits with the production. For skeletal actions, prefer delivered native bone animation when the source supports it. Capture fixed-topology deformation only when required by the actual motion. Unsupported non-TRS deformation or topology changes need an explicit delivery decision.

Native Blender material graphs do not automatically match glTF/Three materials. Retain supported PBR data or bake the required contribution when delivering assets, and inspect target-renderer playback.

Precision head, face, hair and asset-modeling adapters are no longer part of the maintained package. Existing models are inputs; Blender remains available for production-specific preparation.
