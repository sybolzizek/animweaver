# Boundary

The development focus is high-quality motion for 3D assets across geometry detail levels. Assets are inputs. This goal does not imply automatic rigging or successful motion on every unsupported input.

AnimWeaver maintains explicit project/asset references, native-object identity, ordered controllers, frame-exact shots, motion transfer and contact helpers, and reproducible preview/export. It composes native Three.js objects and external Blender operations.

Three.js owns its scene, transforms, animation, skeletons, skinning, morphs, materials and rendering. Blender owns DCC state, constraints, simulation, baking and offline rendering. Existing assets can retain their native rigs, clips and editable source.

Experimental portrait fitting, grooming and material operators ship as source. See [portrait workflow](operators/portrait_run/PIPELINE.md) for external Blender, Python, model and lab dependencies. These optional experiments require separate assets and are excluded from the standard motion workflow.

Optional surface_edit operators support local deformation of existing triangle meshes in external Python. They do not infer anatomy.

Existing 2.5D/MCP compatibility remains. New development concentrates on action: coordination, weight, timing, support/contact, interaction, transfer and continuity. Agents choose the subject, style, action and production method; the kit imposes no shot template or required aesthetic workflow.

Quality is assessed in rendered motion. Successful imports, finite matrices, correct contacts or an exported video establish specific technical facts, not convincing performance. Low-poly geometry can move well; detailed geometry can move badly.
