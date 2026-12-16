"""Open packed busts in Blender and verify the delivered control mesh and bindings."""

import sys
from pathlib import Path
import json
import bpy as b
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from native_rig import check_rest


def check(path):
    cfg = json.loads((path / "input.json").read_text(encoding="utf8"))
    b.ops.wm.open_mainfile(
        filepath=str(path / "Portrait.blend"), load_ui=False, use_scripts=False
    )
    scene = b.context.scene
    z = np.load(Path(cfg["source"]) / "mesh.npz")
    v = z["vertices"]
    p = np.ascontiguousarray(v[:, [0, 2, 1]] * [0.01, -0.01, 0.01], dtype="f")
    head = scene.objects["Portrait"]
    check_rest(head, p)
    if cfg.get("precision"):
        from precision_look import verify_displacement

        verify_displacement(head)
    tri = np.empty((len(head.data.polygons), 3), "i")
    head.data.polygons.foreach_get("vertices", tri.ravel())
    np.testing.assert_array_equal(tri, z["faces"])
    for name in [
        "Portrait rig",
        "Cilia",
        "Waterline",
        "Cornea",
        "Cornea.001",
        "Mantle | bound collar",
        "Front",
        "Oblique",
        "Profile",
    ]:
        if name not in scene.objects:
            raise ValueError("Missing: " + name)
    files = [
        i for i in b.data.images if i.users and i.source == "FILE" and i.type == "IMAGE"
    ]
    if b.data.libraries or any(not i.packed_file for i in files):
        raise ValueError("Missing packed dependency")
    curves = [o for o in scene.objects if o.type == "CURVES"]
    if not curves or any(o.data.surface != head for o in curves):
        raise ValueError("Lost groom")
    print(
        path.name,
        "verified",
        len(v),
        "vertices",
        sum(len(o.data.curves) for o in curves),
        "strands",
        len(files),
        "packed images",
    )


for d in sys.argv[sys.argv.index("--") + 1 :]:
    check(Path(d))
