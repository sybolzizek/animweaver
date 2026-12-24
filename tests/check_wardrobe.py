from pathlib import Path
import tempfile
import sys
import numpy as np
import bpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.wardrobe import (
    save_cut,
    load_cut,
    dress,
    obstacle,
    edit_cut,
    export_cut,
    finish,
)
from operators.tailoring import Pattern
from operators.native_drape import collision_set

bpy.ops.wm.read_factory_settings(use_empty=True)
s = bpy.context.scene
s.frame_end = 16
p = Pattern()
a, t = np.mgrid[0:1:7j, 0:1:9j]
uv = np.stack([a * 0.17, t * 0.28], -1)
q = np.stack([a * 0.17, t * 0.019, 1 - t * 0.28], -1)
ids = p.panel("First", uv, q)
r = p.panel("Second", uv, q + np.array([0.17, 0, 0]))
p.sew(ids[-1], r[0])
tr = np.repeat(np.eye(4)[None], 16, axis=0)
tr[:, 1, 3] = np.linspace(0, 0.09, 16)
with tempfile.TemporaryDirectory() as tmp:
    src = Path(tmp) / "input.npz"
    out = Path(tmp) / "edited.npz"
    save_cut(src, p, {"rail": np.r_[ids[:, 0], r[:, 0]]})
    ob = edit_cut(src, "Sample")
    ob.data.vertices[-1].co.z -= 0.002
    export_cut(ob, out)
    pp, ss = load_cut(out)
    np.testing.assert_allclose(pp.arrays()[1][-1, 2], 0.718, atol=1.0e-6)
    np.testing.assert_array_equal(pp.arrays()[3], p.arrays()[3])
    np.testing.assert_allclose(pp.arrays()[0], p.arrays()[0], atol=1.0e-6)
    ob.data.uv_layers["Pattern"].data[2].uv.x += 0.2
    with np.testing.assert_raises(ValueError):
        export_cut(ob, out)
    proxy = obstacle(
        "Plate",
        np.repeat(
            np.array([[[-1, -1, 0.6], [1, -1, 0.6], [1, 1, 0.6], [-1, 1, 0.6]]]),
            16,
            axis=0,
        ),
        [[0, 1, 2, 3]],
    )
    cg = collision_set([proxy], "Base")
    cache = dress(out, {"rail": tr}, 16, cg, self_gap=0)
    fixed = cache["fixed"]
    x = cache["xyz"]
    np.testing.assert_allclose(x[-1, fixed, 1] - x[0, fixed, 1], 0.09, atol=1e-5)
    clean, stats = finish(cache)
    np.testing.assert_array_equal(clean["xyz"][:, fixed], x[:, fixed])
    assert len(stats) == 15 and len(s.objects) == 2 and not bpy.data.armatures
    print("Independent wardrobe round trip and drape OK", len(fixed), x.shape)
