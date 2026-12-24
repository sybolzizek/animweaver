from pathlib import Path
import tempfile, sys, numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.inverse_cut import (
    Pattern,
    develop,
    save_cut,
    load_cut,
    inspect_seams,
    strain_report,
    blend_transition,
)
from operators.sewn_motion import weld_cache, vertex_mass_from_gsm


def test_cut():
    y, x = np.indices((9, 6)) * 0.01
    a = np.stack([x, y, x * 0], -1)
    pat = Pattern()
    charts = {}
    for i in range(2):
        grid = a + [0.05 * i, 0, 0]
        ids = pat.panel(str(i), develop(grid), grid)
        charts[str(i)] = dict(mat=i, w=x * 0, uv=grid[..., :2])
    pat.sew(pat.parts["0"][0][:, -1], ids[:, 0])
    np.testing.assert_allclose(vertex_mass_from_gsm(pat, 500) * pat.count, 0.004, rtol=1e-5)
    dense = Pattern()
    yy, xx = np.indices((17, 21)) * 0.005
    grid = np.stack([xx, yy, 0 * xx], -1)
    dense.panel("sheet", grid[..., :2], grid)
    np.testing.assert_allclose(vertex_mass_from_gsm(dense, 500) * dense.count, 0.004, rtol=1e-5)
    with np.testing.assert_raises(ValueError):
        vertex_mass_from_gsm(pat, -1)
    frames = np.stack([pat.arrays()[1]] * 2)
    frames[1, ids[:, 0], 2] += 0.012
    diag = {}
    weld_cache(pat, frames, diagnostics=diag)
    np.testing.assert_allclose(diag["gap"][0], 0, atol=1e-7)
    np.testing.assert_allclose(diag["gap"][1], 0.012, atol=1e-7)
    np.testing.assert_allclose(diag["shift"][1].max(), 0.006, atol=1e-7)
    with tempfile.TemporaryDirectory() as folder:
        n = Path(folder) / "layout.npz"
        save_cut(n, pat, charts)
        p, w, uv, mat = load_cut(n)
        free, seams = inspect_seams(p)
        assert len(free) == 36 and len(seams) == 8 and len(mat) == 80
        assert uv.shape == (80, 4, 2) and len(w) == 108
        xyz = p.join(p.arrays()[1])[0]
        assert abs(strain_report(p, xyz * 1.05)["0"]["stretch95"] - 0.05) < 1e-5
    a[4, :, 2] = 0.02
    b = blend_transition(a, 2, 6, limit=0.004)
    assert np.allclose(a[4, :, 2] - b[4, :, 2], 0.004) and np.array_equal(b[:3], a[:3])
    pat.stitches.clear()
    pat.sew(pat.parts["0"][0][:, -1], ids[::-1, 0])
    with np.testing.assert_raises(ValueError):
        inspect_seams(pat)


if __name__ == "__main__":
    test_cut()
    print("inverse cut ok")
