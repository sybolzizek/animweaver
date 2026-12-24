"""Orthographic mask recovery, bounded panels and tensioned profiles."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import sys
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators import reference_volume as rv, reference_mesh as rm
from operators.reference_project import reconstruct
from operators.surface_edit.quality import inspect_surface


def main():
    y, x = np.mgrid[:81, :81]
    disk = (x - 40) ** 2 + (y - 40) ** 2 < 23**2
    cameras = [
        [[0, 100, 0, 40], [0, 0, -100, 40]],
        [[100, 0, 0, 40], [0, 0, -100, 40]],
        [[100, 0, 0, 40], [0, -100, 0, 40]],
    ]
    views = [rv.View(disk, m) for m in cameras]
    p, f = rv.hull(views, [-0.4] * 3, [0.4] * 3, resolution=37, rounding=0.014)
    n = rv.normals(p, f)
    assert np.all(np.abs(p).max(axis=0) < 0.245)
    assert np.isfinite(n).all()
    q, report = rv.guarded_detail(
        p, f, np.sin(220 * p[:, 2]) * 0.01, np.ones(len(p)), limit=0.006
    )
    assert inspect_surface(p, q, f, strict=False, min_normal_dot=0.45)["within_bounds"]
    assert report["max_offset"] < 0.00601
    patch = rm.project_patches(
        p, f, n, views[0].camera, [[25, 20], [55, 20], [55, 58], [25, 58]]
    )[0]
    points, faces, groups = rm.panel_shell(patch, n, thickness=0.003, gap=0.001)
    num = len(patch.points)
    np.testing.assert_allclose(
        np.linalg.norm(points[:num] - points[num:], axis=1), 0.003
    )
    assert set(groups) == {0, 1, 2} and faces.max() < len(points)
    field_a = p[:, 2] + 0.015
    field_b = -0.005 - p[:, 2]
    merged = rm.merge_panel_fields(p, f, [field_a, field_b])
    assert len(merged) == 1
    assert len(merged[0].faces) == len(f)
    profile = np.array([0.0, -0.02, -0.013, 0.014, -0.01, -0.022, 0.0])
    tension = rm.taut_depth(profile, clearance=0.001)
    assert np.all(tension >= profile + 0.001 - 1e-12)
    assert tension[1] > profile[1] + 0.005
    assert tension[0] == tension[-1] == 0.001
    with TemporaryDirectory() as directory:
        base = Path(directory)
        Image.fromarray(disk.astype("uint8") * 255).save(base / "mask.png")
        recipe = {
            "units": "metres",
            "bounds": [[-0.4] * 3, [0.4] * 3],
            "views": {
                str(i): {"mask": "mask.png", "camera": m} for i, m in enumerate(cameras)
            },
            "layers": {"body": {"views": ["0", "1", "2"], "resolution": 30}},
        }
        (base / "recipe.json").write_text(json.dumps(recipe), encoding="utf-8")
        report = reconstruct(base / "recipe.json", base / "result")
        with np.load(base / "result/asset.npz") as asset:
            assert report["body"]["vertices"] == len(asset["body_vertices"])
            assert len(asset["body_triangles"]) > 0
    print("PASS")


if __name__ == "__main__":
    main()
