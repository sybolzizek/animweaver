"""Check every shot camera and the delivered set, without saving over the inputs."""

import json
import os
from pathlib import Path
import sys
import numpy as np
import bpy
from operators.set_projection import positions


def track(path):
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
    rows = {}
    for s in sorted(bpy.data.scenes, key=lambda s: s.name, reverse=True):
        bpy.context.window.scene = s
        for n in range(s.frame_start, s.frame_end + 1):
            s.frame_set(n)
            bpy.context.view_layer.update()
            cam = s.camera
            rows[(s.name, n)] = np.r_[
                np.array(cam.matrix_world).ravel(),
                cam.data.lens,
                cam.data.shift_x,
                cam.data.shift_y,
                cam.data.sensor_width,
                s.render.fps,
                s.render.fps_base,
            ]
    return rows


def capture(s):
    result = {}
    for o in s.objects:
        if o.name.partition(".")[0] in ("Arch stone", "Key") and not o.hide_render:
            result[o.name] = positions(o.data) @ np.array(o.matrix_world)[
                :3, :3
            ].T + np.array(o.matrix_world.translation)
    return result


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from masonry_inspection import check

    d = Path(os.environ["AW_MASONRY_FIXTURE"]).resolve()
    before = track(d.parent / "Chapter" / "Belfry.blend")
    bpy.ops.wm.open_mainfile(filepath=str(d / "RainGallery.blend"), load_ui=False)
    reference = capture(bpy.context.scene)
    after = track(d / "Delivery" / "Rain.blend")
    assert before.keys() == after.keys()
    delta = max(np.max(np.abs(before[k] - after[k])) for k in before)
    assert delta < 1.0e-5
    missing = [
        i.name
        for i in bpy.data.images
        if i.source == "FILE"
        and not i.packed_file
        and i.users > 0
        and not Path(bpy.path.abspath(i.filepath)).is_file()
    ]
    assert not missing, missing
    info = json.loads((d / "contacts.json").read_text())
    new = check(bpy.data.scenes["01  The gallery"], info.copy())
    assert new["measured_contacts"] == info["measured_contacts"]
    for s in bpy.data.scenes:
        assert (
            len(
                [
                    o
                    for o in s.objects
                    if o.name.startswith("Upper sky return") and not o.hide_render
                ]
            )
            == 3
        )
        current = capture(s)
        assert current.keys() == reference.keys()
        assert all(
            np.allclose(current[k], reference[k], rtol=0.0, atol=1.0e-6)
            for k in current
        )
    print(
        f"{len(before)} frames. Largest camera/timing delta {delta:.8g}. {len(reference)} arch meshes identical in both scenes. No missing file images."
    )


if __name__ == "__main__":
    main()
