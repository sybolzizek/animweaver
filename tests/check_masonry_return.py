"""Blender integration check using a linked-set fixture and the production role adapter."""

from pathlib import Path
import os
import sys
from tempfile import mkdtemp
import bpy as b


def main():
    root = Path(os.environ["AW_MASONRY_FIXTURE"]).resolve()
    sys.path[:0] = [str(root), str(root.parent)]
    b.ops.wm.open_mainfile(
        filepath=str(root.parent / "Chapter/Belfry_Set.blend"), load_ui=False
    )
    s = b.context.scene
    s.frame_set(72)
    from roles import assemble
    from studio import setup
    from operators.masonry_blender import extent

    report = assemble([s])

    assert min(report["bearing"]) > 0.999
    assert all(
        not o.hide_render for o in b.data.collections["Piers and bearings"].objects
    )
    stones = [
        o
        for o in s.objects
        if o.name.startswith(("Arch stone", "Key")) and not o.hide_render
    ]
    assert len(stones) > 0
    for o in s.objects:
        if o.hide_render:
            continue
        if o.name.startswith(("Standing water", "Paving")):
            assert extent(o)[1, 0] <= report["arcade_x"] + report["seat"] / 2 + 0.0001
        if o.name.startswith(("Pier core", "Wall pilaster core", "Piers", "Voussoir")):
            raise AssertionError(o.name)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from masonry_inspection import check, shots

    check(s, report)
    if os.getenv("AW_MASONRY_IMAGES"):
        setup(12)
        previews = mkdtemp(prefix="aw-masonry-")
        shots(s, previews, 960, 12)
        print("Inspection images", previews)


if __name__ == "__main__":
    main()
