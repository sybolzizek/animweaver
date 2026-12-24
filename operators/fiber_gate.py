"""Save measured camera-space curve guides, with occlusion surfaces. No rendering."""

import numpy as np


def record(scene, layers, surfaces, folder, *, step=6, size=(1440, 608), exposure=None):
    """Use an explicit output exposure for retimed or subframe animation."""
    import bpy
    from .groom_finish import read_uniform
    from .dressed_detail import array
    from .wardrobe_balance import transform

    dg = bpy.context.evaluated_depsgraph_get()
    cam = scene.camera.evaluated_get(dg)
    proj = cam.calc_matrix_camera(dg, x=size[0], y=size[1])
    frame = cam.matrix_world.inverted()
    number = scene.frame_current if exposure is None else exposure
    if int(number) != number or step <= 0 or not layers or not surfaces:
        raise ValueError("Expected complete fibre and occlusion data at an integral exposure")
    path = folder / ("%04d.npz" % number)
    data = {"projection": np.array(proj, dtype="f")}
    for i, x in enumerate(layers):
        ev = x.evaluated_get(dg)
        p, r = read_uniform(ev)
        selected = np.arange(0, len(p), step)
        a = p[selected]
        data["strand%d" % i] = (
            transform(frame @ ev.matrix_world, a.reshape(-1, 3))
            .astype("f")
            .reshape(a.shape)
        )
        data["radius%d" % i] = r[selected] * abs(
            ev.matrix_world.to_3x3().determinant()
        ) ** (1.0 / 3)
    vs = []
    faces = []
    num = 0
    for x in surfaces:
        item = x.evaluated_get(dg)
        pts = transform(
            frame @ item.matrix_world, array(item.data.vertices, "co")
        ).astype("f")
        vs.append(pts)
        if not (folder / "faces.npy").exists():
            tris = np.empty((len(item.data.loop_triangles), 3), "i")
            item.data.loop_triangles.foreach_get("vertices", tris.ravel())
            faces.append(tris + num)
        num += len(pts)
    if faces:
        np.save(folder / "faces.npy", np.vstack(faces))
    np.savez(path, **data, body=np.vstack(vs))
    return num
