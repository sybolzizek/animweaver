"""Make a CPU-readable, calibrated record of selected mesh surfaces.
Coordinates stay local to the object so a procedural finish can follow full poses
including materials with absent or discontinuous UVs. No render engine is used.
"""

from pathlib import Path
import numpy as np
from .dressed_detail import array


def record(scene, times, selector, target, *, full_topology=False):
    """selector(obj) -> role string or None. Include foreground occluders."""
    import bpy
    from json import dumps

    dest = Path(target)
    dest.mkdir(exist_ok=False, parents=True)
    registered = {}
    objects = [(o, selector(o)) for o in scene.objects if o.type == "MESH"]
    w, h = scene.render.resolution_x, scene.render.resolution_y
    scale = scene.render.resolution_percentage * 0.01
    shape = [int(h * scale), int(w * scale)]
    frames = {}
    for frame in times:
        scene.frame_set(int(frame), subframe=float(frame - int(frame)))
        dg = bpy.context.evaluated_depsgraph_get()
        camera = scene.camera.evaluated_get(dg)
        settings = scene.render
        view = camera.matrix_world.normalized().inverted()
        lens = camera.calc_matrix_camera(
            dg,
            x=w,
            y=h,
            scale_x=settings.pixel_aspect_x,
            scale_y=settings.pixel_aspect_y,
        )
        pv = lens @ view
        row = {}
        for ob, role in objects:
            if role is None or ob.hide_render:
                continue
            o = ob.evaluated_get(dg)
            model = np.asarray(o.matrix_world)
            matrix = np.asarray(pv @ o.matrix_world)
            pts = np.asarray(o.bound_box) @ matrix[:, :3].T + matrix[:, 3]
            d = pts[:, 3:4]
            if (
                np.max(d) <= 0
                or np.any(np.max(d - pts[:, :2], 0) < 0)
                or np.any(np.max(d + pts[:, :2], 0) < 0)
            ):
                continue
            mesh = o.data
            if not len(mesh.polygons):
                continue
            coords = array(mesh.vertices, "co")
            if ob.name not in registered:
                idx = str(len(registered))
                mesh.calc_loop_triangles()
                tri = array(mesh.loop_triangles, "vertices", 3, "i")
                normal = array(mesh.vertices, "normal")
                np.savez(
                    dest / (idx + ".npz"), rest=coords, triangles=tri, normal=normal
                )
                registered[ob.name] = idx, coords, tri
            idx, rest, triangles = registered[ob.name]
            if rest.shape != coords.shape:
                raise ValueError(("Changing topology", ob.name, frame))
            if full_topology:
                mesh.calc_loop_triangles()
                if not np.array_equal(
                    triangles, array(mesh.loop_triangles, "vertices", 3, "i")
                ):
                    raise ValueError(("Changing triangulation", ob.name, frame))
            motion = None
            if not np.array_equal(coords, rest):
                motion = f"{idx}_{frame}.npy"
                np.save(dest / motion, coords)
            row[idx] = dict(
                name=ob.name,
                role=role,
                clip=matrix.tolist(),
                world=model.tolist(),
                motion=motion,
            )
        frames[frame] = dict(items=row, view=np.asarray(view).tolist(), shape=shape)
    (dest / "camera.json").write_text(dumps(frames), encoding="utf8")
    print(dest, len(frames), len(registered), flush=True)
