"""One Blender lattice shared by dressed meshes and contact proxies."""
import numpy as np


def shared_lattice(objects, bounds, modes, *, resolution=(7, 7, 21), name="Shared fit"):
    """Modes map key names to vectorized world-space displacement fields."""
    import bpy
    low, high = np.asarray(bounds, float)
    if not np.all(high > low) or min(resolution) < 2:
        raise ValueError("Invalid lattice bounds or resolution")
    lat = bpy.data.lattices.new(name)
    lat.points_u, lat.points_v, lat.points_w = resolution
    cage = bpy.data.objects.new(name, lat)
    bpy.context.scene.collection.objects.link(cage)
    local = np.array([v.co[:] for v in lat.points])
    center = (low + high) / 2
    scale = (high - low) / np.ptp(local, axis=0)
    cage.location, cage.scale = center, scale
    cage.display_type = "WIRE"
    cage.hide_render = True
    cage.shape_key_add(name="Basis")
    keys = {}
    for label, field in modes.items():
        delta = np.asarray(field(local * scale + center), float)
        if delta.shape != local.shape or not np.isfinite(delta).all():
            raise ValueError("Invalid field " + label)
        key = cage.shape_key_add(name=label, from_mix=False)
        key.data.foreach_set("co", np.ascontiguousarray(local + delta / scale, "f").ravel())
        key.slider_min = -1
        keys[label] = key
    for obj in objects:
        obj.modifiers.new(name, "LATTICE").object = cage
    return cage, keys
