"""Layer closed art paths with holes as editable Blender relief."""


def plate(name, paths, depth, width, material, edge=0.002):
    import bpy
    from math import pi

    if width <= 0 or edge < 0 or not paths or any(len(p) < 3 for p in paths):
        raise ValueError("Expected closed profiles and positive thickness")
    data = bpy.data.curves.new(name, "CURVE")
    data.dimensions = "2D"
    data.fill_mode = "BOTH"
    # Bevel extends beyond extrusion on both sides. Keep authored depth envelope.
    data.bevel_depth = min(edge, width * 0.45) if depth == 0 else edge
    data.extrude = width / 2 - data.bevel_depth if depth == 0 else width / 2
    data.bevel_resolution = 4
    for path in paths:
        line = data.splines.new("POLY")
        line.points.add(len(path) - 1)
        for p, (x, y) in zip(line.points, path):
            p.co = (x, y, 0, 1)
        line.use_cyclic_u = True
    ob = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(ob)
    ob.rotation_euler.x = pi / 2
    ob.location.y = depth
    data.materials.append(material)
    return ob
