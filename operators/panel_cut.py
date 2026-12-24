"""Trim a skinned open garment in rest space before subdivision and thickness."""
def trim_panel(obj, axis=2, lower=None, upper=None):
    import bmesh
    if axis not in (0,1,2) or (lower is not None and upper is not None and lower >= upper):
        raise ValueError("Invalid clipping interval")
    bm=bmesh.new()
    try:
        bm.from_mesh(obj.data)
        normal=[float(i==axis) for i in range(3)]
        for limit,low in ((lower,True),(upper,False)):
            if limit is None: continue
            bmesh.ops.bisect_plane(bm, geom=list(bm.verts)+list(bm.edges)+list(bm.faces),
                plane_co=[v*limit for v in normal],plane_no=normal,dist=1e-6,
                clear_inner=low,clear_outer=not low)
        if not bm.faces: raise ValueError("Cut would remove entire panel")
        bm.normal_update()
        bm.to_mesh(obj.data)
        obj.data.update()
    finally:
        bm.free()
    return obj
