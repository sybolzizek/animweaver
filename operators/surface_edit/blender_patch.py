"""Localized refinement on a baked mesh, retaining boundary and UV connectivity."""
import bmesh
import numpy as np


def refine_patch(mesh, selected, cuts=1):
    if mesh.shape_keys or len(selected)!=len(mesh.vertices) or cuts<1:
        raise ValueError('need a baked mesh, vertex mask and positive cut count')
    bm=bmesh.new()
    try:
        bm.from_mesh(mesh)
        edges=[e for e in bm.edges if all(selected[v.index] for v in e.verts)]
        if not edges:
            raise ValueError('empty patch')
        before=sum(not e.is_manifold for e in bm.edges)
        # A lone split edge otherwise leaves a polygon with collinear vertices.
        # Its implicit render tessellation can produce zero-area triangles.
        adjacent={face for edge in edges for face in edge.link_faces}
        split=set(edges)
        transition=[face for face in adjacent if len(face.verts)>3
                    and any(e not in split for e in face.edges)]
        if transition:
            bmesh.ops.triangulate(bm,faces=transition,quad_method='BEAUTY',ngon_method='BEAUTY')
        bmesh.ops.subdivide_edges(bm,edges=edges,cuts=cuts,use_grid_fill=True,
                                  use_single_edge=True,smooth=0.)
        after=sum(not e.is_manifold for e in bm.edges)
        if after!=before:
            raise ValueError('patch changed nonmanifold edge count')
        bm.normal_update()
        bm.to_mesh(mesh)
        mesh.update()
        return dict(edges=len(edges),nonmanifold_before=before,nonmanifold_after=after)
    finally:
        bm.free()


def aperture_sections(p,edges,stations,vertical_range,min_depth):
    """Track two opposing material boundaries on ordered X cross sections."""
    i,j=edges.T
    a,b=p[i],p[j]
    sections=[]
    for x in stations:
        valid=(a[:,0]<=x)&(b[:,0]>x)|(b[:,0]<=x)&(a[:,0]>x)
        v,w=a[valid],b[valid]
        q=v+(w-v)*((x-v[:,0])/(w[:,0]-v[:,0]))[:,None]
        q=q[(q[:,2]>min_depth)&(q[:,1]>vertical_range[0])&(q[:,1]<vertical_range[1])]
        if len(q)<2:
            raise ValueError('unobserved aperture')
        q=q[q[:,1].argsort()]
        k=np.argmax(np.diff(q[:,1]))
        sections.append(q[k:k+2])
    return np.array(sections)


def guarded_displacement(mesh,positions,offset,min_area=.25):
    """Backtrack displacements to preserve projected triangle orientation and area."""
    mesh.calc_loop_triangles()
    tri=np.empty(len(mesh.loop_triangles)*3,'i')
    mesh.loop_triangles.foreach_get('vertices',tri)
    tri=tri.reshape(-1,3)
    a,b,c=tri[(np.linalg.norm(offset,axis=1)>0)[tri].any(1)].T
    def normals(p):
        return np.cross(p[b]-p[a],p[c]-p[a])
    n=normals(positions)
    for step in .8**np.arange(20):
        q=positions+step*offset
        if np.all((normals(q)*n).sum(1)>=min_area*(n*n).sum(1)):
            return q,float(step)
    raise ValueError('unsafe patch deformation')
