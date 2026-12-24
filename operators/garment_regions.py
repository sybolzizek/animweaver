"""Transfer region seeds on the garment graph, ignoring adjacent folded layers."""
import numpy as np

def surface_regions(vertices,triangles,allowed):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    v=np.asarray(vertices,float)
    tri=np.asarray(triangles,int)
    idx=np.flatnonzero(allowed)
    edges=tri[:,[0,1,1,2,2,0]].reshape(-1,2)
    a=coo_matrix((np.ones(len(edges)),edges.T),shape=(len(v),len(v))).tocsr()
    _,label=connected_components(a[idx][:,idx],directed=False)
    return [idx[label==i] for i in np.argsort(-np.bincount(label))],a.maximum(a.T)


def diffuse_region(graph, weights, *, iterations, fixed):
    from scipy.sparse import diags
    w=np.asarray(weights,float).copy()
    if not np.all((w>=0)&(w<=1)): raise ValueError('Expected blend weights')
    mat=diags(1/np.maximum(1,graph.sum(axis=1).A1))@graph
    moving=(~np.asarray(fixed,bool))&(graph.sum(axis=1).A1>0)
    for _ in range(iterations):
        w[moving]=(.18*w+.82*(mat@w))[moving]
    return w
