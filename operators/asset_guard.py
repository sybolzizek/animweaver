"""Compare authored mesh data separately from animation, lighting and transforms."""
import hashlib
import numpy as np


def digest(data, field, width, dtype='f'):
    a=np.empty(len(data)*width,dtype)
    data.foreach_get(field,a)
    return hashlib.sha256(a).hexdigest()


def snapshot(obj):
    mesh=obj.data
    state={'vertices':digest(mesh.vertices,'co',3),
           'loops':digest(mesh.loops,'vertex_index',1,'i'),
           'faces':digest(mesh.polygons,'loop_start',1,'i')}
    if mesh.shape_keys:
        for key in mesh.shape_keys.key_blocks:
            state['key/'+key.name]=(digest(key.data,'co',3),key.relative_key.name if key.relative_key else None)
    return state


def compare(reference,candidate):
    return dict(added=sorted(candidate.keys()-reference.keys()),
                removed=sorted(reference.keys()-candidate.keys()),
                changed=sorted(k for k in reference.keys()&candidate.keys() if reference[k]!=candidate[k]))


def require_unchanged(reference,obj):
    diff=compare(reference,snapshot(obj))
    if any(diff.values()):
        raise ValueError(f'Authored geometry changed on {obj.name}: {diff}')

