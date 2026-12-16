import { Matrix4, Quaternion, Vector3, } from 'three';
import { resolveThreeMeshRef3D, resolveThreeNodeRef3D, threeNodeRefFromObject3D, } from './three-refs.mjs';
const _a = new Vector3();
const _b = new Vector3();
const _c = new Vector3();
const _position = new Vector3();
const _tangent = new Vector3();
const _bitangent = new Vector3();
const _normal = new Vector3();
const _basis = new Matrix4();
const _parentInverse = new Matrix4();
const _parentQuaternion = new Quaternion();
const _childPosition = new Vector3();
function vertexIndex(mesh, faceIndex, corner) {
    const offset = faceIndex * 3 + corner;
    const index = mesh.geometry.index;
    const position = mesh.geometry.getAttribute('position');
    const result = index ? index.getX(offset) : offset;
    if (!position || offset < 0 || offset >= (index?.count ?? position.count) || result >= position.count)
        throw new Error(`Three surface face ${faceIndex} leaves mesh geometry`);
    return result;
}
function updateDeformation(mesh) {
    mesh.updateWorldMatrix(true, true);
    const skinned = mesh;
    if (skinned.isSkinnedMesh)
        skinned.skeleton?.update();
}
function assertAnchor(anchor) {
    if (!Number.isInteger(anchor.face_index) || anchor.face_index < 0)
        throw new Error('Three surface anchor face index must be a non-negative integer');
    if (!Array.isArray(anchor.barycentric) || anchor.barycentric.length !== 3 ||
        anchor.barycentric.some(value => !Number.isFinite(value) || value < -1e-6))
        throw new Error('Three surface anchor barycentric coordinates are invalid');
    const sum = anchor.barycentric.reduce((total, value) => total + value, 0);
    if (Math.abs(sum - 1) > 1e-5)
        throw new Error('Three surface anchor barycentric coordinates must sum to one');
    if (anchor.normal_offset != null && !Number.isFinite(anchor.normal_offset))
        throw new Error('Three surface anchor normal offset must be finite');
    if (anchor.local_offset &&
        (anchor.local_offset.length !== 3 || anchor.local_offset.some(value => !Number.isFinite(value))))
        throw new Error('Three surface anchor local offset must contain three finite values');
}
/** Captures a stable triangle reference from a BVH hit without retaining the hit Object3D. */
export function captureThreeSurfaceAnchor3D(runtime, hit, options = {}) {
    if (hit.face_index == null || !hit.barycentric)
        throw new Error('Three ray hit has no triangle and barycentric coordinates');
    const anchor = {
        surface: threeNodeRefFromObject3D(runtime, hit.object),
        face_index: hit.face_index,
        barycentric: hit.barycentric,
        ...options,
    };
    assertAnchor(anchor);
    return anchor;
}
/** Samples the current deformed triangle directly through Mesh.getVertexPosition. */
export function sampleThreeSurfaceAnchor3D(runtime, anchor) {
    assertAnchor(anchor);
    const mesh = resolveThreeMeshRef3D(runtime, anchor.surface);
    updateDeformation(mesh);
    mesh.getVertexPosition(vertexIndex(mesh, anchor.face_index, 0), _a).applyMatrix4(mesh.matrixWorld);
    mesh.getVertexPosition(vertexIndex(mesh, anchor.face_index, 1), _b).applyMatrix4(mesh.matrixWorld);
    mesh.getVertexPosition(vertexIndex(mesh, anchor.face_index, 2), _c).applyMatrix4(mesh.matrixWorld);
    _tangent.subVectors(_b, _a);
    _normal.subVectors(_b, _a).cross(_c.clone().sub(_a));
    if (_tangent.lengthSq() < 1e-18 || _normal.lengthSq() < 1e-18)
        throw new Error(`Three surface anchor face ${anchor.face_index} is degenerate`);
    _tangent.normalize();
    _normal.normalize();
    _bitangent.crossVectors(_normal, _tangent).normalize();
    _position.set(0, 0, 0)
        .addScaledVector(_a, anchor.barycentric[0])
        .addScaledVector(_b, anchor.barycentric[1])
        .addScaledVector(_c, anchor.barycentric[2]);
    const offset = anchor.local_offset ?? [0, 0, 0];
    _position
        .addScaledVector(_tangent, offset[0])
        .addScaledVector(_bitangent, offset[1])
        .addScaledVector(_normal, offset[2] + (anchor.normal_offset ?? 0));
    _basis.makeBasis(_tangent, _bitangent, _normal);
    const quaternion = new Quaternion().setFromRotationMatrix(_basis);
    return {
        position: _position.clone(),
        tangent: _tangent.clone(),
        bitangent: _bitangent.clone(),
        normal: _normal.clone(),
        quaternion,
    };
}
function related(left, right) {
    for (let object = left.parent; object; object = object.parent)
        if (object === right)
            return true;
    for (let object = right.parent; object; object = object.parent)
        if (object === left)
            return true;
    return left === right;
}
function applyWorldPosition(object, world) {
    if (!object.parent)
        object.position.copy(world);
    else {
        object.parent.updateWorldMatrix(true, false);
        _parentInverse.copy(object.parent.matrixWorld).invert();
        object.position.copy(world).applyMatrix4(_parentInverse);
    }
}
function applyWorldQuaternion(object, world) {
    if (!object.parent)
        object.quaternion.copy(world);
    else {
        object.parent.getWorldQuaternion(_parentQuaternion);
        object.quaternion.copy(_parentQuaternion.invert().multiply(world));
    }
}
export function createThreeSurfaceAnchorController3D(runtime, options) {
    if (!options.key?.trim())
        throw new Error('Three surface-anchor controller key must not be empty');
    const child = resolveThreeNodeRef3D(runtime, options.child);
    const surface = resolveThreeMeshRef3D(runtime, options.anchor.surface);
    if (related(surface, child))
        throw new Error('Three surface anchor child and surface must not contain one another');
    const tolerance = options.tolerance ?? 1e-5;
    if (!Number.isFinite(tolerance) || tolerance < 0)
        throw new Error('Three surface-anchor tolerance must be non-negative');
    return {
        key: options.key,
        sample() {
            const frame = sampleThreeSurfaceAnchor3D(runtime, options.anchor);
            applyWorldPosition(child, frame.position);
            if (options.orient)
                applyWorldQuaternion(child, frame.quaternion);
            child.updateWorldMatrix(false, true);
            const residual = child.getWorldPosition(_childPosition).distanceTo(frame.position);
            return {
                controller: options.key,
                code: 'surface_anchor_residual',
                severity: residual > tolerance ? 'error' : 'info',
                value: residual,
                limit: tolerance,
            };
        },
    };
}
