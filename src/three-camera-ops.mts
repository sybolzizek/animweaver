import {
  Box3,
  Matrix4,
  Object3D,
  PerspectiveCamera,
  Quaternion,
  Vector3,
} from 'three';
import type {ThreeController3D} from './three-controller.mjs';

/** World-space query. Write out or return a Vector3. Future queries require a scene-independent source. */
export type ThreePositionSampler3D = (time: number, out: Vector3) => Vector3 | void;
export type ThreeScalarSampler3D = number | ((time: number) => number);

function finitePosition(sample: ThreePositionSampler3D, time: number, out: Vector3) {
  if (!Number.isFinite(time)) throw new Error('Camera query time must be finite');
  out.set(NaN, NaN, NaN);
  const value = sample(time, out);
  if (value) out.copy(value);
  if (![out.x, out.y, out.z].every(Number.isFinite)) throw new Error('Camera position query must supply a finite world position');
  return out;
}
function scalarAt(sample: ThreeScalarSampler3D, time: number) {
  const value = typeof sample === 'function' ? sample(time) : sample;
  if (!Number.isFinite(value)) throw new Error('Camera scalar query must be finite');
  return value;
}

/** Attention mixing, independent of the camera's position or FOV. Zero-weight sources are not queried. */
export function createWeightedTarget3D(targets: readonly {
  sample: ThreePositionSampler3D;
  weight?: ThreeScalarSampler3D;
}[]): ThreePositionSampler3D {
  if (!Array.isArray(targets) || !targets.length || targets.some(t => typeof t.sample !== 'function'))
    throw new Error('Camera attention needs position samplers');
  const sources = targets.map(t => ({...t})), point = new Vector3(), sum = new Vector3();
  return (time, out) => {
    if (!Number.isFinite(time)) throw new Error('Camera query time must be finite');
    const weights = sources.map(t => scalarAt(t.weight ?? 1, time));
    if (weights.some(w => w < 0)) throw new Error('Camera attention weights must be non-negative');
    const maximum = weights.reduce((a,b) => Math.max(a,b), 0);
    if (maximum === 0) throw new Error('Camera attention needs positive total weight');
    const total = weights.reduce((a, b) => a + b / maximum, 0);
    sum.set(0,0,0);
    for (let i = 0; i < sources.length; i++) {
      if (weights[i] === 0) continue;
      sum.addScaledVector(finitePosition(sources[i].sample, time, point), weights[i] / maximum / total);
    }
    if (![sum.x, sum.y, sum.z].every(Number.isFinite)) throw new Error('Camera attention overflow');
    return out.copy(sum);
  };
}

/** Explicit temporal taps, not accumulated damping. Positive offsets read the future. */
export function createTemporalPositionSampler3D(
  sample: ThreePositionSampler3D,
  taps: readonly {offset: number; weight: number}[],
): ThreePositionSampler3D {
  if (typeof sample !== 'function' || !Array.isArray(taps) || !taps.length ||
      taps.some(t => !Number.isFinite(t.offset) || !Number.isFinite(t.weight) || t.weight < 0))
    throw new Error('Temporal position taps need finite offsets and non-negative weights');
  return createWeightedTarget3D(taps.map(({offset, weight}) => ({weight, sample:(time,out) => sample(time + offset, out)})));
}

/** Authored position, attention, FOV and roll. It does not fit bounds, infer cuts or avoid obstacles. */
export function createCameraRigController3D(options: {
  key: string;
  camera: PerspectiveCamera;
  position: ThreePositionSampler3D;
  target: ThreePositionSampler3D;
  fov?: ThreeScalarSampler3D;
  roll?: ThreeScalarSampler3D;
  up?: readonly [number, number, number] | ThreePositionSampler3D;
}): ThreeController3D {
  if (!options.key?.trim() || !options.camera?.isPerspectiveCamera ||
      typeof options.position !== 'function' || typeof options.target !== 'function')
    throw new Error('Camera rig needs a key, PerspectiveCamera, position and target samplers');
  const {key, camera, position, target, fov, roll} = options;
  const initialUp = typeof options.up === 'function' ? null : [...(options.up ?? camera.up.toArray())];
  if (initialUp && (initialUp.length !== 3 || initialUp.some(v => !Number.isFinite(v)) || Math.hypot(...initialUp) < 1e-12))
    throw new Error('Camera rig up must be a finite nonzero vector');
  const upQuery = typeof options.up === 'function' ? options.up : null;
  const p = new Vector3(), look = new Vector3(), up = new Vector3(), direction = new Vector3();
  const a = new Vector3(), b = new Vector3(), c = new Vector3();
  return {key, sample(frame) {
    // Validate all queried values before writing the native camera.
    finitePosition(position, frame.time, p); finitePosition(target, frame.time, look);
    if (upQuery) finitePosition(upQuery, frame.time, up); else up.fromArray(initialUp!);
    const fovValue = scalarAt(fov ?? camera.fov, frame.time), rollValue = scalarAt(roll ?? 0, frame.time);
    if (fovValue <= 0 || fovValue >= 180) throw new Error('Camera FOV must be between zero and 180 degrees');
    direction.subVectors(look, p);
    if (!Number.isFinite(direction.length()) || !Number.isFinite(up.length()) || direction.lengthSq() < 1e-16 || up.lengthSq() < 1e-16)
      throw new Error('Camera rig needs a distinct target and nonzero up');
    direction.normalize();up.normalize();
    if (Math.abs(direction.dot(up)) > 1 - 1e-10) throw new Error('Camera rig up must not be parallel to its view direction');
    if (camera.parent) {
      camera.parent.updateWorldMatrix(true, false);
      const matrix = camera.parent.matrixWorld;
      a.setFromMatrixColumn(matrix, 0);b.setFromMatrixColumn(matrix, 1);c.setFromMatrixColumn(matrix, 2);
      const scale = a.length(), tolerance = 1e-6 * scale;
      if (!(scale > 1e-12) || !Number.isFinite(scale) || Math.abs(b.length()-scale)>tolerance || Math.abs(c.length()-scale)>tolerance ||
          Math.abs(a.dot(b))>scale*scale*1e-6 || Math.abs(a.dot(c))>scale*scale*1e-6 || Math.abs(b.dot(c))>scale*scale*1e-6 || matrix.determinant()<=0)
        throw new Error('Camera rig parent must have uniform positive world scale without shear');
    }
    applyWorldPosition(camera, p);camera.up.copy(up);camera.lookAt(look);camera.rotateZ(rollValue);
    camera.fov = fovValue;camera.updateProjectionMatrix();camera.updateWorldMatrix(false, false);
  }};
}

export type FramePerspectiveCameraOptions3D = {
  margin?: number;
  min_distance?: number;
  update_clipping?: boolean;
  clipping_padding?: number;
};

export type FollowCameraControllerOptions3D = {
  key: string;
  camera: PerspectiveCamera;
  target: Object3D;
  offset: readonly [number, number, number];
  target_offset?: readonly [number, number, number];
  space?: 'world' | 'target';
};

const _center = new Vector3();
const _size = new Vector3();
const _worldQuaternion = new Quaternion();
const _inverseQuaternion = new Quaternion();
const _back = new Vector3();
const _corner = new Vector3();
const _local = new Vector3();
const _target = new Vector3();
const _position = new Vector3();
const _offset = new Vector3();
const _parentInverse = new Matrix4();

export function threeWorldBounds3D(objects: readonly Object3D[]) {
  if (!objects.length) throw new Error('Three bounds need at least one object');
  const box = new Box3().makeEmpty();
  for (const object of objects) {
    object.updateWorldMatrix(true, true);
    box.expandByObject(object, true);
  }
  if (box.isEmpty()) throw new Error('Three bounds contain no geometry');
  return box;
}

function corners(box: Box3) {
  const result: Vector3[] = [];
  for (const x of [box.min.x, box.max.x])
    for (const y of [box.min.y, box.max.y])
      for (const z of [box.min.z, box.max.z]) result.push(new Vector3(x, y, z));
  return result;
}

function applyWorldPosition(object: Object3D, world: Vector3) {
  if (!object.parent) object.position.copy(world);
  else {
    object.parent.updateWorldMatrix(true, false);
    _parentInverse.copy(object.parent.matrixWorld).invert();
    object.position.copy(world).applyMatrix4(_parentInverse);
  }
}

/** Repositions a perspective camera along its current view axis so all target bounds fit. */
export function framePerspectiveCamera3D(
  camera: PerspectiveCamera,
  targets: readonly Object3D[],
  options: FramePerspectiveCameraOptions3D = {},
) {
  if (!(camera as PerspectiveCamera).isPerspectiveCamera)
    throw new Error('Three camera framing requires a PerspectiveCamera');
  const margin = options.margin ?? 1.1;
  const minDistance = options.min_distance ?? camera.near * 2;
  if (!Number.isFinite(margin) || margin < 1) throw new Error('Three camera margin must be at least one');
  if (!Number.isFinite(minDistance) || minDistance <= 0)
    throw new Error('Three camera minimum distance must be positive');
  const box = threeWorldBounds3D(targets);
  box.getCenter(_center);
  box.getSize(_size);
  camera.updateWorldMatrix(true, false);
  camera.getWorldQuaternion(_worldQuaternion);
  _inverseQuaternion.copy(_worldQuaternion).invert();
  const tanVertical = Math.tan(camera.fov * Math.PI / 360) / camera.zoom;
  const tanHorizontal = tanVertical * camera.aspect;
  if (!(tanVertical > 0) || !(tanHorizontal > 0)) throw new Error('Three camera projection is invalid');

  let distance = minDistance;
  let minLocalZ = Infinity;
  let maxLocalZ = -Infinity;
  for (const point of corners(box)) {
    _local.copy(point).sub(_center).applyQuaternion(_inverseQuaternion);
    minLocalZ = Math.min(minLocalZ, _local.z);
    maxLocalZ = Math.max(maxLocalZ, _local.z);
    distance = Math.max(
      distance,
      _local.z + Math.abs(_local.x) * margin / tanHorizontal,
      _local.z + Math.abs(_local.y) * margin / tanVertical,
    );
  }
  _back.set(0, 0, 1).applyQuaternion(_worldQuaternion);
  applyWorldPosition(camera, _position.copy(_center).addScaledVector(_back, distance));
  if (options.update_clipping) {
    const padding = options.clipping_padding ?? Math.max(0.01, _size.length() * 0.05);
    camera.near = Math.max(0.001, distance - maxLocalZ - padding);
    camera.far = Math.max(camera.near + 0.001, distance - minLocalZ + padding);
  }
  camera.updateProjectionMatrix();
  camera.updateWorldMatrix(false, false);
  return {box, center:_center.clone(), distance, size:_size.clone()};
}

export function createFrameCameraController3D(options: {
  key: string;
  camera: PerspectiveCamera;
  targets: readonly Object3D[];
  framing?: FramePerspectiveCameraOptions3D;
}): ThreeController3D {
  if (!options.key?.trim()) throw new Error('Three frame-camera controller key must not be empty');
  return {
    key:options.key,
    sample() {
      framePerspectiveCamera3D(options.camera, options.targets, options.framing);
    },
  };
}

export function createFollowCameraController3D(
  options: FollowCameraControllerOptions3D,
): ThreeController3D {
  if (!options.key?.trim()) throw new Error('Three follow-camera controller key must not be empty');
  if (options.offset.length !== 3 || options.offset.some(value => !Number.isFinite(value)))
    throw new Error('Three follow-camera offset must contain three finite values');
  const targetOffset = options.target_offset ?? [0, 0, 0];
  if (targetOffset.length !== 3 || targetOffset.some(value => !Number.isFinite(value)))
    throw new Error('Three follow-camera target offset must contain three finite values');

  return {
    key:options.key,
    sample() {
      options.target.updateWorldMatrix(true, true);
      options.target.getWorldPosition(_target);
      options.target.getWorldQuaternion(_worldQuaternion);
      _offset.fromArray(options.offset);
      if ((options.space ?? 'world') === 'target') _offset.applyQuaternion(_worldQuaternion);
      applyWorldPosition(options.camera, _position.copy(_target).add(_offset));
      _offset.fromArray(targetOffset);
      if ((options.space ?? 'world') === 'target') _offset.applyQuaternion(_worldQuaternion);
      options.camera.lookAt(_target.add(_offset));
      options.camera.updateWorldMatrix(false, false);
    },
  };
}
