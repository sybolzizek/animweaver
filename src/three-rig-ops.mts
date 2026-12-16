import {
  Bone,
  Matrix4,
  Object3D,
  Quaternion,
  SkinnedMesh,
  Vector3,
} from 'three';
import {CCDIKSolver} from 'three/addons/animation/CCDIKSolver.js';
import type {IK} from 'three/addons/animation/CCDIKSolver.js';
import type {ThreeProjectRuntime3D} from './three-project-runtime.mjs';
import type {ThreeController3D, ThreeFrameSample3D} from './three-controller.mjs';
import {
  resolveThreeBoneRef3D,
  resolveThreeNodeRef3D,
  resolveThreeSkinnedMeshRef3D,
} from './three-refs.mjs';
import type {ThreeNodeRef3D} from './three-refs.mjs';

export type ThreeBoneRotationControllerOptions3D = {
  key: string;
  runtime: ThreeProjectRuntime3D;
  bone: ThreeNodeRef3D;
  rotation(frame: ThreeFrameSample3D, bone: Bone): Quaternion | null | undefined;
  mode?: 'replace' | 'multiply';
  weight?: number | ((frame: ThreeFrameSample3D) => number);
};

export type ThreeMatchTransformControllerOptions3D = {
  key: string;
  runtime: ThreeProjectRuntime3D;
  driven: ThreeNodeRef3D;
  target: ThreeNodeRef3D;
  position?: boolean;
  orientation?: boolean;
  tolerance?: number;
};

export type ThreeCcdIkLink3D = {
  bone: ThreeNodeRef3D;
  enabled?: boolean;
  limitation?: readonly [number, number, number];
  rotation_min?: readonly [number, number, number];
  rotation_max?: readonly [number, number, number];
};

export type ThreeCcdIkControllerOptions3D = {
  key: string;
  runtime: ThreeProjectRuntime3D;
  mesh: ThreeNodeRef3D;
  target: ThreeNodeRef3D;
  effector: ThreeNodeRef3D;
  links: readonly ThreeCcdIkLink3D[];
  iterations?: number;
  min_angle?: number;
  max_angle?: number;
  blend?: number;
  tolerance?: number;
};

const _parentInverse = new Matrix4();
const _parentQuaternion = new Quaternion();
const _position = new Vector3();
const _targetPosition = new Vector3();
const _targetQuaternion = new Quaternion();
const _resultQuaternion = new Quaternion();

function assertKey(value: string, label: string) {
  if (!value?.trim()) throw new Error(`${label} must not be empty`);
}

function unitWeight(value: number, label: string) {
  if (!Number.isFinite(value) || value < 0 || value > 1)
    throw new Error(`${label} must be in [0, 1]`);
  return value;
}

function finiteQuaternion(value: Quaternion, label: string) {
  if (![value.x, value.y, value.z, value.w].every(Number.isFinite) || value.lengthSq() < 1e-18)
    throw new Error(`${label} must return a finite non-zero Quaternion`);
}

function finiteVector(value: readonly [number, number, number] | undefined, label: string) {
  if (value && (value.length !== 3 || value.some(component => !Number.isFinite(component))))
    throw new Error(`${label} must contain three finite values`);
}

function applyWorldPosition(object: Object3D, world: Vector3) {
  if (!object.parent) object.position.copy(world);
  else {
    object.parent.updateWorldMatrix(true, false);
    _parentInverse.copy(object.parent.matrixWorld).invert();
    object.position.copy(world).applyMatrix4(_parentInverse);
  }
}

function applyWorldQuaternion(object: Object3D, world: Quaternion) {
  if (!object.parent) object.quaternion.copy(world);
  else {
    object.parent.getWorldQuaternion(_parentQuaternion);
    object.quaternion.copy(_parentQuaternion.invert().multiply(world));
  }
}

function contains(root: Object3D, possibleChild: Object3D) {
  for (let current: Object3D | null = possibleChild; current; current = current.parent)
    if (current === root) return true;
  return false;
}

/** Applies shot-authored FK without inventing another animation-track format. */
export function createThreeBoneRotationController3D(
  options: ThreeBoneRotationControllerOptions3D,
): ThreeController3D {
  assertKey(options.key, 'Three FK controller key');
  const bone = resolveThreeBoneRef3D(options.runtime, options.bone);
  const base = bone.quaternion.clone();
  const mode = options.mode ?? 'replace';
  if (!['replace', 'multiply'].includes(mode)) throw new Error(`Three FK mode ${mode} is invalid`);
  if (typeof options.weight === 'number') unitWeight(options.weight, 'Three FK weight');
  return {
    key:options.key,
    before_source() {
      bone.quaternion.copy(base);
      bone.updateMatrixWorld(true);
    },
    sample(frame) {
      const rotation = options.rotation(frame, bone);
      if (!rotation) return;
      finiteQuaternion(rotation, `Three FK controller ${options.key}`);
      const weight = unitWeight(
        typeof options.weight === 'function' ? options.weight(frame) : options.weight ?? 1,
        `Three FK controller ${options.key} weight`,
      );
      _resultQuaternion.copy(rotation).normalize();
      if (mode === 'multiply') _resultQuaternion.premultiply(bone.quaternion);
      bone.quaternion.slerp(_resultQuaternion, weight).normalize();
      bone.updateMatrixWorld(true);
    },
  };
}

/** Drives one native Object3D origin to another, usually an IK target to a contact marker. */
export function createThreeMatchTransformController3D(
  options: ThreeMatchTransformControllerOptions3D,
): ThreeController3D {
  assertKey(options.key, 'Three match-transform controller key');
  const driven = resolveThreeNodeRef3D(options.runtime, options.driven);
  const target = resolveThreeNodeRef3D(options.runtime, options.target);
  if (driven === target || contains(driven, target))
    throw new Error('Three match-transform target must not be inside the driven object');
  const position = options.position ?? true;
  const orientation = options.orientation ?? false;
  if (!position && !orientation) throw new Error('Three match-transform controller has nothing to match');
  const tolerance = options.tolerance ?? 1e-5;
  if (!Number.isFinite(tolerance) || tolerance < 0)
    throw new Error('Three match-transform tolerance must be non-negative');
  return {
    key:options.key,
    sample() {
      target.updateWorldMatrix(true, true);
      if (position) applyWorldPosition(driven, target.getWorldPosition(_targetPosition));
      if (orientation) applyWorldQuaternion(driven, target.getWorldQuaternion(_targetQuaternion));
      driven.updateWorldMatrix(false, true);
      const residual = position
        ? driven.getWorldPosition(_position).distanceTo(_targetPosition)
        : 0;
      return {
        controller:options.key,
        code:'match_transform_residual',
        severity:residual > tolerance ? 'error' : 'info',
        value:residual,
        limit:tolerance,
      };
    },
  };
}

function skeletonIndex(mesh: SkinnedMesh, bone: Bone, label: string) {
  const index = mesh.skeleton.bones.indexOf(bone);
  if (index < 0) throw new Error(`${label} is not part of mesh ${mesh.name || mesh.uuid} skeleton`);
  return index;
}

function linkVector(value: readonly [number, number, number] | undefined, label: string) {
  finiteVector(value, label);
  return value ? new Vector3().fromArray(value) : undefined;
}

/** Thin adapter around Three's official CCDIKSolver. Target, effector and links stay native bones. */
export function createThreeCcdIkController3D(
  options: ThreeCcdIkControllerOptions3D,
): ThreeController3D {
  assertKey(options.key, 'Three CCD IK controller key');
  if (!options.links.length) throw new Error('Three CCD IK needs at least one link');
  const mesh = resolveThreeSkinnedMeshRef3D(options.runtime, options.mesh);
  const target = resolveThreeBoneRef3D(options.runtime, options.target);
  const effector = resolveThreeBoneRef3D(options.runtime, options.effector);
  const targetIndex = skeletonIndex(mesh, target, 'Three CCD IK target');
  const effectorIndex = skeletonIndex(mesh, effector, 'Three CCD IK effector');
  let previous: Object3D = effector;
  const links = options.links.map((link, index) => {
    const bone = resolveThreeBoneRef3D(options.runtime, link.bone);
    if (previous.parent !== bone)
      throw new Error(`Three CCD IK link ${index} must be the parent of the preceding effector or link`);
    previous = bone;
    return {
      index:skeletonIndex(mesh, bone, `Three CCD IK link ${index}`),
      enabled:link.enabled,
      limitation:linkVector(link.limitation, `Three CCD IK link ${index} limitation`),
      rotationMin:linkVector(link.rotation_min, `Three CCD IK link ${index} rotation minimum`),
      rotationMax:linkVector(link.rotation_max, `Three CCD IK link ${index} rotation maximum`),
    };
  });
  const iterations = options.iterations ?? 8;
  if (!Number.isInteger(iterations) || iterations < 1)
    throw new Error('Three CCD IK iterations must be a positive integer');
  for (const [value, label] of [
    [options.min_angle, 'minimum angle'], [options.max_angle, 'maximum angle'],
  ] as const) if (value != null && (!Number.isFinite(value) || value < 0))
    throw new Error(`Three CCD IK ${label} must be a non-negative finite value`);
  if (options.min_angle != null && options.max_angle != null && options.min_angle > options.max_angle)
    throw new Error('Three CCD IK minimum angle exceeds maximum angle');
  const blend = unitWeight(options.blend ?? 1, 'Three CCD IK blend');
  const tolerance = options.tolerance ?? 1e-3;
  if (!Number.isFinite(tolerance) || tolerance < 0)
    throw new Error('Three CCD IK tolerance must be non-negative');
  const ik: IK = {
    target:targetIndex,
    effector:effectorIndex,
    links,
    iteration:iterations,
    minAngle:options.min_angle,
    maxAngle:options.max_angle,
    blendFactor:blend,
  };
  const solver = new CCDIKSolver(mesh, [ik]);
  return {
    key:options.key,
    before_source() {
      mesh.skeleton.pose();
      options.runtime.root.updateMatrixWorld(true);
      mesh.skeleton.update();
    },
    sample() {
      options.runtime.root.updateMatrixWorld(true);
      solver.update();
      mesh.skeleton.update();
      const residual = effector.getWorldPosition(_position)
        .distanceTo(target.getWorldPosition(_targetPosition));
      return {
        controller:options.key,
        code:'ccd_ik_residual',
        severity:residual > tolerance ? 'error' : 'info',
        value:residual,
        limit:tolerance,
      };
    },
  };
}
