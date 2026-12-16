import {
  Box3,
  Object3D,
  PerspectiveCamera,
  Vector3,
} from 'three';
import type {ThreeProjectRuntime3D} from './three-project-runtime.mjs';
import type {ThreeController3D, ThreeFrameSample3D} from './three-controller.mjs';
import {threeWorldBounds3D} from './three-camera-ops.mjs';
import {resolveThreeNodeRef3D} from './three-refs.mjs';
import type {ThreeNodeRef3D} from './three-refs.mjs';
import {sampleThreeSurfaceAnchor3D} from './three-surface-anchor.mjs';
import type {ThreeSurfaceAnchor3D} from './three-surface-anchor.mjs';

export type ThreeCameraFrameInspection3D = {
  ndc_min: readonly [number, number, number];
  ndc_max: readonly [number, number, number];
  behind_camera: number;
  clipped_corners: number;
  max_overflow: number;
};

export type ThreeAnchorInspectionSpec3D = {
  key: string;
  child: ThreeNodeRef3D;
  anchor: ThreeSurfaceAnchor3D;
  tolerance?: number;
};

export type ThreeContactInspectionSpec3D = {
  key: string;
  subject: ThreeNodeRef3D;
  target: ThreeNodeRef3D;
  tolerance?: number;
};

export type ThreeShotInspectionRecord3D = {
  frame: number;
  time: number;
  invalid_objects: readonly string[];
  singular_objects: readonly string[];
  camera: ThreeCameraFrameInspection3D | null;
  anchors: readonly {key: string; residual: number; tolerance: number}[];
  contacts: readonly {key: string; residual: number; tolerance: number}[];
};

const _local = new Vector3();
const _ndc = new Vector3();
const _world = new Vector3();
const _targetWorld = new Vector3();

function boxCorners(box: Box3) {
  const result: Vector3[] = [];
  for (const x of [box.min.x, box.max.x])
    for (const y of [box.min.y, box.max.y])
      for (const z of [box.min.z, box.max.z]) result.push(new Vector3(x, y, z));
  return result;
}

export function inspectThreeCameraFrame3D(
  camera: PerspectiveCamera,
  targets: readonly Object3D[],
  margin = 0,
): ThreeCameraFrameInspection3D {
  if (!Number.isFinite(margin) || margin < 0 || margin >= 1)
    throw new Error('Three camera inspection margin must be in [0, 1)');
  const box = threeWorldBounds3D(targets);
  camera.updateWorldMatrix(true, false);
  camera.matrixWorldInverse.copy(camera.matrixWorld).invert();
  const min = new Vector3(Infinity, Infinity, Infinity);
  const max = new Vector3(-Infinity, -Infinity, -Infinity);
  const allowed = 1 - margin;
  let behind = 0, clipped = 0, overflow = 0;
  for (const point of boxCorners(box)) {
    _local.copy(point).applyMatrix4(camera.matrixWorldInverse);
    if (_local.z >= -camera.near) behind++;
    _ndc.copy(point).project(camera);
    min.min(_ndc); max.max(_ndc);
    const amount = Math.max(Math.abs(_ndc.x) - allowed, Math.abs(_ndc.y) - allowed, 0);
    overflow = Math.max(overflow, amount);
    if (_local.z >= -camera.near || _ndc.z < -1 || _ndc.z > 1 || amount > 0) clipped++;
  }
  return {
    ndc_min:min.toArray() as [number, number, number],
    ndc_max:max.toArray() as [number, number, number],
    behind_camera:behind,
    clipped_corners:clipped,
    max_overflow:overflow,
  };
}

export function inspectThreeObjectState3D(root: Object3D) {
  const invalid: string[] = [];
  const singular: string[] = [];
  root.updateMatrixWorld(true);
  root.traverse(object => {
    const key = object.userData.animweaver?.source_node_key ?? object.name ?? object.uuid;
    if (object.matrixWorld.elements.some(value => !Number.isFinite(value))) invalid.push(String(key));
    else if (Math.abs(object.matrixWorld.determinant()) < 1e-12) singular.push(String(key));
  });
  return {invalid_objects:invalid, singular_objects:singular};
}

export function createThreeShotInspector3D(options: {
  key: string;
  runtime: ThreeProjectRuntime3D;
  camera?: PerspectiveCamera | null;
  camera_targets?: readonly Object3D[];
  camera_margin?: number;
  anchors?: readonly ThreeAnchorInspectionSpec3D[];
  contacts?: readonly ThreeContactInspectionSpec3D[];
}): ThreeController3D & {
  records: ThreeShotInspectionRecord3D[];
  latest(): ThreeShotInspectionRecord3D | null;
} {
  if (!options.key?.trim()) throw new Error('Three shot-inspector key must not be empty');
  if (options.camera && !options.camera_targets?.length)
    throw new Error('Three camera inspection needs target objects');
  const anchors = (options.anchors ?? []).map(spec => ({
    ...spec,
    child:resolveThreeNodeRef3D(options.runtime, spec.child),
    tolerance:spec.tolerance ?? 1e-5,
  }));
  for (const anchor of anchors)
    if (!Number.isFinite(anchor.tolerance) || anchor.tolerance < 0)
      throw new Error(`Three anchor inspection ${anchor.key} tolerance must be non-negative`);
  const contacts = (options.contacts ?? []).map(spec => ({
    ...spec,
    subject:resolveThreeNodeRef3D(options.runtime, spec.subject),
    target:resolveThreeNodeRef3D(options.runtime, spec.target),
    tolerance:spec.tolerance ?? 1e-3,
  }));
  for (const contact of contacts) {
    if (!contact.key?.trim()) throw new Error('Three contact inspection key must not be empty');
    if (!Number.isFinite(contact.tolerance) || contact.tolerance < 0)
      throw new Error(`Three contact inspection ${contact.key} tolerance must be non-negative`);
  }
  const records: ThreeShotInspectionRecord3D[] = [];

  function inspect(frame: ThreeFrameSample3D) {
    const state = inspectThreeObjectState3D(options.runtime.root);
    const camera = options.camera
      ? inspectThreeCameraFrame3D(options.camera, options.camera_targets!, options.camera_margin ?? 0)
      : null;
    const anchorResults = anchors.map(spec => {
      const target = sampleThreeSurfaceAnchor3D(options.runtime, spec.anchor).position;
      const residual = spec.child.getWorldPosition(_world).distanceTo(target);
      return {key:spec.key, residual, tolerance:spec.tolerance};
    });
    const contactResults = contacts.map(spec => ({
      key:spec.key,
      residual:spec.subject.getWorldPosition(_world)
        .distanceTo(spec.target.getWorldPosition(_targetWorld)),
      tolerance:spec.tolerance,
    }));
    const record: ThreeShotInspectionRecord3D = {
      frame:frame.frame,
      time:frame.time,
      ...state,
      camera,
      anchors:anchorResults,
      contacts:contactResults,
    };
    records.push(record);
    return record;
  }

  return {
    key:options.key,
    records,
    latest:() => records.at(-1) ?? null,
    reset() { records.length = 0; },
    sample(frame) {
      const record = inspect(frame);
      const diagnostics = [];
      if (record.invalid_objects.length) diagnostics.push({
        controller:options.key,
        code:'non_finite_transform',
        severity:'error' as const,
        message:record.invalid_objects.join(', '),
      });
      if (record.singular_objects.length) diagnostics.push({
        controller:options.key,
        code:'singular_transform',
        severity:'error' as const,
        message:record.singular_objects.join(', '),
      });
      if (record.camera && (record.camera.clipped_corners || record.camera.behind_camera))
        diagnostics.push({
          controller:options.key,
          code:'camera_frame_violation',
          severity:'error' as const,
          value:record.camera.max_overflow,
        });
      for (const anchor of record.anchors) if (anchor.residual > anchor.tolerance)
        diagnostics.push({
          controller:options.key,
          code:`anchor_drift:${anchor.key}`,
          severity:'error' as const,
          value:anchor.residual,
          limit:anchor.tolerance,
        });
      for (const contact of record.contacts) if (contact.residual > contact.tolerance)
        diagnostics.push({
          controller:options.key,
          code:`contact_drift:${contact.key}`,
          severity:'error' as const,
          value:contact.residual,
          limit:contact.tolerance,
        });
      return diagnostics;
    },
  };
}
