import type {AnimationClip, Bone, Camera, Mesh, Object3D, SkinnedMesh} from 'three';
import type {ThreeProjectRuntime3D} from './three-project-runtime.mjs';

export type ThreeNodeRef3D = {
  instance: string;
  /** Omit the node to address the instance wrapper itself. */
  node?: string;
};

export type ThreeClipRef3D = {
  instance: string;
  clip: string;
};

export type ThreeNodeKind3D = 'object' | 'mesh' | 'skinned_mesh' | 'camera' | 'bone' | 'light';

function nonEmpty(value: string, label: string) {
  if (typeof value !== 'string' || !value.trim()) throw new Error(`${label} must not be empty`);
}

function assertKind(object: Object3D, kind: ThreeNodeKind3D, ref: ThreeNodeRef3D) {
  const matches = kind === 'object' ||
    (kind === 'mesh' && Boolean((object as Mesh).isMesh)) ||
    (kind === 'skinned_mesh' && Boolean((object as SkinnedMesh).isSkinnedMesh)) ||
    (kind === 'camera' && Boolean((object as Camera).isCamera)) ||
    (kind === 'bone' && Boolean((object as Object3D & {isBone?: boolean}).isBone)) ||
    (kind === 'light' && Boolean((object as Object3D & {isLight?: boolean}).isLight));
  if (!matches)
    throw new Error(`Three node ${ref.instance}/${ref.node ?? '$instance'} is not a ${kind}`);
}

/** Resolves a stable project reference to the original Three object in that instance. */
export function resolveThreeNodeRef3D(
  runtime: ThreeProjectRuntime3D,
  ref: ThreeNodeRef3D,
  kind: ThreeNodeKind3D = 'object',
) {
  nonEmpty(ref.instance, 'Three node instance');
  const instance = runtime.instances.get(ref.instance);
  if (!instance) throw new Error(`Three project instance ${ref.instance} does not exist`);
  const object = ref.node == null ? instance.root : instance.source_node(ref.node);
  if (!object) throw new Error(`Three node ${ref.instance}/${ref.node} does not exist`);
  assertKind(object, kind, ref);
  return object;
}

export function resolveThreeMeshRef3D(runtime: ThreeProjectRuntime3D, ref: ThreeNodeRef3D) {
  return resolveThreeNodeRef3D(runtime, ref, 'mesh') as Mesh;
}

export function resolveThreeSkinnedMeshRef3D(runtime: ThreeProjectRuntime3D, ref: ThreeNodeRef3D) {
  return resolveThreeNodeRef3D(runtime, ref, 'skinned_mesh') as SkinnedMesh;
}

export function resolveThreeBoneRef3D(runtime: ThreeProjectRuntime3D, ref: ThreeNodeRef3D) {
  return resolveThreeNodeRef3D(runtime, ref, 'bone') as Bone;
}

export function resolveThreeCameraRef3D(runtime: ThreeProjectRuntime3D, ref: ThreeNodeRef3D) {
  return resolveThreeNodeRef3D(runtime, ref, 'camera') as Camera;
}

/** Resolves by source clip name, with a decimal source index as an explicit fallback. */
export function resolveThreeClipRef3D(
  runtime: ThreeProjectRuntime3D,
  ref: ThreeClipRef3D,
): AnimationClip {
  nonEmpty(ref.instance, 'Three clip instance');
  nonEmpty(ref.clip, 'Three clip key');
  const instance = runtime.instances.get(ref.instance);
  if (!instance) throw new Error(`Three project instance ${ref.instance} does not exist`);
  const named = instance.source.animations.find(clip => clip.name === ref.clip);
  if (named) return named;
  const index = Number(ref.clip);
  if (Number.isInteger(index) && index >= 0 && index < instance.source.animations.length)
    return instance.source.animations[index];
  throw new Error(`Three clip ${ref.instance}/${ref.clip} does not exist`);
}

/** Converts a runtime object back into a serializable project reference when possible. */
export function threeNodeRefFromObject3D(
  runtime: ThreeProjectRuntime3D,
  object: Object3D,
): ThreeNodeRef3D {
  for (const [instanceKey, instance] of runtime.instances) {
    if (object === instance.root) return {instance:instanceKey};
  }
  const instance = object.userData.animweaver?.instance_key;
  const node = object.userData.animweaver?.asset_node_key;
  if (typeof instance !== 'string' || !instance || typeof node !== 'string' || !node)
    throw new Error('Three object does not carry an AnimWeaver instance and source-node identity');
  const resolved = resolveThreeNodeRef3D(runtime, {instance, node});
  if (resolved !== object) throw new Error(`Three object identity ${instance}/${node} is ambiguous`);
  return {instance, node};
}
