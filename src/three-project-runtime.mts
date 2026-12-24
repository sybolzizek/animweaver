import {createThreeMotionSequence3D} from './three-motion.mjs';
import {
  AnimationAction,
  type AnimationClip,
  AnimationMixer,
  Camera,
  Group,
  Object3D,
} from 'three';
import {clone as cloneSkeleton} from 'three/addons/utils/SkeletonUtils.js';
import type {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {
  assertProject3D,
} from './project-3d.mjs';
import type {
  Project3D,
  ProjectAsset3D,
  ProjectInstance3D,
  ProjectShot3D,
} from './project-3d.mjs';
import {
  resolveAssetClip3D,
  createThreeSpatialIndex3D,
  disposeThreeAsset3D,
  indexThreeObject3D,
  parseThreeGltf3D,
} from './three-runtime.mjs';
import type {ThreeAsset3D} from './three-runtime.mjs';

export type ThreeProjectSource3D = {
  read(asset: ProjectAsset3D): Promise<Uint8Array> | Uint8Array;
  loader?(asset: ProjectAsset3D): GLTFLoader | undefined;
};

export type OpenThreeProjectOptions3D = {
  dispose_assets?: boolean;
};

export type ThreeProjectInstance3D = {
  declaration: ProjectInstance3D;
  source: ThreeAsset3D;
  asset_root: Object3D;
  root: Object3D;
  mixer: AnimationMixer;
  parts: ReadonlyMap<string, readonly Object3D[]>;
  source_node(nodeKey: string): Object3D | null;
  bind_track(name: string): string;
};

/** GLTFLoader targets unnamed nodes by UUID. Only copy clips with changed bindings. */
export function bindThreeInstanceClip3D(instance: ThreeProjectInstance3D, clip: AnimationClip) {
  let bound = clip;
  clip.tracks.forEach((track, index) => {
    const name = instance.bind_track(track.name);
    if (name === track.name) return;
    if (bound === clip) bound = clip.clone();
    bound.tracks[index].name = name;
  });
  return bound;
}

/** Browser handoff of the edited asset, excluding the studio and other instances.
 * Native clips use asset-local bindings. Pass baked clips for authored motion. */
export async function exportThreeInstanceGLB3D(
  instance: ThreeProjectInstance3D,
  clips: readonly AnimationClip[] = instance.source.animations,
): Promise<ArrayBuffer> {
  const {GLTFExporter} = await import('three/addons/exporters/GLTFExporter.js');
  const result = await new GLTFExporter().parseAsync(instance.asset_root, {
    binary:true, onlyVisible:false, animations:clips.map(clip => bindThreeInstanceClip3D(instance, clip)),
  });
  if (!(result instanceof ArrayBuffer)) throw new Error('Expected binary glTF');
  return result;
}

function byteHex(bytes: Uint8Array) {
  return Array.from(bytes, byte => byte.toString(16).padStart(2, '0')).join('');
}

async function sha256(bytes: Uint8Array) {
  const copy = Uint8Array.from(bytes);
  return byteHex(new Uint8Array(await crypto.subtle.digest('SHA-256', copy)));
}

function applyTransform(object: Object3D, declaration: ProjectInstance3D) {
  const transform = declaration.transform;
  if (transform?.position) object.position.fromArray(transform.position);
  if (transform?.quaternion) object.quaternion.fromArray(transform.quaternion).normalize();
  if (transform?.scale) object.scale.fromArray(transform.scale);
  object.visible = declaration.visible ?? true;
}

function markInstance(root: Object3D, instanceKey: string, asset: ThreeAsset3D) {
  const uuids = new Map<string, string>();
  root.traverse(object => {
    const source = asset.node_by_key.get(object.userData.animweaver?.node_key);
    if (source && !source.object.name) uuids.set(source.object.uuid, object.uuid);
    const sourceKey = object.userData.animweaver?.source_node_key ?? object.userData.animweaver?.node_key;
    object.userData.animweaver = {
      ...(object.userData.animweaver ?? {}),
      asset_node_key:sourceKey ?? null,
      instance_key:instanceKey,
      source_node_key:`instance:${encodeURIComponent(instanceKey)}/${sourceKey ?? object.uuid}`,
    };
  });
  return (name: string) => {
    const dot = name.indexOf('.');
    const uuid = uuids.get(name.slice(0, dot));
    return uuid ? uuid + name.slice(dot) : name;
  };
}

function sourceNode(root: Object3D, nodeKey: string) {
  let match: Object3D | null = null;
  root.traverse(object => {
    if (!match && object.userData.animweaver?.asset_node_key === nodeKey) match = object;
  });
  return match;
}

/** Opens a Project3D without translating glTF resources into an AnimWeaver geometry model. */
export async function openThreeProject3D(
  project: Project3D,
  source: ThreeProjectSource3D,
  options: OpenThreeProjectOptions3D = {},
) {
  assertProject3D(project);
  const assets = new Map<string, ThreeAsset3D>();
  for (const declaration of project.assets) {
    const bytes = await source.read(declaration);
    const digest = await sha256(bytes);
    if (digest !== declaration.sha256)
      throw new Error(`Project asset ${declaration.key} sha256 does not match ${declaration.uri}`);
    let parsed = await parseThreeGltf3D(bytes, {
      path:declaration.base_uri ?? '',
      loader:source.loader?.(declaration),
    });
    if (declaration.scene != null) {
      const scene = parsed.gltf?.scenes[declaration.scene];
      if (!scene) throw new Error(`Project asset ${declaration.key} has no scene ${declaration.scene}`);
      parsed = indexThreeObject3D(scene, {
        gltf:parsed.gltf,
        animations:parsed.animations,
        cameras:parsed.cameras,
        associations:parsed.gltf?.parser.associations as unknown as
          ReadonlyMap<Object3D, Readonly<Record<string, number>>>,
      });
    }
    assets.set(declaration.key, parsed);
  }

  const projectRoot = new Group();
  projectRoot.name = project.key;
  const instances = new Map<string, ThreeProjectInstance3D>();
  for (const declaration of project.instances) {
    const asset = assets.get(declaration.asset)!;
    const assetRoot = cloneSkeleton(asset.root);
    const bindTrack = markInstance(assetRoot, declaration.key, asset);
    const root = new Group();
    root.name = declaration.key;
    root.userData.animweaver = {instance_key:declaration.key, asset_node_key:null};
    root.add(assetRoot);
    applyTransform(root, declaration);
    // Blender extras live on the parent when glTF splits a multi-material mesh.
    const parts = new Map<string, Object3D[]>();
    assetRoot.traverse(object => {
      const role = object.userData.aw_part;
      if (typeof role !== 'string' || !role) return;
      if (!parts.has(role)) parts.set(role, []);
      parts.get(role)!.push(object);
    });
    const instance: ThreeProjectInstance3D = {
      parts,
      declaration,
      source:asset,
      asset_root:assetRoot,
      root,
      mixer:new AnimationMixer(assetRoot),
      source_node:key => sourceNode(assetRoot, key),
      bind_track:bindTrack,
    };
    instances.set(declaration.key, instance);
  }

  for (const instance of instances.values()) {
    const parent = instance.declaration.parent
      ? instances.get(instance.declaration.parent)!.root
      : projectRoot;
    parent.add(instance.root);
  }
  projectRoot.updateMatrixWorld(true);

  const combined = indexThreeObject3D(projectRoot, {
    key_prefix:project.key,
    preserve_source_keys:true,
  });
  const spatial = createThreeSpatialIndex3D(combined);
  const activeActions = new Map<string, AnimationAction>();
  const motionSequences: ReturnType<typeof createThreeMotionSequence3D>[] = [];
  let activeShot: ProjectShot3D | null = null;
  let disposed = false;

  function assertOpen() {
    if (disposed) throw new Error('Three project runtime has been disposed');
  }

  function stopActions() {
    for (const sequence of motionSequences) sequence.dispose();
    motionSequences.length = 0;
    activeActions.clear();
    for (const instance of instances.values()) instance.mixer.stopAllAction();
  }

  function selectShot(key: string) {
    assertOpen();
    const shot = project.shots.find(item => item.key === key);
    if (!shot) throw new Error(`Project shot ${key} does not exist`);
    stopActions();
    const visible = shot.visible_instances ? new Set(shot.visible_instances) : null;
    for (const [instanceKey, instance] of instances)
      instance.root.visible = (instance.declaration.visible ?? true) && (!visible || visible.has(instanceKey));
    try {
      for (const instance of instances.values()) {
        const segments = (shot.clips ?? []).filter(c => c.instance === instance.declaration.key)
          .map(c => ({...c, tracks:c.tracks?.map(instance.bind_track),
            clip:bindThreeInstanceClip3D(instance, resolveAssetClip3D(instance.source, c.clip))}));
        const sequence = createThreeMotionSequence3D(instance.asset_root, segments, {mixer:instance.mixer});
        motionSequences.push(sequence);
        for (const [key, action] of sequence.actions) activeActions.set(key, action);
      }
    } catch (error) {stopActions(); activeShot = null; throw error;}
    activeShot = shot;
    spatial.refit();
    return shot;
  }

  function sample(time: number) {
    assertOpen();
    if (!activeShot) throw new Error('Select a project shot before sampling');
    if (!Number.isFinite(time) || time < 0 || time > activeShot.duration)
      throw new Error(`Project shot ${activeShot.key} sample time leaves its duration`);
    for (const sequence of motionSequences) sequence.sample(time);
    spatial.refit();
    return {shot:activeShot, time, frame:Math.round(time * activeShot.fps)};
  }

  function camera() {
    assertOpen();
    if (!activeShot?.camera) return null;
    const instance = instances.get(activeShot.camera.instance)!;
    const object = instance.source_node(activeShot.camera.node);
    if (!object || !(object as Camera).isCamera)
      throw new Error(`Project shot ${activeShot.key} camera node ${activeShot.camera.node} is not a camera`);
    return object as Camera;
  }

  function dispose() {
    if (disposed) return;
    disposed = true;
    stopActions();
    spatial.dispose();
    for (const instance of instances.values()) instance.mixer.uncacheRoot(instance.asset_root);
    projectRoot.clear();
    if (options.dispose_assets ?? true)
      for (const asset of assets.values()) disposeThreeAsset3D(asset);
    assets.clear();
    instances.clear();
  }

  return {
    project,
    root:projectRoot,
    combined,
    assets,
    instances,
    spatial,
    active_actions:activeActions,
    selectShot,
    sample,
    camera,
    dispose,
  };
}

export type ThreeProjectRuntime3D = Awaited<ReturnType<typeof openThreeProject3D>>;

