import {
  AnimationAction,
  AnimationClip,
  AnimationMixer,
  Camera,
  LoopOnce,
  LoopPingPong,
  LoopRepeat,
  Material,
  Matrix3,
  Mesh,
  Object3D,
  Raycaster,
  Scene,
  Texture,
  Vector2,
} from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import type {GLTF} from 'three/addons/loaders/GLTFLoader.js';
import {
  MeshBVH,
  ObjectBVH,
  SkinnedMeshBVH,
} from 'three-mesh-bvh';
import type {GeometryBVH} from 'three-mesh-bvh';
import {MeshoptDecoder} from 'meshoptimizer';

export type ThreeNodeAssociation3D = Readonly<Record<string, number>>;

export type ThreeNode3D = {
  key: string;
  object_id: number;
  object: Object3D;
  association: ThreeNodeAssociation3D | null;
};

export type ThreeAsset3D = {
  gltf: GLTF | null;
  root: Object3D;
  animations: readonly AnimationClip[];
  cameras: readonly Camera[];
  nodes: readonly ThreeNode3D[];
  node_by_key: ReadonlyMap<string, ThreeNode3D>;
  node_by_object: ReadonlyMap<Object3D, ThreeNode3D>;
};

export type ParseThreeGltfOptions3D = {
  path?: string;
  loader?: GLTFLoader;
};

export type IndexThreeObjectOptions3D = {
  gltf?: GLTF | null;
  animations?: readonly AnimationClip[];
  cameras?: readonly Camera[];
  associations?: ReadonlyMap<Object3D, ThreeNodeAssociation3D>;
  key_prefix?: string;
  object_id_start?: number;
  preserve_source_keys?: boolean;
};

export type ThreeRayHit3D = {
  distance: number;
  point: readonly [number, number, number];
  normal: readonly [number, number, number] | null;
  uv: readonly [number, number] | null;
  barycentric: readonly [number, number, number] | null;
  face_index: number | null;
  material_index: number | null;
  object_id: number;
  node_key: string;
  object: Object3D;
};

export type ThreeAnimationPlayOptions3D = {
  weight?: number;
  time_scale?: number;
  loop?: 'once' | 'repeat' | 'pingpong';
  repetitions?: number;
  clamp_when_finished?: boolean;
  start_time?: number;
};

export type ThreeRuntimeOptions3D = {
  scene?: Scene;
  play_all_animations?: boolean;
  dispose_asset?: boolean;
};

type IndexedMesh3D = {
  mesh: Mesh;
  bvh: GeometryBVH;
  dynamic: boolean;
  original_raycast: Mesh['raycast'];
};

type DeformingMesh3D = Mesh & {
  isSkinnedMesh?: boolean;
  skeleton?: {update(): void};
};

function bytesToArrayBuffer(bytes: Uint8Array): ArrayBuffer {
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
}

function associationKey(association: ThreeNodeAssociation3D | null) {
  if (!association) return null;
  return Object.entries(association)
    .sort(([left], [right]) => left.localeCompare(right))
    .map(([kind, index]) => `${kind}:${index}`)
    .join('/');
}

function pathSegment(object: Object3D, index: number) {
  const name = object.name.trim() || object.type || 'Object3D';
  return `${encodeURIComponent(name)}[${index}]`;
}

/**
 * Builds stable semantic identities around the Object3D tree produced by GLTFLoader.
 * Geometry, materials, bones, cameras and animation tracks stay owned by Three.js.
 */
export function indexThreeObject3D(
  root: Object3D,
  options: IndexThreeObjectOptions3D = {},
): ThreeAsset3D {
  const associations = options.associations ?? new Map<Object3D, ThreeNodeAssociation3D>();
  const nodes: ThreeNode3D[] = [];
  const keyCounts = new Map<string, number>();
  const prefix = options.key_prefix ? `${options.key_prefix}/` : '';
  const firstObjectId = options.object_id_start ?? 1;

  function visit(object: Object3D, path: string) {
    const association = associations.get(object) ?? null;
    const sourceKey = options.preserve_source_keys
      ? object.userData.animweaver?.source_node_key ?? object.userData.animweaver?.node_key
      : null;
    const unprefixed = sourceKey ?? associationKey(association) ?? `path:${path}`;
    const base = `${prefix}${unprefixed}`;
    const count = keyCounts.get(base) ?? 0;
    keyCounts.set(base, count + 1);
    const key = count ? `${base}#${count}` : base;
    const node: ThreeNode3D = {
      key,
      object_id:firstObjectId + nodes.length,
      object,
      association,
    };
    nodes.push(node);
    object.userData.animweaver = {
      ...(object.userData.animweaver ?? {}),
      source_node_key:sourceKey ?? unprefixed,
      node_key:key,
      object_id:node.object_id,
    };
    object.children.forEach((child, index) => visit(child, `${path}/${pathSegment(child, index)}`));
  }

  visit(root, pathSegment(root, 0));
  return {
    gltf:options.gltf ?? null,
    root,
    animations:[...(options.animations ?? [])],
    cameras:[...(options.cameras ?? [])],
    nodes,
    node_by_key:new Map(nodes.map(node => [node.key, node])),
    node_by_object:new Map(nodes.map(node => [node.object, node])),
  };
}

export function indexThreeGltf3D(gltf: GLTF): ThreeAsset3D {
  const associations = (gltf.parser as unknown as {
    associations?: Map<Object3D, ThreeNodeAssociation3D>;
  }).associations ?? new Map<Object3D, ThreeNodeAssociation3D>();
  return indexThreeObject3D(gltf.scene, {
    gltf,
    animations:gltf.animations,
    cameras:gltf.cameras,
    associations,
  });
}

/** Parses GLB or glTF bytes without converting the resulting scene into a second geometry model. */
export async function parseThreeGltf3D(
  bytes: Uint8Array,
  options: ParseThreeGltfOptions3D = {},
) {
  if (!(bytes instanceof Uint8Array) || bytes.byteLength < 1)
    throw new Error('Three glTF input must be a non-empty Uint8Array');
  await MeshoptDecoder.ready;
  const loader = options.loader ?? new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
  const gltf = await loader.parseAsync(bytesToArrayBuffer(bytes), options.path ?? '');
  return indexThreeGltf3D(gltf);
}

function createMeshIndex(mesh: Mesh): IndexedMesh3D {
  const deforming = mesh as DeformingMesh3D;
  const dynamic = Boolean(
    deforming.isSkinnedMesh ||
    mesh.morphTargetInfluences?.length,
  );
  if (deforming.isSkinnedMesh) deforming.skeleton?.update();
  const bvh = dynamic
    ? new SkinnedMeshBVH(mesh as never, {indirect:true})
    : new MeshBVH(mesh.geometry, {indirect:true});
  const original = mesh.raycast;
  mesh.raycast = function raycastWithAnimWeaverBvh(raycaster, intersects) {
    for (let object: Object3D | null = this; object; object = object.parent) {
      if (!object.visible) return;
    }
    bvh.raycastObject3D(this, raycaster, intersects);
  };
  return {mesh, bvh, dynamic, original_raycast:original};
}

/**
 * Thin query adapter over three-mesh-bvh. The Object3D tree and BufferGeometry remain
 * the source of truth; this object only owns acceleration structures and patched raycast hooks.
 */
export function createThreeSpatialIndex3D(asset: ThreeAsset3D) {
  asset.root.updateMatrixWorld(true);
  const meshes: IndexedMesh3D[] = [];
  asset.root.traverse(object => {
    if ((object as Mesh).isMesh) meshes.push(createMeshIndex(object as Mesh));
  });
  const world = new ObjectBVH(asset.root, {precise:false, includeInstances:true});
  const normalMatrix = new Matrix3();

  function refit() {
    asset.root.updateMatrixWorld(true);
    for (const entry of meshes) if (entry.dynamic) {
      const deforming = entry.mesh as DeformingMesh3D;
      if (deforming.isSkinnedMesh) deforming.skeleton?.update();
      entry.bvh.refit();
    }
    world.refit();
  }

  function raycast(raycaster: Raycaster, firstHitOnly = false): readonly ThreeRayHit3D[] {
    (raycaster as Raycaster & {firstHitOnly?: boolean}).firstHitOnly = firstHitOnly;
    const intersections = world.raycast(raycaster);
    intersections.sort((left, right) => left.distance - right.distance);
    return intersections.map(intersection => {
      const node = asset.node_by_object.get(intersection.object);
      if (!node) throw new Error('Three BVH returned an object outside the indexed asset');
      const localNormal = intersection.normal ?? intersection.face?.normal ?? null;
      const normal = localNormal
        ? localNormal.clone().applyNormalMatrix(normalMatrix.getNormalMatrix(intersection.object.matrixWorld)).normalize()
        : null;
      const materialIndex = intersection.face?.materialIndex;
      return {
        distance:intersection.distance,
        point:intersection.point.toArray() as [number, number, number],
        normal:normal ? normal.toArray() as [number, number, number] : null,
        uv:intersection.uv ? intersection.uv.toArray() as [number, number] : null,
        barycentric:intersection.barycoord
          ? intersection.barycoord.toArray() as [number, number, number]
          : null,
        face_index:intersection.faceIndex ?? null,
        material_index:materialIndex ?? null,
        object_id:node.object_id,
        node_key:node.key,
        object:intersection.object,
      };
    });
  }

  function raycastFromCamera(
    ndc: readonly [number, number],
    camera: Camera,
    firstHitOnly = true,
  ) {
    const raycaster = new Raycaster();
    raycaster.setFromCamera(new Vector2(ndc[0], ndc[1]), camera);
    return raycast(raycaster, firstHitOnly);
  }

  function dispose() {
    for (const entry of meshes) entry.mesh.raycast = entry.original_raycast;
    meshes.length = 0;
  }

  return {
    world,
    meshes,
    refit,
    raycast,
    raycastFromCamera,
    dispose,
  };
}

export function resolveAssetClip3D(asset: ThreeAsset3D, key: string | number) {
  if (typeof key === 'string') {
    const byName = asset.animations.find(clip => clip.name === key);
    if (byName) return byName;
  }
  const index = Number(key);
  if (Number.isInteger(index) && index >= 0 && index < asset.animations.length)
    return asset.animations[index];
  throw new Error(`Three animation clip ${key} does not exist`);
}

function configureAction(action: AnimationAction, options: ThreeAnimationPlayOptions3D) {
  const weight = options.weight ?? 1;
  const timeScale = options.time_scale ?? 1;
  if (!Number.isFinite(weight) || weight < 0) throw new Error('Animation weight must be non-negative');
  if (!Number.isFinite(timeScale)) throw new Error('Animation time scale must be finite');
  action.enabled = true;
  action.setEffectiveWeight(weight);
  action.setEffectiveTimeScale(timeScale);
  action.clampWhenFinished = options.clamp_when_finished ?? options.loop === 'once';
  if (options.start_time != null) {
    if (!Number.isFinite(options.start_time)) throw new Error('Animation start time must be finite');
    action.startAt(options.start_time);
  }
  const repetitions = options.repetitions ?? Infinity;
  if (options.loop === 'once') action.setLoop(LoopOnce, 1);
  else if (options.loop === 'pingpong') action.setLoop(LoopPingPong, repetitions);
  else action.setLoop(LoopRepeat, repetitions);
  return action;
}

/**
 * Creates a caller-owned Three scene runtime. AnimationMixer writes directly to the imported
 * Object3D tree, after which the BVH adapter refits against the same posed objects.
 */
export function createThreeRuntime3D(
  asset: ThreeAsset3D,
  options: ThreeRuntimeOptions3D = {},
) {
  const scene = options.scene ?? new Scene();
  if (asset.root.parent && asset.root.parent !== scene)
    throw new Error('Three asset root already belongs to another parent');
  if (asset.root.parent !== scene) scene.add(asset.root);
  const mixer = new AnimationMixer(asset.root);
  const actions = new Map<string, AnimationAction>();
  const starts = new Map<string, number>();
  const spatial = createThreeSpatialIndex3D(asset);
  let disposed = false;

  function assertOpen() {
    if (disposed) throw new Error('Three runtime has been disposed');
  }

  function play(key: string, playOptions: ThreeAnimationPlayOptions3D = {}) {
    assertOpen();
    const clip = resolveAssetClip3D(asset, key);
    const action = configureAction(mixer.clipAction(clip), playOptions);
    action.play();
    actions.set(key, action);
    starts.set(key, playOptions.start_time ?? 0);
    return action;
  }

  function stop(key: string) {
    assertOpen();
    actions.get(key)?.stop();
    actions.delete(key);
    starts.delete(key);
  }

  function sample(time: number) {
    assertOpen();
    if (!Number.isFinite(time)) throw new Error('Three runtime sample time must be finite');
    for (const [key, action] of actions) {
      action.stop();
      action.play();
      if (starts.get(key)) action.startAt(starts.get(key)!);
    }
    mixer.setTime(time);
    spatial.refit();
  }

  function update(deltaTime: number) {
    assertOpen();
    if (!Number.isFinite(deltaTime)) throw new Error('Three runtime delta time must be finite');
    mixer.update(deltaTime);
    spatial.refit();
  }

  if (options.play_all_animations)
    asset.animations.forEach((clip, index) => play(clip.name || String(index)));

  function dispose() {
    if (disposed) return;
    disposed = true;
    spatial.dispose();
    mixer.stopAllAction();
    mixer.uncacheRoot(asset.root);
    asset.root.removeFromParent();
    if (options.dispose_asset) disposeThreeAsset3D(asset);
  }

  return {
    asset,
    scene,
    mixer,
    actions,
    spatial,
    play,
    stop,
    sample,
    update,
    dispose,
  };
}

function materialTextures(material: Material) {
  const textures: Texture[] = [];
  for (const value of Object.values(material))
    if (value && typeof value === 'object' && (value as Texture).isTexture)
      textures.push(value as Texture);
  return textures;
}

/** Releases resources owned by a parsed GLTF asset exactly once. */
export function disposeThreeAsset3D(asset: ThreeAsset3D) {
  const geometries = new Set<Mesh['geometry']>();
  const materials = new Set<Material>();
  const textures = new Set<Texture>();
  asset.root.traverse(object => {
    if (!(object as Mesh).isMesh) return;
    const mesh = object as Mesh;
    geometries.add(mesh.geometry);
    const values = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
    for (const material of values) {
      if (!material) continue;
      materials.add(material);
      materialTextures(material).forEach(texture => textures.add(texture));
    }
  });
  textures.forEach(texture => texture.dispose());
  materials.forEach(material => material.dispose());
  geometries.forEach(geometry => geometry.dispose());
}

export function threeRuntimeDiagnostics3D(asset: ThreeAsset3D) {
  let meshes = 0, skinnedMeshes = 0, vertices = 0, triangles = 0;
  asset.root.traverse(object => {
    if (!(object as Mesh).isMesh) return;
    const mesh = object as Mesh & {isSkinnedMesh?: boolean};
    meshes++;
    if (mesh.isSkinnedMesh) skinnedMeshes++;
    const position = mesh.geometry.getAttribute('position');
    vertices += position?.count ?? 0;
    triangles += mesh.geometry.index
      ? Math.floor(mesh.geometry.index.count / 3)
      : Math.floor((position?.count ?? 0) / 3);
  });
  return {
    nodes:asset.nodes.length,
    meshes,
    skinned_meshes:skinnedMeshes,
    vertices,
    triangles,
    animations:asset.animations.length,
    cameras:asset.cameras.length,
  };
}

