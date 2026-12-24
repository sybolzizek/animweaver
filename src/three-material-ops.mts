import {
  Material,
  Mesh,
  MeshPhysicalMaterial,
  MeshStandardMaterial,
  NoColorSpace,
  Object3D,
  SRGBColorSpace,
  Texture,
} from 'three';
import type {ThreeProjectRuntime3D} from './three-project-runtime.mjs';
import {resolveThreeNodeRef3D} from './three-refs.mjs';
import type {ThreeNodeRef3D} from './three-refs.mjs';

type MeshMaterial = Material | Material[];

export type ThreeMaterialIsolationOptions3D = {
  instance: string;
  /** Omit to isolate every mesh material in the instance. */
  nodes?: readonly ThreeNodeRef3D[];
  /** Select assembled parts by Blender role, including all material primitives. */
  parts?: readonly string[];
};

function materialList(material: MeshMaterial) {
  return Array.isArray(material) ? material : [material];
}

function collectMeshes(roots: readonly Object3D[]) {
  const meshes = new Set<Mesh>();
  for (const root of roots) root.traverse(object => {
    if ((object as Mesh).isMesh) meshes.add(object as Mesh);
  });
  return [...meshes];
}

function assertInstanceNode(instance: string, object: Object3D) {
  const owner = object.userData.animweaver?.instance_key;
  if (owner !== instance)
    throw new Error(`Three material node belongs to instance ${owner ?? 'unknown'}, not ${instance}`);
}

/**
 * Clones only Material objects for the selected instance. Geometry and textures remain shared
 * with the source glTF, matching Three's native clone semantics without cross-instance edits.
 */
export function isolateThreeInstanceMaterials3D(
  runtime: ThreeProjectRuntime3D,
  options: ThreeMaterialIsolationOptions3D,
) {
  if (!options.instance?.trim()) throw new Error('Three material-isolation instance must not be empty');
  const instance = runtime.instances.get(options.instance);
  if (!instance) throw new Error(`Three project instance ${options.instance} does not exist`);
  if (options.parts?.length && options.nodes?.length)
    throw new Error('Select either parts or nodes to isolate materials');
  const roots = options.parts?.length
    ? options.parts.flatMap(role => {
      const members = instance.parts.get(role);
      if (!members) throw new Error(`Unknown character part ${role}`);
      return members;
    })
    : options.nodes?.length
    ? options.nodes.map(ref => {
      if (ref.instance !== options.instance)
        throw new Error(`Three material node ${ref.instance} leaves instance ${options.instance}`);
      const object = resolveThreeNodeRef3D(runtime, ref);
      assertInstanceNode(options.instance, object);
      return object === instance.root ? instance.asset_root : object;
    })
    : [instance.asset_root];
  const meshes = collectMeshes(roots);
  if (!meshes.length) throw new Error(`Three material isolation for ${options.instance} contains no meshes`);
  const originals = new Map<Mesh, MeshMaterial>();
  const clones = new Map<Material, Material>();
  for (const mesh of meshes) {
    originals.set(mesh, mesh.material);
    const clone = (material: Material) => {
      let result = clones.get(material);
      if (!result) {
        result = material.clone();
        clones.set(material, result);
      }
      return result;
    };
    mesh.material = Array.isArray(mesh.material)
      ? mesh.material.map(clone)
      : clone(mesh.material);
  }
  let disposed = false;
  return {
    instance:options.instance,
    meshes:meshes as readonly Mesh[],
    materials:[...clones.values()] as readonly Material[],
    apply(callback: (material: Material, source: Material) => void) {
      if (disposed) throw new Error('Three material isolation has been disposed');
      for (const [source, material] of clones) callback(material, source);
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      for (const [mesh, material] of originals) mesh.material = material;
      for (const material of clones.values()) material.dispose();
      originals.clear();
      clones.clear();
    },
  };
}

export function inspectThreeMaterialSharing3D(
  runtime: ThreeProjectRuntime3D,
  instanceKey: string,
) {
  const target = runtime.instances.get(instanceKey);
  if (!target) throw new Error(`Three project instance ${instanceKey} does not exist`);
  const owners = new Map<Material, Set<string>>();
  for (const [key, instance] of runtime.instances) instance.asset_root.traverse(object => {
    const mesh = object as Mesh;
    if (!mesh.isMesh) return;
    for (const material of materialList(mesh.material)) {
      const keys = owners.get(material) ?? new Set<string>();
      keys.add(key);
      owners.set(material, keys);
    }
  });
  const materials = new Set<Material>();
  target.asset_root.traverse(object => {
    const mesh = object as Mesh;
    if (mesh.isMesh) materialList(mesh.material).forEach(material => materials.add(material));
  });
  return {
    instance:instanceKey,
    materials:materials.size,
    cross_instance_shared_materials:[...materials]
      .filter(material => (owners.get(material)?.size ?? 0) > 1).length,
  };
}

export type ThreeMaterialBindingIssue3D = {
  object: string;
  material: string;
  slot: string;
  code: 'expected_srgb' | 'expected_data_texture';
  actual: string;
};

function textureIssue(
  issues: ThreeMaterialBindingIssue3D[],
  object: Object3D,
  material: Material,
  slot: string,
  texture: Texture | null | undefined,
  expected: string,
) {
  if (!texture || texture.colorSpace === expected) return;
  issues.push({
    object:object.userData.animweaver?.source_node_key ?? object.name ?? object.uuid,
    material:material.name || material.uuid,
    slot,
    code:expected === SRGBColorSpace ? 'expected_srgb' : 'expected_data_texture',
    actual:texture.colorSpace || NoColorSpace,
  });
}

/** Checks color-vs-data texture bindings without changing imported materials. */
export function inspectThreeMaterialBindings3D(root: Object3D) {
  const issues: ThreeMaterialBindingIssue3D[] = [];
  let materials = 0, textures = 0;
  const visited = new Set<Material>();
  root.traverse(object => {
    const mesh = object as Mesh;
    if (!mesh.isMesh) return;
    for (const material of materialList(mesh.material)) {
      if (visited.has(material)) continue;
      visited.add(material);
      materials++;
      if (!(material instanceof MeshStandardMaterial || material instanceof MeshPhysicalMaterial)) continue;
      const bindings = [
        ['map', material.map, SRGBColorSpace],
        ['emissiveMap', material.emissiveMap, SRGBColorSpace],
        ['normalMap', material.normalMap, NoColorSpace],
        ['roughnessMap', material.roughnessMap, NoColorSpace],
        ['metalnessMap', material.metalnessMap, NoColorSpace],
        ['aoMap', material.aoMap, NoColorSpace],
      ] as const;
      for (const [slot, texture, expected] of bindings) {
        if (texture) textures++;
        textureIssue(issues, object, material, slot, texture, expected);
      }
    }
  });
  return {materials, textures, issues};
}
