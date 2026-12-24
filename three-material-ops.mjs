import { MeshPhysicalMaterial, MeshStandardMaterial, NoColorSpace, SRGBColorSpace, } from 'three';
import { resolveThreeNodeRef3D } from './three-refs.mjs';
function materialList(material) {
    return Array.isArray(material) ? material : [material];
}
function collectMeshes(roots) {
    const meshes = new Set();
    for (const root of roots)
        root.traverse(object => {
            if (object.isMesh)
                meshes.add(object);
        });
    return [...meshes];
}
function assertInstanceNode(instance, object) {
    const owner = object.userData.animweaver?.instance_key;
    if (owner !== instance)
        throw new Error(`Three material node belongs to instance ${owner ?? 'unknown'}, not ${instance}`);
}
/**
 * Clones only Material objects for the selected instance. Geometry and textures remain shared
 * with the source glTF, matching Three's native clone semantics without cross-instance edits.
 */
export function isolateThreeInstanceMaterials3D(runtime, options) {
    if (!options.instance?.trim())
        throw new Error('Three material-isolation instance must not be empty');
    const instance = runtime.instances.get(options.instance);
    if (!instance)
        throw new Error(`Three project instance ${options.instance} does not exist`);
    if (options.parts?.length && options.nodes?.length)
        throw new Error('Select either parts or nodes to isolate materials');
    const roots = options.parts?.length
        ? options.parts.flatMap(role => {
            const members = instance.parts.get(role);
            if (!members)
                throw new Error(`Unknown character part ${role}`);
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
    if (!meshes.length)
        throw new Error(`Three material isolation for ${options.instance} contains no meshes`);
    const originals = new Map();
    const clones = new Map();
    for (const mesh of meshes) {
        originals.set(mesh, mesh.material);
        const clone = (material) => {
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
        instance: options.instance,
        meshes: meshes,
        materials: [...clones.values()],
        apply(callback) {
            if (disposed)
                throw new Error('Three material isolation has been disposed');
            for (const [source, material] of clones)
                callback(material, source);
        },
        dispose() {
            if (disposed)
                return;
            disposed = true;
            for (const [mesh, material] of originals)
                mesh.material = material;
            for (const material of clones.values())
                material.dispose();
            originals.clear();
            clones.clear();
        },
    };
}
export function inspectThreeMaterialSharing3D(runtime, instanceKey) {
    const target = runtime.instances.get(instanceKey);
    if (!target)
        throw new Error(`Three project instance ${instanceKey} does not exist`);
    const owners = new Map();
    for (const [key, instance] of runtime.instances)
        instance.asset_root.traverse(object => {
            const mesh = object;
            if (!mesh.isMesh)
                return;
            for (const material of materialList(mesh.material)) {
                const keys = owners.get(material) ?? new Set();
                keys.add(key);
                owners.set(material, keys);
            }
        });
    const materials = new Set();
    target.asset_root.traverse(object => {
        const mesh = object;
        if (mesh.isMesh)
            materialList(mesh.material).forEach(material => materials.add(material));
    });
    return {
        instance: instanceKey,
        materials: materials.size,
        cross_instance_shared_materials: [...materials]
            .filter(material => (owners.get(material)?.size ?? 0) > 1).length,
    };
}
function textureIssue(issues, object, material, slot, texture, expected) {
    if (!texture || texture.colorSpace === expected)
        return;
    issues.push({
        object: object.userData.animweaver?.source_node_key ?? object.name ?? object.uuid,
        material: material.name || material.uuid,
        slot,
        code: expected === SRGBColorSpace ? 'expected_srgb' : 'expected_data_texture',
        actual: texture.colorSpace || NoColorSpace,
    });
}
/** Checks color-vs-data texture bindings without changing imported materials. */
export function inspectThreeMaterialBindings3D(root) {
    const issues = [];
    let materials = 0, textures = 0;
    const visited = new Set();
    root.traverse(object => {
        const mesh = object;
        if (!mesh.isMesh)
            return;
        for (const material of materialList(mesh.material)) {
            if (visited.has(material))
                continue;
            visited.add(material);
            materials++;
            if (!(material instanceof MeshStandardMaterial || material instanceof MeshPhysicalMaterial))
                continue;
            const bindings = [
                ['map', material.map, SRGBColorSpace],
                ['emissiveMap', material.emissiveMap, SRGBColorSpace],
                ['normalMap', material.normalMap, NoColorSpace],
                ['roughnessMap', material.roughnessMap, NoColorSpace],
                ['metalnessMap', material.metalnessMap, NoColorSpace],
                ['aoMap', material.aoMap, NoColorSpace],
            ];
            for (const [slot, texture, expected] of bindings) {
                if (texture)
                    textures++;
                textureIssue(issues, object, material, slot, texture, expected);
            }
        }
    });
    return { materials, textures, issues };
}
