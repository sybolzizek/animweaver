function nonEmpty(value, label) {
    if (typeof value !== 'string' || !value.trim())
        throw new Error(`${label} must not be empty`);
}
function assertKind(object, kind, ref) {
    const matches = kind === 'object' ||
        (kind === 'mesh' && Boolean(object.isMesh)) ||
        (kind === 'skinned_mesh' && Boolean(object.isSkinnedMesh)) ||
        (kind === 'camera' && Boolean(object.isCamera)) ||
        (kind === 'bone' && Boolean(object.isBone)) ||
        (kind === 'light' && Boolean(object.isLight));
    if (!matches)
        throw new Error(`Three node ${ref.instance}/${ref.node ?? '$instance'} is not a ${kind}`);
}
/** Resolves a stable project reference to the original Three object in that instance. */
export function resolveThreeNodeRef3D(runtime, ref, kind = 'object') {
    nonEmpty(ref.instance, 'Three node instance');
    const instance = runtime.instances.get(ref.instance);
    if (!instance)
        throw new Error(`Three project instance ${ref.instance} does not exist`);
    const object = ref.node == null ? instance.root : instance.source_node(ref.node);
    if (!object)
        throw new Error(`Three node ${ref.instance}/${ref.node} does not exist`);
    assertKind(object, kind, ref);
    return object;
}
export function resolveThreeMeshRef3D(runtime, ref) {
    return resolveThreeNodeRef3D(runtime, ref, 'mesh');
}
export function resolveThreeSkinnedMeshRef3D(runtime, ref) {
    return resolveThreeNodeRef3D(runtime, ref, 'skinned_mesh');
}
export function resolveThreeBoneRef3D(runtime, ref) {
    return resolveThreeNodeRef3D(runtime, ref, 'bone');
}
export function resolveThreeCameraRef3D(runtime, ref) {
    return resolveThreeNodeRef3D(runtime, ref, 'camera');
}
/** Resolves by source clip name, with a decimal source index as an explicit fallback. */
export function resolveThreeClipRef3D(runtime, ref) {
    nonEmpty(ref.instance, 'Three clip instance');
    nonEmpty(ref.clip, 'Three clip key');
    const instance = runtime.instances.get(ref.instance);
    if (!instance)
        throw new Error(`Three project instance ${ref.instance} does not exist`);
    const named = instance.source.animations.find(clip => clip.name === ref.clip);
    if (named)
        return named;
    const index = Number(ref.clip);
    if (Number.isInteger(index) && index >= 0 && index < instance.source.animations.length)
        return instance.source.animations[index];
    throw new Error(`Three clip ${ref.instance}/${ref.clip} does not exist`);
}
/** Converts a runtime object back into a serializable project reference when possible. */
export function threeNodeRefFromObject3D(runtime, object) {
    for (const [instanceKey, instance] of runtime.instances) {
        if (object === instance.root)
            return { instance: instanceKey };
    }
    const instance = object.userData.animweaver?.instance_key;
    const node = object.userData.animweaver?.asset_node_key;
    if (typeof instance !== 'string' || !instance || typeof node !== 'string' || !node)
        throw new Error('Three object does not carry an AnimWeaver instance and source-node identity');
    const resolved = resolveThreeNodeRef3D(runtime, { instance, node });
    if (resolved !== object)
        throw new Error(`Three object identity ${instance}/${node} is ambiguous`);
    return { instance, node };
}
