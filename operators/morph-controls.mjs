/** Apply the same signed unit control bindings to a native Three mesh. */
export function createMorphControls(mesh, controls) {
  if (!mesh?.isMesh || !mesh.morphTargetDictionary || !mesh.morphTargetInfluences) {
    throw new TypeError('Morph controls require a native mesh with shape targets');
  }
  if (!controls || typeof controls !== 'object' || Array.isArray(controls) || !Object.keys(controls).length) {
    throw new TypeError('Controls must be a nonempty mapping');
  }
  const bindings = [], indices = new Set();
  for (const [name, spec] of Object.entries(controls)) {
    if (!name || name.startsWith('_') || !spec || typeof spec !== 'object' || Array.isArray(spec) ||
        !Object.keys(spec).length || Object.keys(spec).some(key => !['negative', 'positive'].includes(key))) {
      throw new TypeError('Each control requires positive or negative target mappings');
    }
    for (const [direction, targets] of Object.entries(spec)) {
      if (!targets || typeof targets !== 'object' || Array.isArray(targets) || !Object.keys(targets).length) {
        throw new TypeError('Target mappings must be nonempty objects');
      }
      for (const [target, gain] of Object.entries(targets)) {
        const index = mesh.morphTargetDictionary[target];
        if (!Object.hasOwn(mesh.morphTargetDictionary, target) || !Number.isInteger(index) ||
            index < 0 || index >= mesh.morphTargetInfluences.length) {
          throw new Error(`Unknown editable shape target: ${target}`);
        }
        if (!Number.isFinite(gain) || gain <= 0) throw new RangeError('Target gains must be positive and finite');
        bindings.push({name, index, gain, sign: direction === 'negative' ? -1 : 1});
        indices.add(index);
      }
    }
  }
  const names = Object.keys(controls);
  return {
    set(values) {
      if (!values || typeof values !== 'object' || Array.isArray(values) ||
          Object.keys(values).some(name => !names.includes(name))) {
        throw new TypeError('Control state contains unknown names');
      }
      if (Object.values(values).some(value => !Number.isFinite(value) || value < -1 || value > 1)) {
        throw new RangeError('Control values must be finite numbers from -1 to 1');
      }
      const weights = new Map([...indices].map(index => [index, 0]));
      for (const {name, index, gain, sign} of bindings) {
        weights.set(index, weights.get(index) + gain * Math.max(0, sign * (values[name] ?? 0)));
      }
      for (const [index, weight] of weights) mesh.morphTargetInfluences[index] = Math.min(1, weight);
      return mesh;
    },
  };
}
