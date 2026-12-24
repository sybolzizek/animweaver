export const PROJECT_3D_FORMAT = 'animweaver.project-3d' as const;
export const PROJECT_3D_VERSION = 2 as const;

export type Vec3Data3D = readonly [number, number, number];
export type QuaternionData3D = readonly [number, number, number, number];

export type TransformData3D = {
  position?: Vec3Data3D;
  quaternion?: QuaternionData3D;
  scale?: Vec3Data3D;
};

export type ProjectAsset3D = {
  key: string;
  uri: string;
  sha256: string;
  base_uri?: string;
  scene?: number;
};

export type ProjectInstance3D = {
  key: string;
  asset: string;
  parent?: string | null;
  transform?: TransformData3D;
  visible?: boolean;
};

export type MotionCurve3D = readonly (readonly [number, number])[];
export type MotionEditing3D = {
  start_time?: number;
  end_time?: number;
  source_range?: readonly [number, number];
  time_map?: MotionCurve3D;
  weight_curve?: MotionCurve3D;
  time_interpolation?: 'linear' | 'monotone';
  weight_interpolation?: 'linear' | 'monotone';
  tracks?: readonly string[];
  blend_mode?: 'normal' | 'additive';
  reference_time?: number;
};

export type ProjectShotClip3D = MotionEditing3D & {
  key: string;
  instance: string;
  /** Strings select by name first. A number always selects the source index. */
  clip: string | number;
  weight?: number;
  time_scale?: number;
  loop?: 'once' | 'repeat' | 'pingpong';
  repetitions?: number;
  clamp_when_finished?: boolean;
};

export type ProjectShotCamera3D = {
  instance: string;
  node: string;
};

export type ProjectShot3D = {
  key: string;
  duration: number;
  fps: number;
  camera?: ProjectShotCamera3D | null;
  clips?: readonly ProjectShotClip3D[];
  visible_instances?: readonly string[];
};

export type Project3D = {
  format: typeof PROJECT_3D_FORMAT;
  version: typeof PROJECT_3D_VERSION;
  key: string;
  revision: number;
  assets: readonly ProjectAsset3D[];
  instances: readonly ProjectInstance3D[];
  shots: readonly ProjectShot3D[];
  metadata?: Readonly<Record<string, unknown>>;
};

function nonEmpty(value: unknown, label: string): asserts value is string {
  if (typeof value !== 'string' || !value.trim()) throw new Error(`${label} must not be empty`);
}

function finite(value: unknown, label: string): asserts value is number {
  if (typeof value !== 'number' || !Number.isFinite(value)) throw new Error(`${label} must be finite`);
}

function vector(value: unknown, length: number, label: string) {
  if (!Array.isArray(value) || value.length !== length)
    throw new Error(`${label} must contain ${length} values`);
  value.forEach((component, index) => finite(component, `${label}[${index}]`));
}

function uniqueByKey<T extends {key: string}>(values: readonly T[], label: string) {
  if (!Array.isArray(values)) throw new Error(`${label} must be an array`);
  const result = new Map<string, T>();
  values.forEach((value, index) => {
    nonEmpty(value?.key, `${label} ${index} key`);
    if (result.has(value.key)) throw new Error(`${label} duplicates ${value.key}`);
    result.set(value.key, value);
  });
  return result;
}

function assertTransform(transform: TransformData3D | undefined, label: string) {
  if (!transform) return;
  if (typeof transform !== 'object' || Array.isArray(transform))
    throw new Error(`${label} must be an object`);
  if (transform.position) vector(transform.position, 3, `${label} position`);
  if (transform.quaternion) {
    vector(transform.quaternion, 4, `${label} quaternion`);
    if (Math.hypot(...transform.quaternion) < 1e-12)
      throw new Error(`${label} quaternion must not be zero`);
  }
  if (transform.scale) {
    vector(transform.scale, 3, `${label} scale`);
    if (transform.scale.some(component => Math.abs(component) < 1e-12))
      throw new Error(`${label} scale must not contain zero`);
  }
}

function assertJson(value: unknown, label: string, seen = new Set<object>()) {
  if (value === null || typeof value === 'string' || typeof value === 'boolean') return;
  if (typeof value === 'number') return finite(value, label);
  if (typeof value !== 'object') throw new Error(`${label} must contain JSON values only`);
  if (seen.has(value)) throw new Error(`${label} contains a cycle`);
  seen.add(value);
  if (Array.isArray(value)) value.forEach((item, index) => assertJson(item, `${label}[${index}]`, seen));
  else {
    const prototype = Object.getPrototypeOf(value);
    if (prototype !== Object.prototype && prototype !== null)
      throw new Error(`${label} must contain plain JSON objects only`);
    Object.entries(value).forEach(([key, item]) => assertJson(item, `${label}.${key}`, seen));
  }
  seen.delete(value);
}

export function assertMotionEditing3D(value: MotionEditing3D, label = 'Motion segment') {
  for (const [key, curve] of [['time_interpolation', 'time_map'], ['weight_interpolation', 'weight_curve']] as const) {
    if (value[key] != null && (!['linear', 'monotone'].includes(value[key]!) || value[curve] == null))
      throw new Error(`${label} ${key} needs a corresponding curve and a valid interpolation`);
  }
  for (const key of ['start_time', 'end_time', 'reference_time'] as const) {
    const v = value[key];
    if (v != null && (!Number.isFinite(v) || v < 0)) throw new Error(`${label} ${key} must be non-negative`);
  }
  if (value.end_time != null && value.end_time <= (value.start_time ?? 0)) throw new Error(`${label} end_time must follow start_time`);
  if (value.source_range != null) {
    vector(value.source_range, 2, `${label} source_range`);
    if (value.source_range[0] < 0 || value.source_range[1] <= value.source_range[0]) throw new Error(`${label} source_range must increase`);
  }
  for (const key of ['time_map', 'weight_curve'] as const) {
    const curve = value[key];
    if (curve == null) continue;
    if (!Array.isArray(curve) || curve.length < 2) throw new Error(`${label} ${key} needs at least two points`);
    curve.forEach((point, i) => {
      vector(point, 2, `${label} ${key}[${i}]`);
      if (point[0] < 0 || point[1] < 0 || (i > 0 && point[0] <= curve[i - 1][0])) throw new Error(`${label} ${key} times must increase and values be non-negative`);
    });
    if (curve[0][0] !== 0) throw new Error(`${label} ${key} must start at local time zero`);
  }
  if (value.tracks != null && (!Array.isArray(value.tracks) || !value.tracks.length || new Set(value.tracks).size !== value.tracks.length || value.tracks.some(t => typeof t !== 'string' || !t.trim()))) throw new Error(`${label} tracks must be unique nonempty native track names`);
  if (value.blend_mode != null && !['normal', 'additive'].includes(value.blend_mode)) throw new Error(`${label} blend_mode is invalid`);
  if (value.reference_time != null && value.blend_mode !== 'additive') throw new Error(`${label} reference_time requires additive mode`);
}

/** Validates project-level references only. Geometry and animation semantics stay with glTF. */
export function assertProject3D(project: Project3D) {
  if (!project || typeof project !== 'object') throw new Error('Project3D must be an object');
  if (project.format !== PROJECT_3D_FORMAT || project.version !== PROJECT_3D_VERSION)
    throw new Error(`Project3D must use ${PROJECT_3D_FORMAT} version ${PROJECT_3D_VERSION}`);
  nonEmpty(project.key, 'Project3D key');
  if (!Number.isInteger(project.revision) || project.revision < 1)
    throw new Error('Project3D revision must be a positive integer');
  const assets = uniqueByKey(project.assets, 'Project3D assets');
  const instances = uniqueByKey(project.instances, 'Project3D instances');
  const shots = uniqueByKey(project.shots, 'Project3D shots');

  for (const asset of assets.values()) {
    nonEmpty(asset.uri, `Project3D asset ${asset.key} URI`);
    if (!/^[0-9a-f]{64}$/.test(asset.sha256))
      throw new Error(`Project3D asset ${asset.key} sha256 must use lowercase hexadecimal`);
    if (asset.base_uri != null) nonEmpty(asset.base_uri, `Project3D asset ${asset.key} base URI`);
    if (asset.scene != null && (!Number.isInteger(asset.scene) || asset.scene < 0))
      throw new Error(`Project3D asset ${asset.key} scene must be a non-negative integer`);
  }

  for (const instance of instances.values()) {
    if (!assets.has(instance.asset))
      throw new Error(`Project3D instance ${instance.key} references missing asset ${instance.asset}`);
    if (instance.parent != null) {
      nonEmpty(instance.parent, `Project3D instance ${instance.key} parent`);
      if (instance.parent === instance.key)
        throw new Error(`Project3D instance ${instance.key} cannot parent itself`);
      if (!instances.has(instance.parent))
        throw new Error(`Project3D instance ${instance.key} references missing parent ${instance.parent}`);
    }
    assertTransform(instance.transform, `Project3D instance ${instance.key} transform`);
  }

  for (const instance of instances.values()) {
    const visited = new Set<string>();
    let current: ProjectInstance3D | undefined = instance;
    while (current?.parent) {
      if (visited.has(current.key))
        throw new Error(`Project3D instance parents contain a cycle at ${current.key}`);
      visited.add(current.key);
      current = instances.get(current.parent);
    }
  }

  for (const shot of shots.values()) {
    finite(shot.duration, `Project3D shot ${shot.key} duration`);
    finite(shot.fps, `Project3D shot ${shot.key} fps`);
    if (shot.duration <= 0 || shot.fps <= 0)
      throw new Error(`Project3D shot ${shot.key} duration and fps must be positive`);
    if (shot.camera) {
      if (!instances.has(shot.camera.instance))
        throw new Error(`Project3D shot ${shot.key} camera references missing instance ${shot.camera.instance}`);
      nonEmpty(shot.camera.node, `Project3D shot ${shot.key} camera node`);
    }
    const clips = uniqueByKey(shot.clips ?? [], `Project3D shot ${shot.key} clips`);
    for (const clip of clips.values()) {
      if (!instances.has(clip.instance))
        throw new Error(`Project3D shot ${shot.key} clip ${clip.key} references missing instance ${clip.instance}`);
      if (typeof clip.clip === 'number') {
        if (!Number.isSafeInteger(clip.clip) || clip.clip < 0)
          throw new Error(`Project3D shot ${shot.key} clip ${clip.key} source index must be a non-negative integer`);
      } else nonEmpty(clip.clip, `Project3D shot ${shot.key} clip ${clip.key} source`);
      assertMotionEditing3D(clip, `Project3D shot ${shot.key} clip ${clip.key}`);
      if (clip.time_map && (clip.time_scale != null || clip.loop != null || clip.repetitions != null || clip.clamp_when_finished != null)) throw new Error(`Clip ${clip.key} chooses time_map or time_scale`);
      if (clip.weight != null && (!Number.isFinite(clip.weight) || clip.weight < 0))
        throw new Error(`Project3D shot ${shot.key} clip ${clip.key} weight must be non-negative`);
      if (clip.time_scale != null) finite(clip.time_scale, `Project3D shot ${shot.key} clip ${clip.key} time scale`);
      if (clip.loop != null && !['once', 'repeat', 'pingpong'].includes(clip.loop))
        throw new Error(`Project3D shot ${shot.key} clip ${clip.key} loop is invalid`);
      if (clip.repetitions != null &&
        (!Number.isInteger(clip.repetitions) || clip.repetitions < 1))
        throw new Error(`Project3D shot ${shot.key} clip ${clip.key} repetitions must be a positive integer`);
      if (clip.clamp_when_finished != null && typeof clip.clamp_when_finished !== 'boolean')
        throw new Error(`Project3D shot ${shot.key} clip ${clip.key} clamp flag must be boolean`);
    }
    if (shot.visible_instances) {
      const visible = new Set<string>();
      for (const key of shot.visible_instances) {
        if (visible.has(key)) throw new Error(`Project3D shot ${shot.key} duplicates visible instance ${key}`);
        if (!instances.has(key)) throw new Error(`Project3D shot ${shot.key} references missing visible instance ${key}`);
        visible.add(key);
      }
    }
  }
  if (project.metadata != null) assertJson(project.metadata, 'Project3D metadata');
  return project;
}

export function createProject3D(
  value: Omit<Project3D, 'format' | 'version'>,
): Project3D {
  return assertProject3D({format:PROJECT_3D_FORMAT, version:PROJECT_3D_VERSION, ...value});
}

export function parseProject3D(source: string) {
  let value: unknown;
  try { value = JSON.parse(source); }
  catch (error) { throw new Error(`Project3D JSON is invalid: ${(error as Error).message}`); }
  return assertProject3D(value as Project3D);
}

function canonical(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(canonical);
  if (value && typeof value === 'object') return Object.fromEntries(
    Object.keys(value).sort().map(key => [key, canonical((value as Record<string, unknown>)[key])]),
  );
  return value;
}

export function serializeProject3D(project: Project3D) {
  assertProject3D(project);
  return `${JSON.stringify(canonical(project), null, 2)}\n`;
}

export function inspectProject3D(project: Project3D) {
  assertProject3D(project);
  return {
    format:project.format,
    version:project.version,
    key:project.key,
    revision:project.revision,
    assets:project.assets.map(asset => ({key:asset.key, uri:asset.uri, scene:asset.scene ?? null})),
    instances:project.instances.map(instance => ({
      key:instance.key,
      asset:instance.asset,
      parent:instance.parent ?? null,
      visible:instance.visible ?? true,
    })),
    shots:project.shots.map(shot => ({
      key:shot.key,
      duration:shot.duration,
      fps:shot.fps,
      camera:shot.camera ?? null,
      clips:(shot.clips ?? []).map(clip => clip.key),
    })),
  };
}

