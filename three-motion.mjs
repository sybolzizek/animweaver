import { AnimationClip, AnimationMixer, AnimationUtils, NormalAnimationBlendMode, LoopOnce } from 'three';
import { createScalarCurve3D } from './three-curves.mjs';
import { assertMotionEditing3D } from './project-3d.mjs';
/** Independent native clips, sampled by absolute time. No accumulated fade/loop state. */
export function createThreeMotionSequence3D(root, segments, options = {}) {
    if (!root?.isObject3D)
        throw new Error('Motion sequence needs a native Object3D');
    const keys = new Set();
    // Validate all source-dependent options before activating any native binding.
    const definitions = segments.map(segment => {
        if (!segment?.key?.trim() || keys.has(segment.key))
            throw new Error('Motion segment keys must be unique and nonempty');
        keys.add(segment.key);
        assertMotionEditing3D(segment, `Motion ${segment.key}`);
        if (!(segment.clip instanceof AnimationClip) || !Number.isFinite(segment.clip.duration) || segment.clip.duration < 0)
            throw new Error('Motion source must be a finite native AnimationClip');
        if (segment.weight != null && (!Number.isFinite(segment.weight) || segment.weight < 0))
            throw new Error('Motion weight must be non-negative');
        if (segment.time_scale != null && !Number.isFinite(segment.time_scale))
            throw new Error('Motion speed must be finite');
        if (segment.time_map && (segment.time_scale != null || segment.loop != null || segment.repetitions != null || segment.clamp_when_finished != null))
            throw new Error('Explicit time_map replaces speed and loop options');
        if (segment.loop != null && !['once', 'repeat', 'pingpong'].includes(segment.loop))
            throw new Error('Invalid motion loop');
        if (segment.repetitions != null && (!Number.isInteger(segment.repetitions) || segment.repetitions < 1))
            throw new Error('Motion repetitions must be a positive integer');
        if (segment.clamp_when_finished != null && typeof segment.clamp_when_finished !== 'boolean')
            throw new Error('Motion clamp flag must be boolean');
        const range = segment.source_range ?? [0, segment.clip.duration];
        if (range[1] > segment.clip.duration)
            throw new Error('Motion source range leaves native clip');
        if (segment.time_map?.some(p => p[1] < range[0] || p[1] > range[1]))
            throw new Error('Motion time map leaves source range');
        if ((segment.reference_time ?? 0) > segment.clip.duration)
            throw new Error('Additive reference leaves native clip');
        if (segment.tracks?.some(name => !segment.clip.tracks.some(t => t.name === name)))
            throw new Error('Motion track selection contains an unknown native track');
        const data = { ...segment, source_range: [...range],
            time_map: segment.time_map?.map(p => [...p]),
            weight_curve: segment.weight_curve?.map(p => [...p]) };
        const clip = segment.clip.clone();
        if (segment.tracks)
            clip.tracks = clip.tracks.filter(t => segment.tracks.includes(t.name));
        if (segment.blend_mode === 'normal')
            clip.blendMode = NormalAnimationBlendMode;
        if (segment.blend_mode === 'additive')
            AnimationUtils.makeClipAdditive(clip, segment.reference_time ?? 0, segment.clip, 1);
        return { data, clip,
            timeCurve: data.time_map ? createScalarCurve3D(data.time_map, { interpolation: data.time_interpolation }) : null,
            weightCurve: data.weight_curve ? createScalarCurve3D(data.weight_curve, { interpolation: data.weight_interpolation }) : null };
    });
    const mixer = options.mixer ?? new AnimationMixer(root);
    if (mixer.getRoot() !== root)
        throw new Error('Motion mixer belongs to another root');
    const actions = new Map();
    let disposed = false;
    try {
        for (const { data, clip } of definitions) {
            const action = mixer.clipAction(clip);
            action.setLoop(LoopOnce, 1);
            action.clampWhenFinished = true;
            action.paused = true;
            action.play();
            actions.set(data.key, action);
        }
    }
    catch (error) {
        for (const { clip } of definitions)
            mixer.uncacheClip(clip);
        throw error;
    }
    function sample(time) {
        if (disposed)
            throw new Error('Motion sequence has been disposed');
        if (!Number.isFinite(time))
            throw new Error('Motion time must be finite');
        const report = definitions.map(({ data, timeCurve, weightCurve }) => {
            const local = time - (data.start_time ?? 0);
            const [first, last] = data.source_range;
            const span = last - first;
            const speed = data.time_scale ?? 1;
            let active = local >= 0 && (data.end_time == null || time < data.end_time);
            let sourceTime;
            if (timeCurve)
                sourceTime = timeCurve.valueAt(Math.max(0, local));
            else {
                const distance = Math.max(0, local) * Math.abs(speed);
                if (!Number.isFinite(distance))
                    throw new Error('Motion sample overflow');
                const loop = data.loop ?? 'repeat';
                const repetitions = loop === 'once' ? 1 : data.repetitions ?? Infinity;
                const finished = span > 0 && distance >= span * repetitions;
                if (finished && !(data.clamp_when_finished ?? loop === 'once'))
                    active = false;
                let progress = span === 0 ? 0 : distance % span;
                const iteration = span === 0 ? 0 : Math.floor(distance / span);
                if (loop === 'once')
                    progress = Math.min(distance, span);
                else if (loop === 'pingpong')
                    progress = iteration % 2 ? span - progress : progress;
                if (finished)
                    progress = loop === 'pingpong' && repetitions % 2 === 0 ? 0 : span;
                sourceTime = speed < 0 ? last - progress : first + progress;
            }
            const weight = active ? (data.weight ?? 1) * (weightCurve ? weightCurve.valueAt(Math.max(0, local)) : 1) : 0;
            if (!Number.isFinite(sourceTime) || !Number.isFinite(weight))
                throw new Error('Motion sample overflow');
            return { key: data.key, source_time: sourceTime, weight, active };
        });
        // Native PropertyMixer skips unchanged values. Release/reactivate our
        // bindings so a prior IK/FK controller cannot leave a held pose overwritten.
        for (const action of actions.values())
            action.stop();
        for (const item of report) {
            const action = actions.get(item.key);
            action.play();
            action.enabled = true;
            action.paused = true;
            action.time = item.source_time;
            action.setEffectiveWeight(item.weight);
        }
        mixer.update(0);
        root.updateMatrixWorld(true);
        return report;
    }
    function dispose() {
        if (disposed)
            return;
        for (const { data, clip } of definitions) {
            actions.get(data.key).stop();
            mixer.uncacheClip(clip);
        }
        actions.clear();
        disposed = true;
    }
    return { mixer, actions, sample, dispose };
}
