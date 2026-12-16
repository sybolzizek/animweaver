export function createThreeFrameSample3D(frame, fps) {
    if (!Number.isInteger(frame) || frame < 0)
        throw new Error('Three frame must be a non-negative integer');
    if (!Number.isFinite(fps) || fps <= 0)
        throw new Error('Three frame rate must be positive');
    return {
        frame,
        fps,
        time: frame / fps,
        delta_time: frame === 0 ? 0 : 1 / fps,
    };
}
export function collectThreeControllerDiagnostics3D(result) {
    if (!result)
        return [];
    return Array.isArray(result) ? [...result] : [result];
}
/** Executes controllers in exactly the caller-provided order. It does not infer dependencies. */
export function createThreeControllerSequence3D(controllers) {
    const keys = new Set();
    for (const controller of controllers) {
        if (!controller?.key?.trim())
            throw new Error('Three controller key must not be empty');
        if (keys.has(controller.key))
            throw new Error(`Three controller key ${controller.key} is duplicated`);
        keys.add(controller.key);
    }
    let disposed = false;
    function assertOpen() {
        if (disposed)
            throw new Error('Three controller sequence has been disposed');
    }
    return {
        controllers: [...controllers],
        beforeSource(frame) {
            assertOpen();
            return controllers.flatMap(controller => collectThreeControllerDiagnostics3D(controller.before_source?.(frame)));
        },
        sample(frame) {
            assertOpen();
            return controllers.flatMap(controller => collectThreeControllerDiagnostics3D(controller.sample(frame)));
        },
        reset() {
            assertOpen();
            controllers.forEach(controller => controller.reset?.());
        },
        dispose() {
            if (disposed)
                return;
            disposed = true;
            [...controllers].reverse().forEach(controller => controller.dispose?.());
        },
    };
}
