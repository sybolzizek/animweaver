import { collectThreeControllerDiagnostics3D, createThreeControllerSequence3D, createThreeFrameSample3D, } from './three-controller.mjs';
function validateEvents(events, frameCount) {
    for (const event of events) {
        if (!Number.isInteger(event.frame) || event.frame < 0 || event.frame >= frameCount)
            throw new Error(`Three shot event ${event.key} frame leaves the shot`);
        if (!event.key?.trim())
            throw new Error('Three shot event key must not be empty');
    }
}
/** Defines project-specific shot code without introducing another scene representation. */
export function defineThreeShot3D(definition) {
    if (!definition?.key?.trim())
        throw new Error('Three shot definition key must not be empty');
    if (typeof definition.setup !== 'function')
        throw new Error('Three shot definition needs setup()');
    return definition;
}
export async function openThreeShot3D(runtime, definition) {
    const shot = runtime.selectShot(definition.key);
    const exactFrames = shot.duration * shot.fps;
    const frameCount = Math.round(exactFrames);
    if (Math.abs(exactFrames - frameCount) > 1e-7)
        throw new Error(`Three shot ${shot.key} duration does not contain an integer frame count`);
    const context = {
        runtime,
        duration: shot.duration,
        fps: shot.fps,
        frame_count: frameCount,
    };
    const events = [...(definition.events ?? [])];
    validateEvents(events, frameCount);
    const setup = await definition.setup(context);
    if (!setup || !('state' in setup))
        throw new Error(`Three shot ${shot.key} setup returned no state`);
    const controllers = createThreeControllerSequence3D(setup.controllers ?? []);
    const inspectors = createThreeControllerSequence3D(setup.inspectors ?? []);
    let disposed = false;
    function assertOpen() {
        if (disposed)
            throw new Error(`Three shot ${shot.key} has been disposed`);
    }
    function sampleFrame(frameIndex) {
        assertOpen();
        if (!Number.isInteger(frameIndex) || frameIndex < 0 || frameIndex >= frameCount)
            throw new Error(`Three shot ${shot.key} frame ${frameIndex} leaves its frame range`);
        const frame = createThreeFrameSample3D(frameIndex, shot.fps);
        const diagnostics = [];
        diagnostics.push(...controllers.beforeSource(frame));
        runtime.sample(frame.time);
        diagnostics.push(...collectThreeControllerDiagnostics3D(definition.sample?.(frame, context, setup.state)));
        diagnostics.push(...controllers.sample(frame));
        runtime.spatial.refit();
        diagnostics.push(...inspectors.sample(frame));
        return {
            shot,
            frame,
            events: events.filter(event => event.frame === frameIndex),
            diagnostics,
        };
    }
    function reset() {
        assertOpen();
        controllers.reset();
        inspectors.reset();
    }
    function dispose() {
        if (disposed)
            return;
        disposed = true;
        inspectors.dispose();
        controllers.dispose();
        definition.dispose?.(context, setup.state);
    }
    return {
        definition,
        context,
        state: setup.state,
        controllers,
        inspectors,
        events,
        sampleFrame,
        reset,
        dispose,
    };
}
