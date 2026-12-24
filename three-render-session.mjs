import { createThreeFrameSample3D } from './three-controller.mjs';
import { inspectThreeRenderFrame3D } from './three-render-pipeline.mjs';
function pngBlob(canvas) {
    return new Promise((resolve, reject) => canvas.toBlob(blob => blob ? resolve(blob) : reject(new Error('Three render frame PNG encoding failed')), 'image/png'));
}
/** Connects a sampled ThreeShot to the actual composer output and optional PNG bytes. */
export function createThreeRenderSession3D(options) {
    return captureSession(options.renderer.domElement, options, sampled => options.pipeline.render(sampled.frame.delta_time));
}
/** A caller can draw Canvas 2D, WebGL or composited layers on the same output clock. */
export function createCanvasSession(options) {
    const { canvas, fps, frameCount } = options;
    if (!Number.isFinite(fps) || fps <= 0)
        throw new Error('Invalid canvas frame rate');
    const shot = {
        context: { fps, frame_count: frameCount },
        reset: () => options.reset?.(),
        sampleFrame(frame) {
            if (frame >= frameCount)
                throw new Error('Frame outside canvas timeline');
            return { frame: createThreeFrameSample3D(frame, fps), diagnostics: [] };
        },
    };
    return captureSession(canvas, { shot, pipeline: null }, sampled => options.draw(sampled.frame));
}
function captureSession(source, options, draw) {
    if (!Number.isInteger(options.shot.context.frame_count) || options.shot.context.frame_count < 1)
        throw new Error('Invalid animation frame count');
    const capture = document.createElement('canvas');
    const maybeContext = capture.getContext('2d', { willReadFrequently: true });
    if (!maybeContext)
        throw new Error('Three render session cannot create a 2D capture context');
    const captureContext = maybeContext;
    let disposed = false;
    let busy = false;
    function assertOpen() {
        if (disposed)
            throw new Error('Three render session has been disposed');
    }
    function capturePixels() {
        const width = source.width;
        const height = source.height;
        if (!width || !height)
            throw new Error('Three renderer drawing buffer has no dimensions');
        if (capture.width !== width || capture.height !== height) {
            capture.width = width;
            capture.height = height;
        }
        captureContext.clearRect(0, 0, width, height);
        captureContext.drawImage(source, 0, 0, width, height);
        return captureContext.getImageData(0, 0, width, height);
    }
    async function renderOne(frameIndex, frameOptions = {}) {
        const sampled = options.shot.sampleFrame(frameIndex);
        const errors = sampled.diagnostics.filter(diagnostic => diagnostic.severity === 'error');
        if ((options.strict ?? true) && errors.length)
            throw new Error(`Three render frame ${frameIndex} has controller errors: ${errors.map(error => `${error.controller}/${error.code}`).join(', ')}`);
        const drawing = draw(sampled);
        if (drawing)
            await drawing;
        const image = capturePixels();
        const inspection = inspectThreeRenderFrame3D(image.data, image.width, image.height);
        const png = frameOptions.png
            ? new Uint8Array(await (await pngBlob(capture)).arrayBuffer())
            : null;
        return {
            sampled,
            diagnostics: sampled.diagnostics,
            pixels: image.data,
            inspection,
            png,
        };
    }
    function validateFrameRange(start, end) {
        if (!Number.isInteger(start) || !Number.isInteger(end))
            throw new Error('Three render sequence frame bounds must be integers');
        if (start < 0 || end <= start || end > options.shot.context.frame_count)
            throw new Error('Three render sequence frame range leaves the shot');
    }
    return {
        shot: options.shot,
        pipeline: options.pipeline,
        async renderFrame(frameIndex, frameOptions = {}) {
            assertOpen();
            if (busy)
                throw new Error('Three render session is busy');
            busy = true;
            try {
                return await renderOne(frameIndex, frameOptions);
            }
            finally {
                busy = false;
            }
        },
        /** Renders one contiguous range in ascending order and streams each frame to the caller. */
        async renderSequence(sequenceOptions = {}) {
            assertOpen();
            if (busy)
                throw new Error('Three render session is busy');
            const start = sequenceOptions.start_frame ?? 0;
            const end = sequenceOptions.end_frame ?? options.shot.context.frame_count;
            validateFrameRange(start, end);
            busy = true;
            try {
                if (sequenceOptions.reset_shot ?? true)
                    options.shot.reset?.();
                const diagnostics = {
                    info: 0,
                    warning: 0,
                    error: 0,
                };
                const inspection = {
                    mean_luma_min: Number.POSITIVE_INFINITY,
                    mean_luma_max: Number.NEGATIVE_INFINITY,
                    transparent_fraction_max: 0,
                    dark_fraction_max: 0,
                    clipped_fraction_max: 0,
                };
                let events = 0;
                for (let frame = start; frame < end; frame++) {
                    const result = await renderOne(frame, { png: sequenceOptions.png });
                    for (const diagnostic of result.diagnostics)
                        diagnostics[diagnostic.severity]++;
                    events += result.sampled.events?.length ?? 0;
                    inspection.mean_luma_min = Math.min(inspection.mean_luma_min, result.inspection.mean_luma);
                    inspection.mean_luma_max = Math.max(inspection.mean_luma_max, result.inspection.mean_luma);
                    inspection.transparent_fraction_max = Math.max(inspection.transparent_fraction_max, result.inspection.transparent_fraction);
                    inspection.dark_fraction_max = Math.max(inspection.dark_fraction_max, result.inspection.dark_fraction);
                    inspection.clipped_fraction_max = Math.max(inspection.clipped_fraction_max, result.inspection.clipped_fraction);
                    await sequenceOptions.on_frame?.(result);
                }
                const frames = end - start;
                return {
                    start_frame: start,
                    end_frame: end,
                    frames,
                    fps: options.shot.context.fps,
                    duration: frames / options.shot.context.fps,
                    events,
                    diagnostics,
                    inspection,
                };
            }
            finally {
                busy = false;
            }
        },
        dispose() {
            if (disposed)
                return;
            if (busy)
                throw new Error('Three render session cannot be disposed while busy');
            disposed = true;
            capture.width = 1;
            capture.height = 1;
        },
    };
}
