import type {WebGLRenderer} from 'three';
import {createThreeFrameSample3D} from './three-controller.mjs';
import type {
  ThreeControllerDiagnostic3D,
  ThreeFrameSample3D,
} from './three-controller.mjs';
import {inspectThreeRenderFrame3D} from './three-render-pipeline.mjs';
import type {
  ThreeRenderFrameInspection3D,
  ThreeRenderPipeline3D,
} from './three-render-pipeline.mjs';

export type ThreeShotFrameResultLike3D = {
  frame: ThreeFrameSample3D;
  diagnostics: readonly ThreeControllerDiagnostic3D[];
  events?: readonly unknown[];
};

export type ThreeShotSamplerLike3D = {
  context: {frame_count: number; fps: number};
  sampleFrame(frame: number): ThreeShotFrameResultLike3D;
  reset?(): void;
};

export type ThreeRenderSessionOptions3D = {
  shot: ThreeShotSamplerLike3D;
  pipeline: ThreeRenderPipeline3D;
  renderer: WebGLRenderer;
  /** Reject controller or inspector errors before rendering the frame. */
  strict?: boolean;
};

export type ThreeRenderFrameOptions3D = {
  png?: boolean;
};

export type ThreeRenderFrameResult3D = {
  sampled: ThreeShotFrameResultLike3D;
  diagnostics: readonly ThreeControllerDiagnostic3D[];
  pixels: Uint8ClampedArray;
  inspection: ThreeRenderFrameInspection3D;
  png: Uint8Array | null;
};

export type ThreeRenderSequenceOptions3D = {
  /** Inclusive frame, default zero. Ranges do not warm temporal passes. */
  start_frame?: number;
  /** Exclusive frame, default the complete shot. */
  end_frame?: number;
  png?: boolean;
  reset_shot?: boolean;
  on_frame?(result: ThreeRenderFrameResult3D): void | Promise<void>;
};

export type ThreeRenderSequenceReport3D = {
  start_frame: number;
  end_frame: number;
  frames: number;
  fps: number;
  duration: number;
  events: number;
  diagnostics: Record<ThreeControllerDiagnostic3D['severity'], number>;
  inspection: {
    mean_luma_min: number;
    mean_luma_max: number;
    transparent_fraction_max: number;
    dark_fraction_max: number;
    clipped_fraction_max: number;
  };
};

function pngBlob(canvas: HTMLCanvasElement) {
  return new Promise<Blob>((resolve, reject) => canvas.toBlob(
    blob => blob ? resolve(blob) : reject(new Error('Three render frame PNG encoding failed')),
    'image/png',
  ));
}

/** Connects a sampled ThreeShot to the actual composer output and optional PNG bytes. */
export function createThreeRenderSession3D(options: ThreeRenderSessionOptions3D) {
  return captureSession(options.renderer.domElement,options, sampled => options.pipeline.render(sampled.frame.delta_time));
}

/** A caller can draw Canvas 2D, WebGL or composited layers on the same output clock. */
export function createCanvasSession(options: {
  canvas: HTMLCanvasElement;
  fps: number;
  frameCount: number;
  draw(frame: ThreeFrameSample3D): void | Promise<void>;
  reset?(): void;
}) {
  const {canvas, fps, frameCount} = options;
  if (!Number.isFinite(fps) || fps <= 0) throw new Error('Invalid canvas frame rate');
  const shot = {
    context: {fps, frame_count: frameCount},
    reset: () => options.reset?.(),
    sampleFrame(frame: number) {
      if (frame >= frameCount) throw new Error('Frame outside canvas timeline');
      return {frame:createThreeFrameSample3D(frame,fps), diagnostics:[]};
    },
  };
  return captureSession(canvas, {shot, pipeline:null}, sampled => options.draw(sampled.frame));
}

function captureSession<P>(
  source: HTMLCanvasElement,
  options: {shot: ThreeShotSamplerLike3D; pipeline: P; strict?: boolean},
  draw: (sampled: ThreeShotFrameResultLike3D) => void | Promise<void>,
) {
  if (!Number.isInteger(options.shot.context.frame_count) || options.shot.context.frame_count < 1)
    throw new Error('Invalid animation frame count');
  const capture = document.createElement('canvas');
  const maybeContext = capture.getContext('2d', {willReadFrequently:true});
  if (!maybeContext) throw new Error('Three render session cannot create a 2D capture context');
  const captureContext: CanvasRenderingContext2D = maybeContext;
  let disposed = false;
  let busy = false;

  function assertOpen() {
    if (disposed) throw new Error('Three render session has been disposed');
  }

  function capturePixels() {
    const width = source.width;
    const height = source.height;
    if (!width || !height) throw new Error('Three renderer drawing buffer has no dimensions');
    if (capture.width !== width || capture.height !== height) {
      capture.width = width;
      capture.height = height;
    }
    captureContext.clearRect(0, 0, width, height);
    captureContext.drawImage(source, 0, 0, width, height);
    return captureContext.getImageData(0, 0, width, height);
  }

  async function renderOne(
    frameIndex: number,
    frameOptions: ThreeRenderFrameOptions3D = {},
  ): Promise<ThreeRenderFrameResult3D> {
    const sampled = options.shot.sampleFrame(frameIndex);
    const errors = sampled.diagnostics.filter(diagnostic => diagnostic.severity === 'error');
    if ((options.strict ?? true) && errors.length)
      throw new Error(`Three render frame ${frameIndex} has controller errors: ${
        errors.map(error => `${error.controller}/${error.code}`).join(', ')}`);
    const drawing = draw(sampled);
    if (drawing) await drawing;
    const image = capturePixels();
    const inspection: ThreeRenderFrameInspection3D = inspectThreeRenderFrame3D(
      image.data,
      image.width,
      image.height,
    );
    const png = frameOptions.png
      ? new Uint8Array(await (await pngBlob(capture)).arrayBuffer())
      : null;
    return {
      sampled,
      diagnostics:sampled.diagnostics,
      pixels:image.data,
      inspection,
      png,
    };
  }

  function validateFrameRange(start: number, end: number) {
    if (!Number.isInteger(start) || !Number.isInteger(end))
      throw new Error('Three render sequence frame bounds must be integers');
    if (start < 0 || end <= start || end > options.shot.context.frame_count)
      throw new Error('Three render sequence frame range leaves the shot');
  }

  return {
    shot:options.shot,
    pipeline:options.pipeline,
    async renderFrame(frameIndex: number, frameOptions: ThreeRenderFrameOptions3D = {}) {
      assertOpen();
      if (busy) throw new Error('Three render session is busy');
      busy = true;
      try { return await renderOne(frameIndex, frameOptions); }
      finally { busy = false; }
    },
    /** Renders one contiguous range in ascending order and streams each frame to the caller. */
    async renderSequence(
      sequenceOptions: ThreeRenderSequenceOptions3D = {},
    ): Promise<ThreeRenderSequenceReport3D> {
      assertOpen();
      if (busy) throw new Error('Three render session is busy');
      const start = sequenceOptions.start_frame ?? 0;
      const end = sequenceOptions.end_frame ?? options.shot.context.frame_count;
      validateFrameRange(start, end);
      busy = true;
      try {
        if (sequenceOptions.reset_shot ?? true) options.shot.reset?.();
        const diagnostics: ThreeRenderSequenceReport3D['diagnostics'] = {
          info:0,
          warning:0,
          error:0,
        };
        const inspection: ThreeRenderSequenceReport3D['inspection'] = {
          mean_luma_min:Number.POSITIVE_INFINITY,
          mean_luma_max:Number.NEGATIVE_INFINITY,
          transparent_fraction_max:0,
          dark_fraction_max:0,
          clipped_fraction_max:0,
        };
        let events = 0;
        for (let frame = start; frame < end; frame++) {
          const result = await renderOne(frame, {png:sequenceOptions.png});
          for (const diagnostic of result.diagnostics) diagnostics[diagnostic.severity]++;
          events += result.sampled.events?.length ?? 0;
          inspection.mean_luma_min = Math.min(
            inspection.mean_luma_min,
            result.inspection.mean_luma,
          );
          inspection.mean_luma_max = Math.max(
            inspection.mean_luma_max,
            result.inspection.mean_luma,
          );
          inspection.transparent_fraction_max = Math.max(
            inspection.transparent_fraction_max,
            result.inspection.transparent_fraction,
          );
          inspection.dark_fraction_max = Math.max(
            inspection.dark_fraction_max,
            result.inspection.dark_fraction,
          );
          inspection.clipped_fraction_max = Math.max(
            inspection.clipped_fraction_max,
            result.inspection.clipped_fraction,
          );
          await sequenceOptions.on_frame?.(result);
        }
        const frames = end - start;
        return {
          start_frame:start,
          end_frame:end,
          frames,
          fps:options.shot.context.fps,
          duration:frames / options.shot.context.fps,
          events,
          diagnostics,
          inspection,
        };
      } finally { busy = false; }
    },
    dispose() {
      if (disposed) return;
      if (busy) throw new Error('Three render session cannot be disposed while busy');
      disposed = true;
      capture.width = 1;
      capture.height = 1;
    },
  };
}
