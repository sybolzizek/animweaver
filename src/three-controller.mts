export type ThreeFrameSample3D = {
  frame: number;
  fps: number;
  time: number;
  delta_time: number;
};

export type ThreeControllerSeverity3D = 'info' | 'warning' | 'error';

export type ThreeControllerDiagnostic3D = {
  controller: string;
  code: string;
  severity: ThreeControllerSeverity3D;
  message?: string;
  value?: number;
  limit?: number;
};

export type ThreeControllerSampleResult3D =
  | void
  | ThreeControllerDiagnostic3D
  | readonly ThreeControllerDiagnostic3D[];

export type ThreeController3D = {
  key: string;
  /** Runs before the source AnimationMixer sample, for deterministic pose restoration. */
  before_source?(frame: ThreeFrameSample3D): ThreeControllerSampleResult3D;
  sample(frame: ThreeFrameSample3D): ThreeControllerSampleResult3D;
  reset?(): void;
  dispose?(): void;
};

export function createThreeFrameSample3D(frame: number, fps: number): ThreeFrameSample3D {
  if (!Number.isInteger(frame) || frame < 0) throw new Error('Three frame must be a non-negative integer');
  if (!Number.isFinite(fps) || fps <= 0) throw new Error('Three frame rate must be positive');
  return {
    frame,
    fps,
    time:frame / fps,
    delta_time:frame === 0 ? 0 : 1 / fps,
  };
}

export function collectThreeControllerDiagnostics3D(result: ThreeControllerSampleResult3D) {
  if (!result) return [];
  return Array.isArray(result) ? [...result] : [result as ThreeControllerDiagnostic3D];
}

/** Executes controllers in exactly the caller-provided order. It does not infer dependencies. */
export function createThreeControllerSequence3D(controllers: readonly ThreeController3D[]) {
  const keys = new Set<string>();
  for (const controller of controllers) {
    if (!controller?.key?.trim()) throw new Error('Three controller key must not be empty');
    if (keys.has(controller.key)) throw new Error(`Three controller key ${controller.key} is duplicated`);
    keys.add(controller.key);
  }
  let disposed = false;

  function assertOpen() {
    if (disposed) throw new Error('Three controller sequence has been disposed');
  }

  return {
    controllers:[...controllers] as readonly ThreeController3D[],
    beforeSource(frame: ThreeFrameSample3D) {
      assertOpen();
      return controllers.flatMap(controller =>
        collectThreeControllerDiagnostics3D(controller.before_source?.(frame)));
    },
    sample(frame: ThreeFrameSample3D) {
      assertOpen();
      return controllers.flatMap(controller => collectThreeControllerDiagnostics3D(controller.sample(frame)));
    },
    reset() {
      assertOpen();
      controllers.forEach(controller => controller.reset?.());
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      [...controllers].reverse().forEach(controller => controller.dispose?.());
    },
  };
}
