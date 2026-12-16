import {NodeIO} from '@gltf-transform/core';
import {ALL_EXTENSIONS} from '@gltf-transform/extensions';
import {
  dedup,
  meshopt,
  prune,
  reorder,
  resample,
  weld,
} from '@gltf-transform/functions';
import {MeshoptDecoder, MeshoptEncoder} from 'meshoptimizer';
import validator from 'gltf-validator';

export type GltfValidationIssue3D = {
  code: string;
  message: string;
  severity: number;
  pointer?: string;
};

export type GltfValidationReport3D = {
  uri?: string;
  issues: {
    numErrors: number;
    numWarnings: number;
    numInfos: number;
    numHints: number;
    messages: readonly GltfValidationIssue3D[];
  };
  info?: Readonly<Record<string, unknown>>;
};

export type ValidateGltfOptions3D = {
  uri?: string;
  max_issues?: number;
  ignored_issues?: readonly string[];
  /** Supplies external glTF buffers/images to the official Khronos validator. */
  external_resource?(uri: string): Uint8Array | Promise<Uint8Array>;
};

export type OptimizeGlbOptions3D = {
  resample?: boolean;
  dedup?: boolean;
  prune?: boolean;
  weld?: boolean;
  reorder?: false | 'size' | 'performance';
  meshopt?: false | 'medium' | 'high';
};

export type OptimizeGlbResult3D = {
  bytes: Uint8Array;
  before: GltfValidationReport3D;
  after: GltfValidationReport3D;
  input_bytes: number;
  output_bytes: number;
};

function assertBytes(bytes: Uint8Array) {
  if (!(bytes instanceof Uint8Array) || bytes.byteLength < 1)
    throw new Error('glTF asset pipeline input must be a non-empty Uint8Array');
}

/** Runs the Khronos validator and returns its machine-readable report without weakening errors. */
export async function validateGltf3D(
  bytes: Uint8Array,
  options: ValidateGltfOptions3D = {},
) {
  assertBytes(bytes);
  return await validator.validateBytes(bytes, {
    uri:options.uri ?? 'asset.glb',
    writeTimestamp:false,
    maxIssues:options.max_issues ?? 0,
    ignoredIssues:[...(options.ignored_issues ?? [])],
    ...(options.external_resource ? {externalResourceFunction:async (uri: string) => options.external_resource!(uri)} : {}),
  }) as GltfValidationReport3D;
}

export function assertValidGltf3D(report: GltfValidationReport3D, label = 'glTF asset') {
  if (report.issues.numErrors) {
    const first = report.issues.messages.find(issue => issue.severity === 0);
    throw new Error(`${label} has ${report.issues.numErrors} validation error(s)${
      first ? `: ${first.code} ${first.message}` : ''
    }`);
  }
  return report;
}

function io3D() {
  return new NodeIO()
    .registerExtensions(ALL_EXTENSIONS)
    .registerDependencies({
      'meshopt.decoder':MeshoptDecoder,
      'meshopt.encoder':MeshoptEncoder,
    });
}

/**
 * Uses glTF Transform and meshoptimizer for delivery cleanup. The function does not invent
 * materials, topology, LODs or art direction; every enabled transform is explicit.
 */
export async function optimizeGlb3D(
  bytes: Uint8Array,
  options: OptimizeGlbOptions3D = {},
): Promise<OptimizeGlbResult3D> {
  assertBytes(bytes);
  const before = assertValidGltf3D(await validateGltf3D(bytes), 'Input glTF');
  await MeshoptEncoder.ready;
  await MeshoptDecoder.ready;
  const io = io3D();
  const document = await io.readBinary(bytes);
  const transforms = [];
  if (options.resample ?? true) transforms.push(resample());
  if (options.dedup ?? true) transforms.push(dedup());
  if (options.weld ?? true) transforms.push(weld());
  if (options.reorder !== false)
    transforms.push(reorder({encoder:MeshoptEncoder, target:options.reorder ?? 'size'}));
  if (options.prune ?? true) transforms.push(prune({keepExtras:true}));
  if (options.meshopt !== false)
    transforms.push(meshopt({encoder:MeshoptEncoder, level:options.meshopt ?? 'medium'}));
  if (transforms.length) await document.transform(...transforms);
  const output = await io.writeBinary(document);
  const after = assertValidGltf3D(await validateGltf3D(output), 'Optimized glTF');
  return {
    bytes:output,
    before,
    after,
    input_bytes:bytes.byteLength,
    output_bytes:output.byteLength,
  };
}

export function gltfValidationSummary3D(report: GltfValidationReport3D) {
  return {
    errors:report.issues.numErrors,
    warnings:report.issues.numWarnings,
    infos:report.issues.numInfos,
    hints:report.issues.numHints,
    issues:report.issues.messages.map(issue => ({
      code:issue.code,
      severity:issue.severity,
      message:issue.message,
      pointer:issue.pointer ?? null,
    })),
  };
}

