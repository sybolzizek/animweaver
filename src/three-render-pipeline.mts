import {
  ACESFilmicToneMapping,
  Camera,
  DataTexture,
  DirectionalLight,
  Material,
  Mesh,
  MeshPhysicalMaterial,
  MeshStandardMaterial,
  Object3D,
  PCFSoftShadowMap,
  PMREMGenerator,
  Scene,
  SpotLight,
  SRGBColorSpace,
  Texture,
  WebGLRenderer,
} from 'three';
import type {WebGLRendererParameters, WebGLRenderTarget} from 'three';
import type {ColorSpace, ShadowMapType, ToneMapping} from 'three';
import {HDRLoader} from 'three/addons/loaders/HDRLoader.js';
import {EffectComposer} from 'three/addons/postprocessing/EffectComposer.js';
import {OutputPass} from 'three/addons/postprocessing/OutputPass.js';
import type {Pass} from 'three/addons/postprocessing/Pass.js';
import {RenderPass} from 'three/addons/postprocessing/RenderPass.js';

export type ThreeRendererOptions3D = {
  width: number;
  height: number;
  pixel_ratio?: number;
  antialias?: boolean;
  alpha?: boolean;
  preserve_drawing_buffer?: boolean;
  exposure?: number;
  shadows?: boolean;
  output_color_space?: ColorSpace;
  tone_mapping?: ToneMapping;
  shadow_type?: ShadowMapType;
  power_preference?: WebGLRendererParameters['powerPreference'];
};

export type ThreeEnvironmentOptions3D = {
  background?: boolean;
  environment_intensity?: number;
  background_intensity?: number;
  background_blurriness?: number;
};

export type ThreeEnvironmentResource3D = {
  texture: Texture;
  dispose(): void;
};

export type ThreeShadowLightOptions3D = {
  map_size?: number;
  bias?: number;
  normal_bias?: number;
  radius?: number;
};

export type ThreeRenderFrameInspection3D = {
  width: number;
  height: number;
  mean_luma: number;
  min_luma: number;
  max_luma: number;
  opaque_fraction: number;
  transparent_fraction: number;
  dark_fraction: number;
  clipped_fraction: number;
};

function positiveInteger(value: number, label: string) {
  if (!Number.isInteger(value) || value <= 0) throw new Error(`${label} must be a positive integer`);
}

function nonNegative(value: number, label: string) {
  if (!Number.isFinite(value) || value < 0) throw new Error(`${label} must be non-negative`);
}

function finite(value: number, label: string) {
  if (!Number.isFinite(value)) throw new Error(`${label} must be finite`);
}

/** Creates a color-managed native Three WebGL renderer without choosing an art direction. */
export function createThreeWebGLRenderer3D(
  canvas: HTMLCanvasElement,
  options: ThreeRendererOptions3D,
) {
  positiveInteger(options.width, 'Three renderer width');
  positiveInteger(options.height, 'Three renderer height');
  const pixelRatio = options.pixel_ratio ?? 1;
  if (!Number.isFinite(pixelRatio) || pixelRatio <= 0)
    throw new Error('Three renderer pixel ratio must be positive');
  const exposure = options.exposure ?? 1;
  if (!Number.isFinite(exposure) || exposure <= 0)
    throw new Error('Three renderer exposure must be positive');
  const renderer = new WebGLRenderer({
    canvas,
    antialias:options.antialias ?? true,
    alpha:options.alpha ?? false,
    preserveDrawingBuffer:options.preserve_drawing_buffer ?? false,
    powerPreference:options.power_preference ?? 'high-performance',
  });
  renderer.setPixelRatio(pixelRatio);
  renderer.setSize(options.width, options.height, false);
  renderer.outputColorSpace = options.output_color_space ?? SRGBColorSpace;
  renderer.toneMapping = options.tone_mapping ?? ACESFilmicToneMapping;
  renderer.toneMappingExposure = exposure;
  renderer.shadowMap.enabled = options.shadows ?? true;
  renderer.shadowMap.type = options.shadow_type ?? PCFSoftShadowMap;
  return renderer;
}

function pmremResource(
  renderer: WebGLRenderer,
  build: (generator: PMREMGenerator) => WebGLRenderTarget,
  source?: Texture,
): ThreeEnvironmentResource3D {
  const generator = new PMREMGenerator(renderer);
  generator.compileEquirectangularShader();
  let target: WebGLRenderTarget;
  try { target = build(generator); }
  catch (error) {
    generator.dispose();
    source?.dispose();
    throw error;
  }
  generator.dispose();
  return {
    texture:target.texture,
    dispose() {
      target.dispose();
      source?.dispose();
    },
  };
}

/** Parses Radiance HDR bytes with Three's HDRLoader and prefilters them through PMREM. */
export function loadThreeHdrEnvironment3D(
  renderer: WebGLRenderer,
  bytes: ArrayBuffer | Uint8Array,
): ThreeEnvironmentResource3D {
  let buffer: ArrayBuffer;
  if (bytes instanceof Uint8Array) {
    const copy = Uint8Array.from(bytes);
    buffer = copy.buffer as ArrayBuffer;
  } else buffer = bytes;
  if (!buffer.byteLength) throw new Error('Three HDR environment is empty');
  const texture = new HDRLoader().createDataTexture(buffer);
  texture.needsUpdate = true;
  return pmremResource(renderer, generator => generator.fromEquirectangular(texture), texture);
}

/** Prefilters an existing environment scene, such as Three's RoomEnvironment. */
export function createThreeEnvironmentFromScene3D(
  renderer: WebGLRenderer,
  environmentScene: Scene,
  sigma = 0,
): ThreeEnvironmentResource3D {
  nonNegative(sigma, 'Three environment sigma');
  return pmremResource(renderer, generator => generator.fromScene(environmentScene, sigma));
}

export function applyThreeEnvironment3D(
  scene: Scene,
  resource: ThreeEnvironmentResource3D | Texture,
  options: ThreeEnvironmentOptions3D = {},
) {
  const texture = resource instanceof Texture ? resource : resource.texture;
  const environmentIntensity = options.environment_intensity ?? 1;
  const backgroundIntensity = options.background_intensity ?? 1;
  const backgroundBlurriness = options.background_blurriness ?? 0;
  nonNegative(environmentIntensity, 'Three environment intensity');
  nonNegative(backgroundIntensity, 'Three background intensity');
  if (!Number.isFinite(backgroundBlurriness) || backgroundBlurriness < 0 || backgroundBlurriness > 1)
    throw new Error('Three background blurriness must be in [0, 1]');
  scene.environment = texture;
  scene.environmentIntensity = environmentIntensity;
  if (options.background) scene.background = texture;
  scene.backgroundIntensity = backgroundIntensity;
  scene.backgroundBlurriness = backgroundBlurriness;
  return scene;
}

export function configureThreeShadowLight3D(
  light: DirectionalLight | SpotLight,
  options: ThreeShadowLightOptions3D = {},
) {
  const mapSize = options.map_size ?? 1024;
  positiveInteger(mapSize, 'Three shadow-map size');
  if (mapSize > 16384) throw new Error('Three shadow-map size exceeds 16384');
  const bias = options.bias ?? 0;
  const normalBias = options.normal_bias ?? 0;
  const radius = options.radius ?? 1;
  finite(bias, 'Three shadow bias');
  nonNegative(normalBias, 'Three shadow normal bias');
  nonNegative(radius, 'Three shadow radius');
  light.castShadow = true;
  light.shadow.mapSize.set(mapSize, mapSize);
  light.shadow.bias = bias;
  light.shadow.normalBias = normalBias;
  light.shadow.radius = radius;
  light.shadow.needsUpdate = true;
  return light;
}

/** Sets native Three mesh shadow flags only under the explicitly supplied root. */
export function setThreeMeshShadows3D(
  root: Object3D,
  options: {cast?: boolean; receive?: boolean},
) {
  root.traverse(object => {
    if (!(object as Mesh).isMesh) return;
    if (options.cast != null) object.castShadow = options.cast;
    if (options.receive != null) object.receiveShadow = options.receive;
  });
  return root;
}

/** Uses Three's official EffectComposer. Caller passes are kept between RenderPass and OutputPass. */
export function createThreeRenderPipeline3D(options: {
  renderer: WebGLRenderer;
  scene: Scene;
  camera: Camera;
  passes?: readonly Pass[];
  width?: number;
  height?: number;
  pixel_ratio?: number;
}) {
  const composer = new EffectComposer(options.renderer);
  const renderPass = new RenderPass(options.scene, options.camera);
  const outputPass = new OutputPass();
  composer.addPass(renderPass);
  for (const pass of options.passes ?? []) composer.addPass(pass);
  composer.addPass(outputPass);
  if (options.pixel_ratio != null) {
    if (!Number.isFinite(options.pixel_ratio) || options.pixel_ratio <= 0)
      throw new Error('Three composer pixel ratio must be positive');
    composer.setPixelRatio(options.pixel_ratio);
  }
  if ((options.width == null) !== (options.height == null))
    throw new Error('Three composer width and height must be supplied together');
  if (options.width != null && options.height != null) {
    positiveInteger(options.width, 'Three composer width');
    positiveInteger(options.height, 'Three composer height');
    composer.setSize(options.width, options.height);
  }
  let disposed = false;
  return {
    composer,
    render_pass:renderPass,
    output_pass:outputPass,
    render(deltaTime?: number) {
      if (disposed) throw new Error('Three render pipeline has been disposed');
      if (deltaTime != null) nonNegative(deltaTime, 'Three render delta time');
      composer.render(deltaTime);
    },
    setSize(width: number, height: number) {
      if (disposed) throw new Error('Three render pipeline has been disposed');
      positiveInteger(width, 'Three render width');
      positiveInteger(height, 'Three render height');
      options.renderer.setSize(width, height, false);
      composer.setSize(width, height);
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      renderPass.dispose();
      outputPass.dispose();
      composer.dispose();
    },
  };
}

export type ThreeRenderPipeline3D = ReturnType<typeof createThreeRenderPipeline3D>;

function materials(material: Material | readonly Material[]) {
  return Array.isArray(material) ? material : [material];
}

export function inspectThreePbrScene3D(scene: Scene) {
  let meshes = 0, pbrMaterials = 0, otherMaterials = 0;
  let lights = 0, shadowLights = 0, casters = 0, receivers = 0;
  scene.traverse(object => {
    if ((object as Object3D & {isLight?: boolean}).isLight) {
      lights++;
      if (object.castShadow) shadowLights++;
    }
    const mesh = object as Mesh;
    if (!mesh.isMesh) return;
    meshes++;
    if (mesh.castShadow) casters++;
    if (mesh.receiveShadow) receivers++;
    for (const material of materials(mesh.material)) {
      if (material instanceof MeshStandardMaterial || material instanceof MeshPhysicalMaterial)
        pbrMaterials++;
      else otherMaterials++;
    }
  });
  return {
    meshes,
    pbr_materials:pbrMaterials,
    other_materials:otherMaterials,
    lights,
    shadow_lights:shadowLights,
    shadow_casters:casters,
    shadow_receivers:receivers,
    has_environment:Boolean(scene.environment),
    has_background:Boolean(scene.background),
  };
}

/** Reports factual RGBA coverage and range; it does not assign an aesthetic score. */
export function inspectThreeRenderFrame3D(
  pixels: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
): ThreeRenderFrameInspection3D {
  positiveInteger(width, 'Three frame width');
  positiveInteger(height, 'Three frame height');
  if (pixels.length !== width * height * 4)
    throw new Error('Three frame RGBA byte length does not match its dimensions');
  const count = width * height;
  let lumaSum = 0, minLuma = 1, maxLuma = 0;
  let opaque = 0, transparent = 0, dark = 0, clipped = 0;
  for (let index = 0; index < pixels.length; index += 4) {
    const red = pixels[index] / 255;
    const green = pixels[index + 1] / 255;
    const blue = pixels[index + 2] / 255;
    const alpha = pixels[index + 3] / 255;
    const luma = 0.2126 * red + 0.7152 * green + 0.0722 * blue;
    lumaSum += luma;
    minLuma = Math.min(minLuma, luma);
    maxLuma = Math.max(maxLuma, luma);
    if (alpha >= 1) opaque++;
    if (alpha <= 0) transparent++;
    if (luma <= 2 / 255) dark++;
    if (Math.max(red, green, blue) >= 254 / 255) clipped++;
  }
  return {
    width,
    height,
    mean_luma:lumaSum / count,
    min_luma:minLuma,
    max_luma:maxLuma,
    opaque_fraction:opaque / count,
    transparent_fraction:transparent / count,
    dark_fraction:dark / count,
    clipped_fraction:clipped / count,
  };
}
