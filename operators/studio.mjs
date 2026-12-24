import {Scene,Color,Mesh,MeshBasicMaterial,PlaneGeometry,RectAreaLight,DoubleSide} from 'three';
import {RectAreaLightUniformsLib} from 'three/addons/lights/RectAreaLightUniformsLib.js';
import {createThreeEnvironmentFromScene3D,applyThreeEnvironment3D} from '../runtime/three-render-pipeline.mjs';

/** Explicit softboxes shared by direct illumination and a native PMREM reflection scene. */
export function createSoftboxStudio3D(renderer,{cards,background=0x101114,sigma=0.02}){
  RectAreaLightUniformsLib.init();
  const environmentScene=new Scene();environmentScene.background=new Color(background);
  const lights=[];
  for(const card of cards){
    const light=new RectAreaLight(card.color??0xffffff,card.intensity,card.width,card.height);
    light.position.fromArray(card.position);light.lookAt(...(card.target??[0,0,0]));lights.push(light);
    const surface=new Mesh(new PlaneGeometry(card.width,card.height),new MeshBasicMaterial({
      color:new Color(card.color??0xffffff).multiplyScalar(card.reflection??card.intensity),side:DoubleSide}));
    surface.position.copy(light.position);surface.quaternion.copy(light.quaternion);environmentScene.add(surface);
  }
  const environment=createThreeEnvironmentFromScene3D(renderer,environmentScene,sigma);
  return {environment,lights,
    apply(scene,{intensity=1}={}){applyThreeEnvironment3D(scene,environment,{environment_intensity:intensity});scene.add(...lights);},
    dispose(){lights.forEach(light=>light.removeFromParent());environment.dispose();environmentScene.traverse(o=>{o.geometry?.dispose();o.material?.dispose();});},
  };
}
