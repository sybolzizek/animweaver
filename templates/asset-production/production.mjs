import * as T from 'three';
import {openProductionProject3D} from 'animweaver/operators/project-assets.mjs';
import {createSoftboxStudio3D} from 'animweaver/operators/studio.mjs';
import {threeWorldBounds3D,framePerspectiveCamera3D} from 'animweaver/three-camera-ops.mjs';
import {defineThreeShot3D,openThreeShot3D} from 'animweaver/three-shot.mjs';
import {createThreeWebGLRenderer3D,createThreeRenderPipeline3D,setThreeMeshShadows3D} from 'animweaver/three-render-pipeline.mjs';
import {createThreeRenderSession3D} from 'animweaver/three-render-session.mjs';

// This is editable starting code. Asset coordinates, PBR graphs and source clips remain native.
export async function createProduction({canvas,width,height}){
  const info=await (await fetch(new URL('./asset-info.json',import.meta.url))).json();
  const source=await openProductionProject3D(new URL('./project3d.json',import.meta.url),{resources:info.files});
  const {runtime,project}=source;
  const bounds=threeWorldBounds3D([runtime.root]);
  const center=bounds.getCenter(new T.Vector3()),size=bounds.getSize(new T.Vector3());
  const radius=Math.max(size.length()/2,.001);
  const renderer=createThreeWebGLRenderer3D(canvas,{width,height,exposure:1,shadows:true,shadow_type:T.VSMShadowMap});
  const scene=new T.Scene();scene.background=new T.Color(0x151b24);
  scene.fog=new T.Fog(scene.background,radius*6,radius*14);scene.add(runtime.root);
  setThreeMeshShadows3D(runtime.root,{cast:true,receive:true});
  const camera=new T.PerspectiveCamera(35,width/height,radius*.001,radius*30);
  const position=offset=>center.clone().add(new T.Vector3(...offset).multiplyScalar(radius)).toArray();
  const studio=createSoftboxStudio3D(renderer,{background:0x545c68,cards:[
    {position:position([-2,3,3]),target:center.toArray(),width:radius*2,height:radius*4,intensity:5,reflection:4,color:0xfff1dd},
    {position:position([3,1,-2]),target:center.toArray(),width:radius,height:radius*3,intensity:4,reflection:3,color:0xc7deff},
    {position:position([0,4,-1]),target:center.toArray(),width:radius*4,height:radius*2,intensity:4,reflection:3,color:0xffffff},
  ]});studio.apply(scene,{intensity:.8});
  const floor=new T.Mesh(new T.PlaneGeometry(radius*100,radius*100),new T.MeshStandardMaterial({color:0x202834,roughness:.78}));
  floor.rotation.x=-Math.PI/2;floor.position.set(center.x,bounds.min.y-radius*.003,center.z);floor.receiveShadow=true;scene.add(floor);
  const key=new T.DirectionalLight(0xfff0da,2.5);key.position.fromArray(position([-2,4,3]));key.target.position.copy(center);
  key.castShadow=true;key.shadow.mapSize.set(2048,2048);key.shadow.camera.left=key.shadow.camera.bottom=-radius*2;
  key.shadow.camera.right=key.shadow.camera.top=radius*2;key.shadow.camera.near=radius*.01;key.shadow.camera.far=radius*12;
  key.shadow.normalBias=radius*.008;key.shadow.radius=4;key.shadow.blurSamples=8;scene.add(key,key.target);
  const pipeline=createThreeRenderPipeline3D({renderer,scene,camera,width,height});
  pipeline.composer.renderTarget1.samples=4;pipeline.composer.renderTarget2.samples=4;
  const definition=defineThreeShot3D({key:project.shots[0].key,setup:()=>({state:{}}),sample(frame){
    const duration=project.shots[0].duration,angle=.40+.32*frame.time/duration;
    camera.position.copy(center).add(new T.Vector3(Math.sin(angle),.28,Math.cos(angle)).multiplyScalar(radius*5));
    camera.lookAt(center);camera.updateMatrixWorld(true);
    framePerspectiveCamera3D(camera,[runtime.root],{margin:1.16,update_clipping:false});
  }});
  const shot=await openThreeShot3D(runtime,definition),session=createThreeRenderSession3D({shot,pipeline,renderer});
  return {session,dispose(){session.dispose();shot.dispose();pipeline.dispose();studio.dispose();source.dispose();floor.geometry.dispose();floor.material.dispose();renderer.dispose();}};
}
