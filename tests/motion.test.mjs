import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import * as T from 'three';
import {createThreeMotionSequence3D} from '../runtime/three-motion.mjs';
import {createThreeRuntime3D,indexThreeObject3D} from '../runtime/three-runtime.mjs';
import {createProject3D,parseProject3D,serializeProject3D} from '../runtime/project-3d.mjs';
import {openThreeProject3D} from '../runtime/three-project-runtime.mjs';
import {stageProductionAsset} from '../runtime/production-assets.mjs';
import {mkdtemp,writeFile,readFile,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';

const near=(a,b)=>assert.ok(Math.abs(a-b)<1e-6,`${a} != ${b}`);
const move=(a=0,b=1)=>new T.AnimationClip('Move',1,[new T.NumberKeyframeTrack('.position[x]',[0,1],[a,b])]);

test('held poses reapply after controllers reset the same native property',()=>{
 const root=new T.Object3D(),seq=createThreeMotionSequence3D(root,[{key:'a',clip:move(),loop:'once'}]);
 seq.sample(.5);root.position.x=9;seq.sample(.5);near(root.position.x,.5);
 seq.sample(2);root.position.x=9;seq.sample(2);near(root.position.x,1);seq.dispose();
});

test('ended actions rewind, duplicate uses stay independent, originals stay unchanged',()=>{
 const root=new T.Object3D(),clip=move(),original=JSON.stringify(clip.toJSON());
 const seq=createThreeMotionSequence3D(root,[{key:'first',clip,start_time:0,end_time:1,loop:'once'},
  {key:'second',clip,start_time:1,end_time:3,time_scale:.5,loop:'once'}]);
 assert.notEqual(seq.actions.get('first'),seq.actions.get('second'));
 for(const [time,expected]of [[3,0],[1.5,.25],[.25,.25],[2.5,.75],[0,0],[.9,.9]]){seq.sample(time);near(root.position.x,expected);}
 assert.equal(JSON.stringify(clip.toJSON()),original);seq.dispose();near(root.position.x,0);
 assert.throws(()=>seq.sample(0),/disposed/);
});

test('trim, reverse, pauses and nonlinear time mapping sample native interpolants',()=>{
 const root=new T.Object3D(),clip=move();
 let seq=createThreeMotionSequence3D(root,[{key:'reverse',clip,source_range:[.2,.8],time_scale:-1,loop:'once'}]);
 seq.sample(0);near(root.position.x,.8);seq.sample(.2);near(root.position.x,.6);seq.sample(8);near(root.position.x,.2);seq.dispose();
 seq=createThreeMotionSequence3D(root,[{key:'edited',clip,time_map:[[0,0],[.4,.2],[.8,.2],[1,1],[2,.5]]}]);
 for(const [time,expected]of [[.6,.2],[.9,.6],[3,.5],[.2,.1]]){seq.sample(time);near(root.position.x,expected);}seq.dispose();
});

test('weight curves crossfade and inactive segments restore original property values',()=>{
 const root=new T.Object3D();root.position.x=4;
 const seq=createThreeMotionSequence3D(root,[
  {key:'a',clip:move(0,0),end_time:1,weight_curve:[[0,1],[1,0]]},
  {key:'b',clip:move(10,10),end_time:1,weight_curve:[[0,0],[1,1]]}]);
 seq.sample(.25);near(root.position.x,2.5);seq.sample(.75);near(root.position.x,7.5);
 seq.sample(2);near(root.position.x,4);seq.sample(.25);near(root.position.x,2.5);seq.dispose();
});

test('partial additive quaternion layers preserve other joints and the source clip',()=>{
 const root=new T.Group(),arm=new T.Bone(),leg=new T.Bone();arm.name='Arm';leg.name='Leg';root.add(arm,leg);
 const q=a=>new T.Quaternion().setFromAxisAngle(new T.Vector3(0,0,1),a).toArray();
 const base=new T.AnimationClip('Base',1,[new T.QuaternionKeyframeTrack('Arm.quaternion',[0,1],[...q(.2),...q(.2)]),new T.NumberKeyframeTrack('Leg.position[y]',[0,1],[2,2])]);
 const overlay=new T.AnimationClip('Gesture',1,[new T.QuaternionKeyframeTrack('Arm.quaternion',[0,1],[...q(0),...q(1)]),new T.NumberKeyframeTrack('Leg.position[y]',[0,1],[8,9])]);
 const before=JSON.stringify(overlay.toJSON());
 const seq=createThreeMotionSequence3D(root,[{key:'base',clip:base,loop:'once'},
  {key:'arm',clip:overlay,tracks:['Arm.quaternion'],blend_mode:'additive',reference_time:.5,weight:.5,loop:'once'}]);
 seq.sample(1);near(arm.quaternion.angleTo(new T.Quaternion().fromArray(q(.45))),0);near(leg.position.y,2);
 seq.sample(.5);near(arm.quaternion.angleTo(new T.Quaternion().fromArray(q(.2))),0);
 assert.equal(JSON.stringify(overlay.toJSON()),before);seq.dispose();
});

test('finite loops, pingpong boundaries, frozen time and zero-duration clips',()=>{
 const root=new T.Object3D();let seq=createThreeMotionSequence3D(root,[{key:'a',clip:move(),loop:'pingpong',repetitions:2,clamp_when_finished:true}]);
 for(const [t,v]of [[1,1],[1.5,.5],[2,0],[.25,.25],[9,0]]){seq.sample(t);near(root.position.x,v);}seq.dispose();
 seq=createThreeMotionSequence3D(root,[{key:'a',clip:move(),time_scale:0}]);seq.sample(20);near(root.position.x,0);seq.dispose();
 const still=new T.AnimationClip('Still',0,[new T.NumberKeyframeTrack('.position[x]',[0],[3])]);
 seq=createThreeMotionSequence3D(root,[{key:'a',clip:still}]);seq.sample(20);near(root.position.x,3);seq.dispose();
});

test('invalid editing leaves native inputs intact, overflow does not partially sample',()=>{
 const root=new T.Object3D();root.position.x=7;const clip=move();
 for(const edit of [{tracks:['Missing']},{time_map:[[0,0],[1,2]]},{time_map:[[0,0],[1,1]],time_scale:1},
 {time_map:[[0,0],[1,1]],loop:'repeat'},{source_range:[.5,2]},{reference_time:.5},{weight:-1},
 {weight_curve:[[0,0],[0,1]]},{start_time:2,end_time:1}]){
  assert.throws(()=>createThreeMotionSequence3D(root,[{key:'valid',clip},{key:'bad',clip,...edit}]));near(root.position.x,7);
 }
 const seq=createThreeMotionSequence3D(root,[{key:'valid',clip},{key:'huge',clip,time_scale:1e308}]);
 seq.sample(0);const before=root.position.x;assert.throws(()=>seq.sample(1e308),/overflow/);near(root.position.x,before);seq.dispose();
});

function glb(){
 const bin=Buffer.alloc(68);new Float32Array(bin.buffer,bin.byteOffset,17).set([-.5,0,0,.5,0,0,0,1,0,0,1,0,0,0,1,0,0]);
 const doc={asset:{version:'2.0'},scene:0,scenes:[{nodes:[0]}],nodes:[{name:'Subject',mesh:0}],meshes:[{primitives:[{attributes:{POSITION:0}}]}],
 buffers:[{byteLength:68}],bufferViews:[{buffer:0,byteOffset:0,byteLength:36},{buffer:0,byteOffset:36,byteLength:8},{buffer:0,byteOffset:44,byteLength:24}],
 accessors:[{bufferView:0,componentType:5126,count:3,type:'VEC3',min:[-.5,0,0],max:[.5,1,0]},{bufferView:1,componentType:5126,count:2,type:'SCALAR',min:[0],max:[1]},{bufferView:2,componentType:5126,count:2,type:'VEC3'}],
 animations:[{name:'Move',samplers:[{input:1,output:2}],channels:[{sampler:0,target:{node:0,path:'translation'}}]}]};
 const text=Buffer.from(JSON.stringify(doc)),json=Buffer.alloc((text.length+3)&~3,32);text.copy(json);
 const out=Buffer.alloc(28+json.length+bin.length);out.writeUInt32LE(0x46546c67);out.writeUInt32LE(2,4);out.writeUInt32LE(out.length,8);
 out.writeUInt32LE(json.length,12);out.writeUInt32LE(0x4e4f534a,16);json.copy(out,20);out.writeUInt32LE(bin.length,20+json.length);out.writeUInt32LE(0x004e4942,24+json.length);bin.copy(out,28+json.length);return new Uint8Array(out);
}

test('Project3D parses actual GLB, serializes edits and replays after shot changes',async()=>{
 const bytes=glb();const project=createProject3D({key:'motion',revision:1,assets:[{key:'a',uri:'a.glb',sha256:createHash('sha256').update(bytes).digest('hex')}],instances:[{key:'i',asset:'a'}],shots:[
  {key:'main',fps:30,duration:4,clips:[{key:'first',instance:'i',clip:'Move',end_time:1,loop:'once'},
   {key:'second',instance:'i',clip:'Move',start_time:1,end_time:3,time_map:[[0,0],[1,.5],[2,1]],time_interpolation:'monotone'}]},
  {key:'other',fps:30,duration:4,clips:[{key:'single',instance:'i',clip:'Move',loop:'once'}]}]});
 const rt=await openThreeProject3D(parseProject3D(serializeProject3D(project)),{read:()=>bytes});
 rt.selectShot('main');assert.notEqual(rt.active_actions.get('first'),rt.active_actions.get('second'));
 const subject=rt.instances.get('i').asset_root.getObjectByName('Subject');
 for(const [t,v]of [[2,.5],[.25,.25],[2.5,.75],[0,0]]){rt.sample(t);near(subject.position.x,v);}
 rt.selectShot('other');rt.sample(3);near(subject.position.x,1);rt.sample(.25);near(subject.position.x,.25);
 rt.selectShot('main');rt.sample(2);near(subject.position.x,.5);rt.dispose();
});

test('legacy native runtime recovers once/repeat state on absolute rewind',()=>{
 const root=new T.Group(),subject=new T.Mesh(new T.BoxGeometry(),new T.MeshBasicMaterial());subject.name='Subject';root.add(subject);
 const clip=new T.AnimationClip('Move',1,[new T.NumberKeyframeTrack('Subject.position[x]',[0,1],[0,1])]);
 const rt=createThreeRuntime3D(indexThreeObject3D(root,{animations:[clip]}));rt.play('Move',{loop:'once'});
 rt.sample(2);near(subject.position.x,1);rt.sample(.25);near(subject.position.x,.25);rt.stop('Move');
 rt.play('Move',{loop:'repeat',repetitions:2,start_time:.5});rt.sample(5);rt.sample(.75);near(subject.position.x,.25);rt.dispose();
});

test('asset entry stages an animated native GLB without any old example directory',async t=>{
 const folder=await mkdtemp(join(tmpdir(),'animweaver-stage-'));
 t.after(()=>rm(folder,{recursive:true,force:true}));
 const input=join(folder,'source.glb'),bytes=glb();await writeFile(input,bytes);
 const output=join(folder,'production');await stageProductionAsset({input,out:output});
 assert.deepEqual(new Uint8Array(await readFile(join(output,'assets/source.glb'))),bytes);
 assert.match(await readFile(join(output,'production.mjs'),'utf8'),/createProduction/);
 const project=JSON.parse(await readFile(join(output,'project3d.json'),'utf8'));
 assert.equal(project.assets[0].uri,'assets/source.glb');
});
