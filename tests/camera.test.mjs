import test from 'node:test';
import assert from 'node:assert/strict';
import * as T from 'three';
import {createCameraRigController3D,createWeightedTarget3D,createTemporalPositionSampler3D} from '../runtime/three-camera-ops.mjs';
import {createScalarCurve3D} from '../runtime/three-curves.mjs';
const near=(a,b,e=1e-6)=>assert.ok(Math.abs(a-b)<e,`${a} != ${b}`);
const frame=time=>({time,frame:Math.round(time*30),fps:30,delta_time:1/30});

test('attention weights normalize, transition and skip zero-weight sources',()=>{
 const curve=createScalarCurve3D([[0,0],[2,1]],{interpolation:'monotone'});let calls=0;
 const input=[{sample:(t,out)=>out.set(0,2,0),weight:t=>1-curve.valueAt(t)},
 {sample:(t,out)=>{calls++;out.set(10,4,0);},weight:t=>curve.valueAt(t)}];
 const sample=createWeightedTarget3D(input),out=new T.Vector3();
 sample(0,out);near(out.x,0);assert.equal(calls,0);sample(1,out);near(out.x,5);near(out.y,3);
 input[0].weight=0;sample(0,out);near(out.y,2); // definition captured
 assert.throws(()=>createWeightedTarget3D([{sample:()=>{},weight:0}])(0,out),/positive/);
 assert.throws(()=>createWeightedTarget3D([{sample:()=>{},weight:-1}])(0,out),/non-negative/);
 assert.throws(()=>createWeightedTarget3D([{sample:()=>{}}])(0,out),/finite world/);
});

test('temporal taps use explicit times, suppress alternating detail, and seek without history',()=>{
 const seen=[],source=(t,out)=>{seen.push(t);return out.set(3*t+Math.cos(Math.PI*t),2*t,0);};
 const taps=[{offset:-1,weight:1},{offset:0,weight:2},{offset:1,weight:1}];
 const query=createTemporalPositionSampler3D(source,taps),out=new T.Vector3();
 query(4,out);near(out.x,12);assert.deepEqual(seen,[3,4,5]);
 taps[0].offset=100;query(0,out);near(out.x,0);query(4,out);near(out.x,12);
 assert.throws(()=>query(Infinity,out),/finite/);
});

test('camera rig evaluates independent tracks under a rotated uniformly scaled parent',()=>{
 const parent=new T.Group();parent.rotation.set(.1,.6,.2);parent.scale.setScalar(2);parent.position.set(8,4,-2);
 const camera=new T.PerspectiveCamera(50,16/9,.1,100);parent.add(camera);
 const rig=createCameraRigController3D({key:'camera',camera,position:(t,out)=>out.set(t,3,9),target:(t,out)=>out.set(0,1,0),fov:t=>40+t});
 const world=new T.Vector3(),dir=new T.Vector3();
 for(const t of [0,5,1,3,0]){rig.sample(frame(t));camera.getWorldPosition(world);near(world.distanceTo(new T.Vector3(t,3,9)),0);camera.getWorldDirection(dir);near(dir.angleTo(new T.Vector3(0,1,0).sub(world)),0);near(camera.fov,40+t);}
});

test('camera roll is reapplied, and invalid queries leave native camera unchanged',()=>{
 const camera=new T.PerspectiveCamera(50,1,.1,100);camera.position.set(1,2,3);
 const pose=()=>({p:camera.position.toArray(),q:camera.quaternion.toArray(),fov:camera.fov,up:camera.up.toArray(),projection:camera.projectionMatrix.toArray()});
 const rig=createCameraRigController3D({key:'roll',camera,position:(t,out)=>out.set(0,0,10),target:(t,out)=>out.set(0,0,0),roll:Math.PI/3});
 rig.sample(frame(0));const expected=pose();rig.sample(frame(2));assert.deepEqual(pose(),expected);
 for(const overrides of [{fov:180},{target:(t,out)=>out.set(0,0,10)},{target:()=>{}},{up:[0,0,1]}]){
  const invalid=createCameraRigController3D({key:'bad',camera,position:(t,out)=>out.set(0,0,10),target:(t,out)=>out.set(0,0,0),...overrides});
  assert.throws(()=>invalid.sample(frame(0)));assert.deepEqual(pose(),expected);
 }
 const parent=new T.Group();parent.scale.set(1,2,1);parent.add(camera);
 assert.throws(()=>rig.sample(frame(0)),/uniform/);assert.deepEqual(pose(),expected);
});
