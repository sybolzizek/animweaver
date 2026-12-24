import test from 'node:test';
import assert from 'node:assert/strict';
import * as T from 'three';
import {createScalarCurve3D} from '../runtime/three-curves.mjs';
import {createThreeTrajectory3D,createThreeTrajectorySample3D} from '../runtime/three-trajectory.mjs';
import {createThreeMotionSequence3D} from '../runtime/three-motion.mjs';
import {createProject3D,parseProject3D,serializeProject3D} from '../runtime/project-3d.mjs';
const near=(a,b,e=1e-6)=>assert.ok(Math.abs(a-b)<e,`${a} != ${b}`);
const v=(x,y,z)=>new T.Vector3(x,y,z);
const mono=keys=>createScalarCurve3D(keys,{interpolation:'monotone'});

test('nonuniform scalar curves are C1, preserve extrema, holds and owned keys',()=>{
 const keys=[[0,0],[.2,1],[2,3],[3,3],[4,1]],curve=mono(keys),h=1e-6;
 for(const t of [.2,2,3]) near((curve.valueAt(t)-curve.valueAt(t-h))/h,(curve.valueAt(t+h)-curve.valueAt(t))/h,1e-4);
 for(let i=0;i<keys.length-1;i++) for(let j=0;j<=100;j++){
  const value=curve.valueAt(keys[i][0]+(keys[i+1][0]-keys[i][0])*j/100);
  assert.ok(value>=Math.min(keys[i][1],keys[i+1][1])-1e-12 && value<=Math.max(keys[i][1],keys[i+1][1])+1e-12);
 }
 near(curve.derivativeAt(2.5),0);near(curve.derivativeAt(-1),0);near(curve.valueAt(99),1);
 keys[0][1]=100;near(curve.valueAt(0),0);
 near(createScalarCurve3D([[4,7]]).valueAt(-9),7);near(createScalarCurve3D([[4,7]]).derivativeAt(4),0);
 assert.throws(()=>mono([[0,1],[0,2]]));assert.throws(()=>curve.valueAt(Infinity));
});

test('trajectory uses distance, clamps outside the rail, reverses and holds without frame history',()=>{
 const line=new T.LineCurve3(v(0,0,0),v(10,0,0));
 const rail=createThreeTrajectory3D({curve:line,distance:mono([[0,-1],[1,0],[2,7],[3,7],[4,2],[5,12]])});
 const expected=rail.sample(1.5);line.v2.set(200,0,0); // private native curve snapshot
 const out=createThreeTrajectorySample3D();
 for(const t of [5,2.5,0,3.5,4,1.5]){
  rail.sample(t,out);near(out.position.x,out.distance);near(out.velocity.x,out.speed);
  near(out.tangent.length(),1);near(out.up.dot(out.tangent),0);near(out.right.dot(out.up),0);
 }
 assert.deepEqual(out.position,expected.position);near(rail.length,10);
 near(rail.sample(0).speed,0);near(rail.sample(2.5).speed,0);assert.ok(rail.sample(3.5).speed<0);near(rail.sample(5).speed,0);
 near(v(0,0,1).applyQuaternion(out.quaternion).distanceTo(out.tangent),0);
});

test('spatial speed matches numerical velocity on a curved rail; vertical frames do not flip',()=>{
 const path=new T.CatmullRomCurve3([v(0,0,0),v(0,3,0),v(.1,7,.2),v(4,10,2),v(9,10,5)]);
 const length=path.getLength(),rail=createThreeTrajectory3D({curve:path,distance:mono([[0,0],[2,length*.3],[5,length]]),divisions:4096});
 let previous;
 for(let i=1;i<200;i++){
  const t=i*5/200,p=rail.sample(t),a=rail.sample(t-1e-4),b=rail.sample(t+1e-4);
  const velocity=b.position.clone().sub(a.position).divideScalar(2e-4);
  near(velocity.distanceTo(p.velocity),0,.03);near(p.up.length(),1);
  if(previous)assert.ok(previous.up.dot(p.up)>.95,'transported up must not abruptly flip');previous=p;
 }
});

test('closed transported frames meet at the seam and wrap negative distances',()=>{
 const path=new T.CatmullRomCurve3([v(4,0,0),v(0,3,4),v(-4,0,0),v(0,-1,-4)],true);
 const length=path.clone().getLengths(2048).at(-1);
 const rail=createThreeTrajectory3D({curve:path,closed:true,divisions:2048,distance:createScalarCurve3D([[0,-length],[1,0],[2,length]])});
 const a=rail.sample(1-1e-7),b=rail.sample(1+1e-7);
 assert.ok(a.up.dot(b.up)>.99999);assert.ok(a.position.distanceTo(b.position)<1e-4);
 assert.ok(rail.sample(0).position.distanceTo(rail.sample(1).position)<1e-6);
 assert.throws(()=>createThreeTrajectory3D({curve:new T.LineCurve3(v(0,0,0),v(1,0,0)),closed:true,distance:mono([[0,0],[1,1]])}),/endpoints/);
 assert.throws(()=>createThreeTrajectory3D({curve:new T.LineCurve3(v(0,0,0),v(0,0,0)),distance:mono([[0,0],[1,1]])}),/length/);
});

test('smooth edits reach native mixer and serialize; legacy defaults remain linear',()=>{
 const root=new T.Object3D(),clip=new T.AnimationClip('Move',3,[new T.NumberKeyframeTrack('.position[x]',[0,3],[0,3])]);
 const time_map=[[0,0],[1,1],[2,3]],curve=mono(time_map);
 const seq=createThreeMotionSequence3D(root,[{key:'a',clip,time_map,time_interpolation:'monotone',weight_curve:[[0,1],[1,.5],[2,0]],weight_interpolation:'monotone'}]);
 const h=1e-5,a=seq.sample(1-h)[0].source_time,b=seq.sample(1)[0].source_time,c=seq.sample(1+h)[0].source_time;
 near((b-a)/h,(c-b)/h,1e-4);near(seq.sample(.5)[0].source_time,curve.valueAt(.5));seq.dispose();
 const linear=createThreeMotionSequence3D(root,[{key:'a',clip,time_map}]);near(linear.sample(.5)[0].source_time,.5);linear.dispose();
 const project=createProject3D({key:'p',revision:1,assets:[{key:'a',uri:'x.glb',sha256:'a'.repeat(64)}],instances:[{key:'i',asset:'a'}],shots:[{key:'s',fps:30,duration:2,clips:[{key:'a',instance:'i',clip:'Move',time_map,time_interpolation:'monotone'}]}]});
 assert.equal(parseProject3D(serializeProject3D(project)).shots[0].clips[0].time_interpolation,'monotone');
 assert.throws(()=>createThreeMotionSequence3D(root,[{key:'a',clip,time_interpolation:'monotone'}]),/corresponding/);
 assert.throws(()=>createThreeMotionSequence3D(root,[{key:'a',clip,time_map,time_interpolation:'cubic'}]),/valid/);
});
