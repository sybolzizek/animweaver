import {AnimationClip,AnimationMixer,Group,LoopOnce,Matrix4,Quaternion,QuaternionKeyframeTrack,Skeleton,Vector3,VectorKeyframeTrack} from 'three';
import {clone,retarget} from 'three/addons/utils/SkeletonUtils.js';

function finite(value,label){if(!value.every(Number.isFinite))throw Error(`${label} must be finite`);}
function resolveRig(rig,label){
 if(!rig?.root?.isObject3D||!rig?.mesh?.isSkinnedMesh)throw Error(`${label} needs a native root and SkinnedMesh`);
 const nodes=new Set();rig.root.traverse(node=>nodes.add(node));
 if(!nodes.has(rig.mesh)||rig.mesh.skeleton.bones.some(bone=>!nodes.has(bone)))throw Error(`${label} root must contain its mesh and all skeleton bones`);
 const names=new Map();
 for(const bone of rig.mesh.skeleton.bones){
  if(!bone.name||names.has(bone.name))throw Error(`${label} skeleton needs unique non-empty bone names`);
  finite([...bone.position,...bone.quaternion,...bone.scale],`${label} bone ${bone.name}`);names.set(bone.name,bone);
 }
 return names;
}
function copyRig(rig){
 const copied=clone(rig.root),lookup=new Map(),visit=(a,b)=>{lookup.set(a,b);a.children.forEach((child,i)=>visit(child,b.children[i]));};
 visit(rig.root,copied);
 const view=new Group();view.add(copied);const mesh=lookup.get(rig.mesh);
 // SkeletonUtils evaluates parents before children. The private sampling
 // skeleton can be ordered without changing source skin indices or geometry.
 const depth=bone=>{let n=0;for(let p=bone.parent;p;p=p.parent)n++;return n;};
 view.skeleton=new Skeleton([...mesh.skeleton.bones].sort((a,b)=>depth(a)-depth(b)));
 const states=[];copied.traverse(node=>states.push({node,p:node.position.clone(),q:node.quaternion.clone(),s:node.scale.clone(),matrix:node.matrix.clone(),morph:node.morphTargetInfluences?.slice()}));
 const restore=()=>{
  for(const {node,p,q,s,matrix,morph}of states){node.position.copy(p);node.quaternion.copy(q);node.scale.copy(s);node.matrix.copy(matrix);if(morph)node.morphTargetInfluences.splice(0,morph.length,...morph);}
  view.updateMatrixWorld(true);
 };
 // The caller's captured reference pose is authoritative. Native pose() uses
 // inverse-bind matrices and can disagree with that reference (e.g. an A-pose).
 // This override is confined to the private, non-rendering sampling skeleton.
 view.skeleton.pose=restore;restore();
 return {view,mesh,restore,dispose(){view.skeleton.dispose();copied.traverse(node=>{if(node.isSkinnedMesh)node.skeleton.dispose();});view.clear();}};
}

/**
 * Capture an explicit correspondence between two existing native rigs.
 * bones maps TARGET bone names to SOURCE bone names. Current local poses are
 * the reference; ancestors outside each supplied root are placement only.
 * This does not create bones, weights, topology, contacts or an animation style.
 */
export function createSkeletonBinding3D({source,target,bones,hip,basis=new Quaternion()}={}){
 const sourceNames=resolveRig(source,'Source'),targetNames=resolveRig(target,'Target');
 const entries=bones instanceof Map?[...bones]:Object.entries(bones??{});
 if(!entries.length)throw Error('Skeleton binding needs explicit target-to-source bone pairs');
 const names=Object.create(null);
 for(const [to,from]of entries){
  if(!targetNames.has(to))throw Error(`Target bone does not exist: ${to}`);
  if(!sourceNames.has(from))throw Error(`Source bone does not exist: ${from}`);
  names[to]=from;
 }
 if(hip!==undefined&&!Object.hasOwn(names,hip))throw Error('The target hip must be an explicitly mapped bone');
 if(!basis?.isQuaternion||basis.lengthSq()<1e-12)throw Error('Rig basis must be a native non-zero Quaternion');
 finite(basis.toArray(),'Rig basis');
 const normalizedBasis=basis.clone().normalize(),s=copyRig(source),t=copyRig(target);s.view.quaternion.copy(normalizedBasis);s.restore();t.restore();
 const sb=new Map(s.view.skeleton.bones.map(b=>[b.name,b])),tb=new Map(t.view.skeleton.bones.map(b=>[b.name,b]));
 const offsets=Object.create(null),sourceHip=hip?sb.get(names[hip]).getWorldPosition(new Vector3()):null,targetHip=hip?tb.get(hip).getWorldPosition(new Vector3()):null;
 for(const [to,from]of entries){
  const sourceQ=sb.get(from).getWorldQuaternion(new Quaternion()),targetQ=tb.get(to).getWorldQuaternion(new Quaternion());
  offsets[to]=new Matrix4().makeRotationFromQuaternion(sourceQ.invert().multiply(targetQ));
 }
 const report=Object.freeze({mapped_bones:entries.map(([target,source])=>Object.freeze({target,source})),unmapped_target_bones:[...targetNames.keys()].filter(name=>!Object.hasOwn(names,name)),hip:hip??null,basis:normalizedBasis.toArray()});
 let disposed=false;
 return {
  report,
  /** Sample Three's upstream retargeter and return an ordinary AnimationClip. */
  retarget(clip,{fps=60,scale=1,hip_influence=new Vector3(1,1,1),trim,name=clip?.name}={}){
   if(disposed)throw Error('Skeleton binding has been disposed');
   if(!(clip instanceof AnimationClip))throw Error('Retarget needs a native AnimationClip');
   if(!Number.isFinite(clip.duration)||clip.duration<=0||!clip.tracks.length)throw Error('Source clip must have positive duration and tracks');
   if(!Number.isFinite(fps)||fps<=0||Math.round(clip.duration*fps)<2)throw Error('Retarget fps must yield at least two samples');
   if(!Number.isFinite(scale)||scale<=0)throw Error('Root-motion scale must be positive');
   if(!hip_influence?.isVector3)throw Error('Hip influence must be a native Vector3');finite(hip_influence.toArray(),'Hip influence');
   if(trim&&(!Array.isArray(trim)||trim.length!==2||!trim.every(Number.isFinite)||trim[0]<0||trim[1]>clip.duration||trim[1]<=trim[0]||Math.round(trim[1]*fps)-Math.round(trim[0]*fps)<2))throw Error('Trim must select at least two samples inside the source clip');
   s.restore();t.restore();
   const options={scale,preserveBoneMatrix:true,preserveBonePositions:true,getBoneName:bone=>names[bone.name],localOffsets:offsets,hip:hip?names[hip]:'',hipInfluence:hip_influence.clone()};
   // Preserve the target's reference placement and scale only the source's
   // displacement from its reference hip. Disabling X/Z gives in-place motion.
   if(hip)options.hipPosition=targetHip.clone().divideScalar(scale).sub(sourceHip.clone().multiply(hip_influence));
   const start=trim?.[0]??0,duration=(trim?.[1]??clip.duration)-start,count=Math.ceil(duration*fps);
   const times=Array.from({length:count},(_,i)=>i/fps).filter(time=>time<duration-1e-9);times.push(duration);
   const rotations=new Map(entries.map(([to])=>[to,[]])),positions=[];
   const mixer=new AnimationMixer(s.view),action=mixer.clipAction(clip);action.setLoop(LoopOnce,1);action.clampWhenFinished=true;action.play();
   try{
    for(const time of times){
     mixer.setTime(start+time);s.view.updateMatrixWorld(true);retarget(t.view,s.view,options);
     for(const [to]of entries)tb.get(to).quaternion.toArray(rotations.get(to),rotations.get(to).length);
     if(hip)tb.get(hip).position.toArray(positions,positions.length);
    }
    const tracks=entries.map(([to])=>new QuaternionKeyframeTrack(`.bones[${to}].quaternion`,times,rotations.get(to)));
    if(hip)tracks.push(new VectorKeyframeTrack(`.bones[${hip}].position`,times,positions));
    const result=new AnimationClip(name,duration,tracks);
    for(const track of result.tracks)if(![...track.times,...track.values].every(Number.isFinite))throw Error(`Retarget produced non-finite track: ${track.name}`);
    return result;
   }finally{mixer.stopAllAction();mixer.uncacheRoot(s.view);s.restore();t.restore();}
  },
  dispose(){if(disposed)return;disposed=true;s.dispose();t.dispose();},
 };
}
