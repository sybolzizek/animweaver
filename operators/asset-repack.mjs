import {NodeIO} from '@gltf-transform/core';
import {ALL_EXTENSIONS} from '@gltf-transform/extensions';
import {validateBytes} from 'gltf-validator';
import {createHash} from 'node:crypto';

/** Explicit Node-only GLB reserialization. Optional removal of unused tangent attributes; no vertex fitting or texture processing. */
export async function repackGlbAsset3D(bytes,{remove_unused_tangents=false,duplicate_times='reject'}={}){
 if(!['reject','identical','last'].includes(duplicate_times))throw Error('Invalid duplicate time policy');
 const source=Uint8Array.from(bytes),view=new DataView(source.buffer);
 if(source.length<20||view.getUint32(0,true)!==0x46546c67||view.getUint32(4,true)!==2||view.getUint32(8,true)!==source.length||view.getUint32(16,true)!==0x4e4f534a)
  throw Error('Repack requires a complete binary glTF 2.0 asset');
 const size=view.getUint32(12,true);
 if(size>source.length-20)throw Error('GLB JSON chunk leaves source bytes');
 const json=JSON.parse(new TextDecoder().decode(source.subarray(20,20+size)));
 const known=new Set(ALL_EXTENSIONS.map(e=>e.EXTENSION_NAME));
 if(json.extensionsUsed?.some(name=>!known.has(name)))throw Error('Repack refuses unknown extensions that could be lost');
 if(json.buffers?.some(b=>b.uri)||json.images?.some(i=>i.uri))throw Error('Repack requires self-contained GLB resources');
 const io=new NodeIO().registerExtensions(ALL_EXTENSIONS);
 const document=await io.readBinary(source);
 let removedTangents=0;
 if(remove_unused_tangents)for(const mesh of document.getRoot().listMeshes())for(const primitive of mesh.listPrimitives()){
  const material=primitive.getMaterial();
  if(primitive.getAttribute('TANGENT')&&!material?.getNormalTexture()&&!material?.getExtension('KHR_materials_anisotropy')){
   primitive.setAttribute('TANGENT',null);removedTangents++;
  }
 }
 let removedKeys=0,conflictingKeys=0,maximumDifference=0;
 if(duplicate_times!=='reject')for(const animation of document.getRoot().listAnimations())for(const sampler of animation.listSamplers()){
  const input=sampler.getInput(),output=sampler.getOutput(),times=input.getArray(),values=output.getArray();
  const width=values.length/times.length,keep=[];
  if(!Number.isInteger(width)||width<1)throw Error('Invalid animation key layout');
  for(let i=0;i<times.length;i++){
   if(i&&times[i]===times[i-1]){
    let difference=0;for(let c=0;c<width;c++)difference=Math.max(difference,Math.abs(values[i*width+c]-values[(i-1)*width+c]));
    if(difference>0){
     if(duplicate_times==='identical')throw Error('Duplicate animation time has conflicting values; authoring decision required');
     conflictingKeys++;maximumDifference=Math.max(maximumDifference,difference);
    }
    if(duplicate_times==='last')keep[keep.length-1]=i;
    removedKeys++;
   }else{if(i&&times[i]<times[i-1])throw Error('Animation times are not ordered');keep.push(i);}
  }
  if(keep.length!==times.length){
   sampler.setInput(input.clone().setArray(new times.constructor(keep.map(i=>times[i]))));
   sampler.setOutput(output.clone().setArray(new values.constructor(keep.flatMap(i=>Array.from(values.subarray(i*width,(i+1)*width))))));
  }
 }
 const originalSamplers=document.getRoot().listAnimations().flatMap(a=>a.listSamplers()).map(s=>({input:s.getInput().getArray().slice(),output:s.getOutput().getArray().slice()}));
 const output=await io.writeBinary(document),roundtrip=await io.readBinary(output);
 const resultSamplers=roundtrip.getRoot().listAnimations().flatMap(a=>a.listSamplers());
 if(resultSamplers.length!==originalSamplers.length)throw Error('Repack changed animation sampler count');
 resultSamplers.forEach((sampler,i)=>{for(const key of ['input','output']){
  const actual=(key==='input'?sampler.getInput():sampler.getOutput()).getArray(),expected=originalSamplers[i][key];
  if(actual.length!==expected.length||actual.some((v,j)=>!Object.is(v,expected[j])))throw Error('Repack changed animation values');
 }});
 const before=await validateBytes(source,{maxIssues:100}),after=await validateBytes(output,{maxIssues:100});
 if(after.issues.numErrors)throw Error('Repacked GLB still has validation errors: '+JSON.stringify(after.issues.messages.filter(m=>m.severity===0).slice(0,5)));
 const sha=b=>createHash('sha256').update(b).digest('hex');
 return {bytes:output,report:{operation:'glTF-Transform read/write, explicit repairs only',removed_unused_tangent_attributes:removedTangents,duplicate_time_policy:duplicate_times,removed_duplicate_keys:removedKeys,
  conflicting_duplicate_keys:conflictingKeys,maximum_duplicate_component_difference:maximumDifference,source_sha256:sha(source),output_sha256:sha(output),
  source_validation:before.issues,output_validation:after.issues,retained_animation_values_preserved:true,all_source_animation_keys_preserved:removedKeys===0}};
}
