import test from 'node:test';import assert from 'node:assert/strict';
import {repackGlbAsset3D} from '../operators/asset-repack.mjs';
import {Document,NodeIO} from '@gltf-transform/core';
function source({duplicate=false,conflict=false}={}){
 const count=duplicate?3:2,bin=Buffer.alloc(count*20),floats=new Float32Array(bin.buffer,bin.byteOffset,count*5);
 floats.set(duplicate?[0,0,1,0,0,0,99,conflict?5:0,0,0,99,1,2,3,99]:[0,1,0,0,0,99,1,2,3,99]);
 const j={asset:{version:'2.0'},scene:0,scenes:[{nodes:[0]}],nodes:[{name:'Animated'}],buffers:[{byteLength:bin.length}],
  bufferViews:[{buffer:0,byteOffset:0,byteLength:count*4},{buffer:0,byteOffset:count*4,byteLength:count*16,byteStride:16}],
  accessors:[{bufferView:0,componentType:5126,count,type:'SCALAR',min:[0],max:[1]},{bufferView:1,componentType:5126,count,type:'VEC3'}],
  animations:[{samplers:[{input:0,output:1}],channels:[{sampler:0,target:{node:0,path:'translation'}}]}]};
 const text=Buffer.from(JSON.stringify(j)),json=Buffer.alloc((text.length+3)&~3,32);text.copy(json);
 const b=Buffer.alloc(28+json.length+bin.length);b.writeUInt32LE(0x46546c67);b.writeUInt32LE(2,4);b.writeUInt32LE(b.length,8);b.writeUInt32LE(json.length,12);b.writeUInt32LE(0x4e4f534a,16);json.copy(b,20);b.writeUInt32LE(bin.length,20+json.length);b.writeUInt32LE(0x004e4942,24+json.length);bin.copy(b,28+json.length);return b;
}
test('explicit repack repairs illegal animation stride without changing animation values or source bytes',async()=>{
 const bytes=source(),before=bytes.slice(),result=await repackGlbAsset3D(bytes);
 assert.deepEqual(bytes,before);assert.ok(result.report.source_validation.numErrors>0);assert.equal(result.report.output_validation.numErrors,0);
 assert.equal(result.report.retained_animation_values_preserved,true);assert.notEqual(result.report.source_sha256,result.report.output_sha256);
 await assert.rejects(repackGlbAsset3D(new Uint8Array(5)),/complete/);
});
test('unused invalid tangents require explicit removal while vertex positions remain intact',async()=>{
 const doc=new Document(),buffer=doc.createBuffer(),positions=new Float32Array([0,0,0,1,0,0,0,1,0]);
 const pos=doc.createAccessor().setType('VEC3').setArray(positions).setBuffer(buffer);
 const tangent=doc.createAccessor().setType('VEC4').setArray(new Float32Array([0,0,0,1,0,0,0,1,0,0,0,1])).setBuffer(buffer);
 const primitive=doc.createPrimitive().setAttribute('POSITION',pos).setAttribute('TANGENT',tangent).setMaterial(doc.createMaterial());
 doc.createScene().addChild(doc.createNode().setMesh(doc.createMesh().addPrimitive(primitive)));
 const io=new NodeIO(),bytes=await io.writeBinary(doc);
 await assert.rejects(repackGlbAsset3D(bytes),/validation errors/);
 const result=await repackGlbAsset3D(bytes,{remove_unused_tangents:true});
 assert.equal(result.report.removed_unused_tangent_attributes,1);assert.equal(result.report.output_validation.numErrors,0);
 const restored=await io.readBinary(result.bytes);assert.deepEqual(restored.getRoot().listMeshes()[0].listPrimitives()[0].getAttribute('POSITION').getArray(),positions);
});
test('identical duplicate times need explicit repair; conflicting duplicates are refused',async()=>{
 await assert.rejects(repackGlbAsset3D(source({duplicate:true})),/validation errors/);
 const result=await repackGlbAsset3D(source({duplicate:true}),{duplicate_times:'identical'});
 assert.equal(result.report.removed_duplicate_keys,1);assert.equal(result.report.output_validation.numErrors,0);
 await assert.rejects(repackGlbAsset3D(source({duplicate:true,conflict:true}),{duplicate_times:'identical'}),/conflicting/);
 const selected=await repackGlbAsset3D(source({duplicate:true,conflict:true}),{duplicate_times:'last'});
 assert.equal(selected.report.conflicting_duplicate_keys,1);assert.equal(selected.report.all_source_animation_keys_preserved,false);
});
