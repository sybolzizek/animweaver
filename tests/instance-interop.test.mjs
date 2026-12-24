import test from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp,readFile,rm,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {Document,NodeIO} from '@gltf-transform/core';
import {stageProductionAsset} from '../runtime/production-assets.mjs';
import {parseProject3D,serializeProject3D} from '../runtime/project-3d.mjs';
import {openThreeProject3D,exportThreeInstanceGLB3D} from '../runtime/three-project-runtime.mjs';
import {resolveThreeClipRef3D} from '../runtime/three-refs.mjs';
import {inspectThreeMaterialSharing3D,isolateThreeInstanceMaterials3D} from '../runtime/three-material-ops.mjs';

async function fixture(t,carrier,names){
  const dir=await mkdtemp(join(tmpdir(),'aw-instances-'));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  const doc=new Document(),buffer=doc.createBuffer();
  const data=(type,values)=>doc.createAccessor().setType(type).setArray(new Float32Array(values)).setBuffer(buffer);
  const triangle=doc.createPrimitive().setAttribute('POSITION',data('VEC3',[0,0,0,1,0,0,0,1,0]))
    .setMaterial(doc.createMaterial().setRoughnessFactor(.8));
  const jacket=doc.createNode('Jacket').setMesh(doc.createMesh().addPrimitive(triangle));
  const node=doc.createNode(carrier).addChild(jacket);
  doc.createScene().addChild(node);
  for(const [index,name] of names.entries()){
    const sampler=doc.createAnimationSampler().setInput(data('SCALAR',[0,1]))
      .setOutput(data('VEC3',[0,0,0,index+1,0,0]));
    const channel=doc.createAnimationChannel().setTargetNode(node).setTargetPath('translation').setSampler(sampler);
    doc.createAnimation(name).addSampler(sampler).addChannel(channel);
  }
  const bytes=await new NodeIO().writeBinary(doc);
  const input=join(dir,'model.glb'),out=join(dir,'shot');
  await writeFile(input,bytes);
  await stageProductionAsset({input,out});
  const project=parseProject3D(await readFile(join(out,'project3d.json'),'utf8'));
  project.instances.push({key:'child',asset:'subject',parent:'subject'});
  const runtime=await openThreeProject3D(parseProject3D(serializeProject3D(project)),{read:()=>bytes});
  t.after(()=>runtime.dispose());
  const mesh=key=>runtime.instances.get(key).asset_root.getObjectByName('Jacket');
  return {runtime,main:mesh('subject'),child:mesh('child')};
}

test('unnamed glTF targets bind to each clone for playback, references and GLB export',async t=>{
  const {runtime,main,child}=await fixture(t,'',['Walk']);
  const instance=runtime.instances.get('subject');
  const source=instance.source.root.getObjectByName('Jacket').parent;
  assert.equal(new Set([source.uuid,main.parent.uuid,child.parent.uuid]).size,3);
  const shot=runtime.project.shots[0];
  shot.clips[0].tracks=[source.uuid+'.position'];
  shot.clips.push({key:'other',instance:'child',clip:'Walk',time_scale:.5});
  runtime.selectShot(shot.key);
  for(const time of [.75,.25]){
    runtime.sample(time);
    assert.deepEqual([main.parent.position.x,child.parent.position.x,source.position.x],[time,time/2,0]);
  }
  const bound=resolveThreeClipRef3D(runtime,{instance:'child',clip:'Walk'});
  assert.equal(bound.tracks[0].name,child.parent.uuid+'.position');
  // GLTFExporter uses the browser FileReader API for binary buffers.
  if(!globalThis.FileReader){
    globalThis.FileReader=class {
      async readAsArrayBuffer(blob){this.result=await blob.arrayBuffer();this.onloadend();}
    };
    t.after(()=>{delete globalThis.FileReader;});
  }
  const doc=await new NodeIO().readBinary(new Uint8Array(await exportThreeInstanceGLB3D(instance)));
  const [channel]=doc.getRoot().listAnimations()[0].listChannels();
  assert.equal(channel.getTargetPath(),'translation');
  assert.equal(channel.getTargetNode().listChildren()[0].getName(),'Jacket');
  assert.equal(instance.source.animations[0].tracks[0].name,source.uuid+'.position');
});

test('staged takes disambiguate numeric names, duplicate names and unnamed clips',async t=>{
  const names=['','0','3','','Walk','Walk','5','animation_0'];
  const {runtime,main}=await fixture(t,'Carrier',names);
  const {shots}=runtime.project;
  assert.deepEqual(shots.map(s=>s.clips[0].clip),[0,'0','3',3,'Walk',5,'5','7']);
  for(const [index,shot] of shots.entries()){
    runtime.selectShot(shot.key);
    runtime.sample(.5);
    assert.equal(main.parent.position.x,(index+1)/2);
    const clip=resolveThreeClipRef3D(runtime,shot.clips[0]);
    assert.equal(clip,runtime.assets.get('subject').animations[index]);
  }
  for(const invalid of [-1,.5,Number.MAX_SAFE_INTEGER+1,null,' ']){
    const copy=structuredClone(runtime.project);
    copy.shots[0].clips[0].clip=invalid;
    assert.throws(()=>serializeProject3D(copy),/source/);
  }
  assert.throws(()=>resolveThreeClipRef3D(runtime,{instance:'subject',clip:names.length}),/does not exist/);
});

test('material isolation and ownership stop at nested instance boundaries',async t=>{
  const {runtime,main,child}=await fixture(t,'Carrier',[]);
  const original=child.material;
  const inspect=key=>inspectThreeMaterialSharing3D(runtime,key);
  for(const nodes of [undefined,[{instance:'subject'}]]){
    assert.equal(inspect('subject').cross_instance_shared_materials,1);
    const layer=isolateThreeInstanceMaterials3D(runtime,{instance:'subject',nodes});
    layer.apply(material=>material.roughness=.16);
    assert.equal(main.material.roughness,.16);
    assert.equal(child.material,original);
    assert.equal(child.material.roughness,.8);
    for(const instance of ['subject','child']){
      assert.deepEqual(inspect(instance),{instance,materials:1,cross_instance_shared_materials:0});
    }
    layer.dispose();
    assert.equal(main.material,original);
  }
});
