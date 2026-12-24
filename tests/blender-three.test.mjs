import {test} from 'node:test';
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {mkdtemp, readFile, writeFile, rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {Vector3} from 'three';
import {parseThreeGltf3D,createThreeRuntime3D,disposeThreeAsset3D} from '../runtime/three-runtime.mjs';

import {stageProductionAsset} from '../runtime/production-assets.mjs';
import {serveProduction} from '../runtime/production-host.mjs';
import {launchBrowser} from '../runtime/cutout-host.mjs';

const blender=process.env.ANIMWEAVER_BLENDER;
test('Blender FK, cloth, baked GLB and Three agree at every sample', {skip:!blender},async t=>{
  const dir=await mkdtemp(join(tmpdir(),'aw-interop-'));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  execFileSync(blender,['--background','--factory-startup','--python-exit-code','1',
    '--python',join(import.meta.dirname,'check_full_body.py'),'--',dir],{timeout:90000,encoding:'utf8'});
  const {fps,xyz}=JSON.parse(await readFile(join(dir,'samples.json'),'utf8'));
  const asset=await parseThreeGltf3D(await readFile(join(dir,'garment.glb')));
  const runtime=createThreeRuntime3D(asset);
  try{
    runtime.play('0',{loop:'once'});
    const mesh=asset.root.getObjectByProperty('isMesh',true);
    assert.ok(mesh.morphTargetInfluences.length);
    for(const frame of [...xyz.keys(),1,0]){
      runtime.sample(frame/fps);
      // GLB is Y-up and the exporter may reorder or duplicate vertices.
      const points=Array.from({length:mesh.geometry.attributes.position.count},
        (_,i)=>mesh.localToWorld(mesh.getVertexPosition(i,new Vector3())));
      for(const [x,y,z] of xyz[frame]){
        const want=new Vector3(x,z,-y);
        const distance=Math.min(...points.map(p=>p.distanceTo(want)));
        assert.ok(distance<1e-5,'frame '+frame+' vertex error '+distance);
      }
    }
  }finally{runtime.dispose();disposeThreeAsset3D(asset);}
});

test('assembled character inherits PBR, textures and synchronized motion through init and preview',{skip:!blender},async t=>{
  const dir=await mkdtemp(join(tmpdir(),'aw-actor-'));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  execFileSync(blender,['--background','--factory-startup','--python-exit-code','1',
    '--python',join(import.meta.dirname,'check_character_flow.py'),'--',dir],{timeout:90000,encoding:'utf8'});
  const cli=(...args)=>JSON.parse(execFileSync(process.execPath,[join(import.meta.dirname,'../reference-materials.mjs'),...args],{cwd:dir,encoding:'utf8',stdio:'pipe'}));
  const body=cli('inspect','body.blend');
  assert.ok(body.objects.find(o=>o.name==='Body').bones.includes('neck'));
  assert.equal(body.objects.find(o=>o.name==='Torso').rig,'Body');
  const recipe=cli('tools','body').bindings;
  await writeFile(join(dir,'bindings.json'),JSON.stringify(recipe));
  const assembled=cli('assemble','body.blend','--parts','bindings.json','--out','assembled');
  assert.deepEqual(assembled.frames,[5,9]);
  assert.equal(assembled.parts.length,6);
  assert.equal(cli('inspect',assembled.glb).shots[0].fps,24);
  assert.deepEqual(cli('inspect',assembled.directory).parts,assembled.parts);
  assert.ok(cli('inspect',assembled.blend).objects.some(o=>o.name==='Strands'&&o.part==='groom'));
  assert.throws(()=>cli('assemble','body.blend','--parts','bindings.json','--out','assembled'));
  const shot=await stageProductionAsset({input:join(dir,'character.glb'),out:join(dir,'shot')});
  assert.equal(shot.parts.length,6);
  assert.ok(shot.materials.some(m=>m.approximation==='hair_to_pbr'));
  assert.ok(shot.materials.some(m=>m.approximation==='gamma_to_base_color'));
  assert.ok(shot.materials.some(m=>m.approximation==='transparent_gloss_to_alpha'));
  const reference=JSON.parse(await readFile(join(dir,'source.json'),'utf8'));
  const host=await serveProduction({entry:shot.entry,width:120,height:120});
  let browser;
  try{
    browser=await launchBrowser();
    const page=await browser.newPage();
    const error=new Promise((_,reject)=>page.once('pageerror',reject));
    error.catch(()=>{});
    await page.goto(host.url);
    await Promise.race([error,page.waitForFunction(()=>window.animweaverProduction,null,{timeout:20000})]);
    const checks=await page.evaluate(async reference=>{
      const {Vector3}=await import('three');
      const {isolateThreeInstanceMaterials3D}=await import('animweaver/three-material-ops.mjs');
      const {exportThreeInstanceGLB3D}=await import('animweaver/three-project-runtime.mjs');
      const {session}=window.animweaverProduction.production;
      const {runtime,fps,frame_count}=session.shot.context;
      const {parts}=runtime.instances.get('subject');
      const shirt=parts.get('shirt')[0],trim=parts.get('trim')[0],body=parts.get('body')[0];
      const finish=body.material,cloth=shirt.material;
      const edit=isolateThreeInstanceMaterials3D(runtime,{instance:'subject',parts:['trim']});
      edit.apply(m=>m.roughness=0.22);
      const isolated=finish===body.material && finish!==trim.material && trim.material.roughness===0.22;
      const binary=await exportThreeInstanceGLB3D(runtime.instances.get('subject'));
      edit.dispose();
      const errors={};
      for(const frame of [0,4,2,1,3,0]){
        await session.renderFrame(frame);
        for(const meshes of parts.values())for(const mesh of meshes){
          const name=mesh.userData.aw_source;
          const points=[];
          mesh.traverse(m=>{
            if(m.isMesh)for(let i=0;i<m.geometry.attributes.position.count;i++)
              points.push(m.localToWorld(m.getVertexPosition(i,new Vector3())));
          });
          for(const [x,y,z] of reference[name][frame]){
            const v=new Vector3(x,z,-y);
            errors[name]=Math.max(errors[name]??0,Math.min(...points.map(p=>p.distanceTo(v))));
          }
        }
      }
      const face=name=>parts.get('face').find(m=>m.userData.aw_source===name);
      const iris=face('Face').children.find(m=>m.material?.map);
      const film=face('Lower').material;
      return {binary:[...new Uint8Array(binary)],fps,frame_count,errors,isolated,shared:trim.material===finish,
        iris:iris.material.map.image.width,uv:iris.material.map.channel,film:film.opacity,blend:film.transparent,
        tint:finish.color.toArray(),dye:cloth.map?.image.width,roughness:cloth.roughness,
        metallic:cloth.metalness,groom:parts.get('groom')[0].material.roughness};
    },reference);
    assert.equal(checks.frame_count,5);
    assert.equal(checks.fps,24);
    assert.ok(checks.isolated&&checks.shared);
    assert.equal(checks.dye,2);
    assert.equal(checks.iris,2);
    assert.equal(checks.uv,1);
    assert.ok(checks.blend&&Math.abs(checks.film-.025)<1e-5);
    assert.ok(Math.abs(checks.roughness-.61)<1e-5 && Math.abs(checks.metallic-.15)<1e-5);
    assert.ok(Math.abs(checks.groom-.51)<1e-5 && Math.abs(checks.tint[1]-.05)<1e-5);
    assert.equal(Object.keys(checks.errors).length,6);
    for(const [part,distance] of Object.entries(checks.errors))assert.ok(distance<1e-5,part+' '+distance);
    await writeFile(join(dir,'return.glb'),Buffer.from(checks.binary));
    execFileSync(blender,['--background','--factory-startup','--python-exit-code','1',
      '--python',join(import.meta.dirname,'check_character_flow.py'),'--',dir,'--return'],{timeout:90000,encoding:'utf8'});
    assert.equal(await readFile(join(dir,'roundtrip.ok'),'utf8'),'passed');
  }finally{await browser?.close();await host.close();}
});
