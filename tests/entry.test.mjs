import {test} from 'node:test';
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {mkdtemp, readFile, writeFile, access, rm, readdir} from 'node:fs/promises';
import {join,resolve} from 'node:path';
import {tmpdir} from 'node:os';
import {fileURLToPath} from 'node:url';
import {Document,NodeIO} from '@gltf-transform/core';
import {renderProduction} from '../runtime/production-host.mjs';

const root=fileURLToPath(new URL('../',import.meta.url));
const cli=(...args)=>JSON.parse(execFileSync(process.execPath,[join(root,'reference-materials.mjs'),...args],{encoding:'utf8',stdio:'pipe'}));
async function fresh(t){
  const dir=await mkdtemp(join(tmpdir(),'animweaver-entry-'));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  return dir;
}
test('catalog covers shipped operators and resolves all guides',async()=>{
  const catalog=JSON.parse(await readFile(join(root,'tools.json'),'utf8'));
  const index=cli('tools');
  assert.equal(index.root,resolve(root));
  const files=new Set();
  for(const [key,value] of Object.entries(catalog)){
    assert.equal(index.areas[key],value.title);
    assert.ok(value.commands.includes(value.start.command),key);
    assert.ok(value.guides.includes(value.start.guide),key);
    assert.ok(value.start.limit && value.start.input && value.start.output,key);
    assert.deepEqual(cli('tools',key,'--brief'),{root:index.root,area:key,...value.start});
    assert.ok(value.example.code && value.input && value.output);
    assert.ok(value.next.every(area=>Object.hasOwn(catalog,area)));
    for(const path of [...value.guides,...value.modules]){
      await access(join(root,path));files.add(path);
    }
  }
  for(const file of await readdir(join(root,'operators'))){
    if(/\.(py|mjs)$/.test(file))assert.ok(files.has('operators/'+file),file);
  }
  assert.deepEqual(cli('tools','body'),{root:index.root,area:'body',...catalog.body});
  assert.throws(()=>cli('tools','invalid'));
});
test('user profile resolves authoring paths without changing the project',async t=>{
  const dir=await fresh(t),config=join(dir,'user','config.json');
  const run=(...args)=>JSON.parse(execFileSync(process.execPath,[join(root,'reference-materials.mjs'),...args],
    {env:{...process.env,ANIMWEAVER_CONFIG:config},encoding:'utf8',stdio:'pipe'}));
  assert.deepEqual(run('configure').config,{});
  assert.equal(run('configure','--lab',dir).config.lab,dir);
  assert.throws(()=>run('configure','--lab',config));
  assert.equal(run('configure').config.lab,dir);
});
test('blank and image projects preserve input, refuse collisions and render artwork',async t=>{
  const dir=await fresh(t),image=join(dir,'input with spaces.svg');
  const svg='<svg xmlns="http://www.w3.org/2000/svg" width="50" height="50"><rect width="50" height="50" fill="red"/></svg>';
  await writeFile(image,svg);
  const blank=cli('init','--out',join(dir,'blank'));
  assert.equal(blank.source,null);
  const shot=cli('init',image,'--out',join(dir,'图片'));
  assert.throws(()=>cli('init','--out',shot.directory));
  assert.equal(await readFile(join(shot.directory,shot.source),'utf8'),svg);
  const result=await renderProduction({entry:shot.entry,out:join(dir,'png'),width:96,height:96,frames:[0]});
  assert.equal(result.frame_count,180);
  assert.equal(result.stills[0].transparent_fraction,0);
  assert.ok(result.stills[0].mean_luma<.5);
});
test('animated canvas supports out-of-order seeking and video export',async t=>{
  const dir=await fresh(t),entry=join(dir,'draw.mjs');
  await writeFile(entry,`import {createCanvasSession} from "animweaver/three-render-session.mjs";
    import {createSoftboxStudio3D} from "animweaver/operators/studio.mjs";
    import "animweaver/operators/project-assets.mjs";
    export function createProduction({canvas}){
      if (typeof createSoftboxStudio3D !== 'function') throw Error('Missing studio operator');
      const ctx=canvas.getContext('2d');
      return {session:createCanvasSession({canvas,fps:24,frameCount:6,async draw({frame}){
        await Promise.resolve();
        ctx.fillStyle=frame%2?'white':'black';ctx.fillRect(0,0,canvas.width,canvas.height);
      }})};
    }`);
  const report=await renderProduction({entry,out:join(dir,'video'),width:96,height:64,frames:[5,0],start:1,end:5,video:true});
  assert.equal(report.sequence.frames,4);
  assert.ok(report.stills[0].mean_luma>report.stills[1].mean_luma);
});
test('GLB init and legacy asset use the same native project path',async t=>{
  const dir=await fresh(t),file=join(dir,'subject.glb');
  const doc=new Document(),buffer=doc.createBuffer();
  const positions=doc.createAccessor().setType('VEC3').setArray(new Float32Array([0,0,0,1,0,0,0,1,0])).setBuffer(buffer);
  const mesh=doc.createMesh().addPrimitive(doc.createPrimitive().setAttribute('POSITION',positions));
  doc.createScene().addChild(doc.createNode().setMesh(mesh));
  await writeFile(file,await new NodeIO().writeBinary(doc));
  const shot=cli('init',file,'--out',join(dir,'new'));
  const legacy=cli('asset',file,'--out',join(dir,'old'));
  assert.deepEqual(await readFile(shot.entry),await readFile(legacy.entry));
  assert.deepEqual(await readFile(file),await readFile(join(shot.directory,'assets','subject.glb')));
  const result=await renderProduction({entry:shot.entry,out:join(dir,'model'),width:128,height:128,frames:[1]});
  assert.equal(result.stills.length,1);
});
test('source takes are staged as separate timed shots, including unnamed takes',async t=>{
  const dir=await fresh(t),file=join(dir,'takes.glb');
  const doc=new Document(),buffer=doc.createBuffer();
  const data=(type,values)=>doc.createAccessor().setType(type).setArray(new Float32Array(values)).setBuffer(buffer);
  const positions=data('VEC3',[0,0,0,1,0,0,0,1,0]);
  const node=doc.createNode('Walker').setMesh(doc.createMesh().addPrimitive(doc.createPrimitive().setAttribute('POSITION',positions)));
  doc.createScene().addChild(node);
  for(const [name,end] of [['Walk',1],['',.5]]){
    const sampler=doc.createAnimationSampler().setInput(data('SCALAR',[0,end])).setOutput(data('VEC3',[0,0,0,end,0,0]));
    const channel=doc.createAnimationChannel().setTargetNode(node).setTargetPath('translation').setSampler(sampler);
    doc.createAnimation(name).addSampler(sampler).addChannel(channel);
  }
  await new NodeIO().write(file,doc);
  const shot=cli('init',file,'--out',join(dir,'takes'));
  const {shots}=JSON.parse(await readFile(join(shot.directory,'project3d.json'),'utf8'));
  assert.deepEqual(shots.map(s=>[s.fps,s.duration,s.clips.length,s.clips[0].clip]),[[30,1,1,'Walk'],[30,.5,1,'1']]);
  const preview=await renderProduction({entry:shot.entry,out:join(dir,'preview'),width:96,height:96,frames:[0,29]});
  assert.equal(preview.frame_count,30);
});
