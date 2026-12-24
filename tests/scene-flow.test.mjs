import test from 'node:test';
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {mkdir,mkdtemp,readFile,rm,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {renderProduction} from '../runtime/production-host.mjs';
import {sceneBundle,recordSeams,videoFrames} from '../runtime/cutout-host.mjs';

const run=(file,...args)=>JSON.parse(execFileSync(process.execPath,[join(import.meta.dirname,'..',file),...args],{encoding:'utf8',timeout:45000}));
const pixels=file=>execFileSync('ffmpeg',['-v','error','-i',file,'-pix_fmt','rgba','-f','rawvideo','pipe:1']);
const base={schema:1,width:48,height:48,duration:1,groups:[],layers:[],background:'bg.png',seams:[]};
const id='a'.repeat(24);

test('video samples include the last partial interval and exclude the scene endpoint',()=>{
  for(const [duration,fps,start,frames] of [
    [1.1,24,0,27], [1.1,24,0.1,24], [1.1,24,1.09,1],
    [0.28,25,0,7], [1.000000000001,24,0,25],
  ]){
    assert.equal(videoFrames(duration,fps,start),frames);
    assert.ok(start+(frames-1)/fps<duration);
    assert.ok(start+frames/fps>=duration);
    assert.throws(()=>videoFrames(duration,fps,duration),/start/);
  }
});

test('nested local time survives single shot, film, audit and editable production',async t=>{
  const dir=await mkdtemp(join(tmpdir(),'aw-flow-'));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  const parent=join(dir,'b'.repeat(24)),child=join(dir,id),out=join(dir,'frames');
  for(const [path,color] of [[child,'red'],[parent,'blue']]){
    await mkdir(path);
    await writeFile(join(path,'record.json'),JSON.stringify({kind:'cutout_scene'}));
    execFileSync('ffmpeg',['-v','error','-f','lavfi','-i','color=c='+color+':s=48x48','-frames:v','1',join(path,'bg.png')]);
  }
  await mkdir(out);
  const source=join(parent,'scene.json'),job=join(dir,'film.json');
  const layer={key:'inner',scene_id:id,parent:null,pivot:[24,24],box:[0,0,48,48],source_box:[0,0,48,48],plane_depth:0,
    local_time:{mode:'repeat',duration:1,scale:2},motion:[0,1].map(time=>({time,move:[24*time,0],rotate:0,scale:[1,1],ease:'linear'}))};
  await writeFile(join(child,'scene.json'),JSON.stringify(base));
  await writeFile(source,JSON.stringify({...base,layers:[layer]}));
  await writeFile(job,JSON.stringify({width:48,height:48,frames:3,fps:5,shots:[
    {key:'nested',frames:2,start_frame:0,source_start:0.2,spec_file:source},
    {key:'flat',frames:1,start_frame:2,source_start:0,spec_file:join(child,'scene.json')},
  ]}));
  run('runtime/render-cutout.mjs',source,dir,'.png','0.2','5');
  const film=run('runtime/render-film.mjs',job,out);
  assert.equal(film.frames,3);
  assert.deepEqual(film.shots.map(s=>s.backend),['three','canvas2d']);
  const a=pixels(join(out,'frame-000000.png')),b=pixels(join(out,'frame-000001.png'));
  assert.ok(a.equals(pixels(join(dir,'frame-000000.png'))));
  assert.ok(!a.equals(b));
  assert.ok(a[12*4]>200 && b[12*4+2]>200);
  assert.ok(pixels(join(out,'frame-000002.png'))[0]>200);
  const audit=run('runtime/audit-cutout.mjs',source,'5','5','3');
  assert.equal(audit.backend,'three');
  assert.equal(audit.max_unfilled.pixels,0);
  await assert.rejects(sceneBundle(source,{storeRoot:out}),/outside material store/);
  const {entry,directory}=run('reference-materials.mjs','init',source,'--out',join(dir,'edit'));
  await assert.rejects(readFile(join(directory,'scenes',id,'record.json')),/ENOENT/);
  await rm(child,{recursive:true});
  const edit=join(dir,'export');
  await renderProduction({entry,out:edit,width:48,height:48,frames:[6,12,21]});
  for(const [frame,expected] of [[6,a],[12,b],[21,a]])
    assert.ok(expected.equals(pixels(join(edit,'frame-'+String(frame).padStart(5,'0')+'.png'))),String(frame));
  await writeFile(join(directory,'scenes',id,'scene.json'),JSON.stringify({...base,layers:[layer]}));
  await assert.rejects(sceneBundle(join(directory,'scene.json')),/Cyclic/);
  await writeFile(source,JSON.stringify({...base,background:'../bg.png'}));
  await assert.rejects(sceneBundle(source),/PNG/);
});

test('seam summaries retain the first frame including zero',()=>{
  const counts=new Map();
  for(const frame of [0,1])recordSeams(counts,[{key:'s',status:'too_wide',span:frame+1,crossings:1}],{frame});
  assert.deepEqual(counts.get('s'),{key:'s',max_span:2,counts:{too_wide:2},crossing_frames:2,first_problem_frame:0});
});
