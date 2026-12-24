import {readFile,realpath,writeFile} from 'node:fs/promises';
import {existsSync} from 'node:fs';
import {createRequire} from 'node:module';
import {dirname,join,resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {sceneBackend} from './cutout-timeline.mjs';

const here=dirname(fileURLToPath(import.meta.url));
const deps=process.env.REFERENCE_BROWSER_DEPS;
const runtime=createRequire(deps?join(resolve(deps),'_cutout_resolver.cjs'):import.meta.url);

export function launchBrowser(executablePath){
  const {chromium}=runtime('playwright-core');
  executablePath ||= process.env.REFERENCE_BROWSER_EXECUTABLE || [
    'C:/Program Files/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
    chromium.executablePath(),
  ].find(existsSync);
  return chromium.launch({executablePath,headless:true,args:['--enable-unsafe-swiftshader']});
}

// Only files referenced by the scene cross from the material store into a project.
export async function sceneBundle(input,{storeRoot}={}){
  const root=await realpath(input);
  const store=dirname(dirname(root));
  const files=new Map();
  async function local(dir,name){
    const file=await realpath(join(dir,name));
    if(dirname(file)!==dir)throw Error('Scene resource leaves its bundle');
    return file;
  }
  async function collect(file,prefix,ancestors){
    const dir=dirname(file);
    const spec=JSON.parse(await readFile(file,'utf8'));
    if(spec.schema!==1||!Array.isArray(spec.layers)||!Array.isArray(spec.groups)||
       ![spec.width,spec.height].every(x=>Number.isInteger(x)&&x>0)||
       !Number.isFinite(spec.duration)||spec.duration<=0)throw Error('Invalid cutout scene');
    files.set(prefix+'scene.json',file);
    const images=[spec.background,spec.backing,...spec.layers.map(x=>x.file),...(spec.seams??[]).map(x=>x.file)];
    for(const image of new Set(images.filter(Boolean))){
      if(!/^[A-Za-z0-9_-]+\.png$/.test(image))throw Error('Invalid scene PNG filename');
      files.set(prefix+image,await local(dir,image));
    }
    for(const {scene_id:id} of spec.layers){
      if(!id)continue;
      if(!/^[0-9a-f]{24}$/.test(id))throw Error('Invalid scene source ID');
      if(ancestors.includes(id))throw Error('Cyclic scene source dependency at '+id);
      const child='scenes/'+id+'/';
      if(files.has(child+'scene.json'))continue;
      // Staged bundles use a nested directory. MCP stores use sibling material IDs.
      const staged=join(dirname(root),'scenes');
      let childDir;
      if(existsSync(join(staged,id))){
        const container=await local(dirname(root),'scenes');
        childDir=await local(container,id);
      }else{
        if(storeRoot && store!==await realpath(storeRoot))throw Error('Child scene outside material store');
        childDir=await local(store,id);
        const record=JSON.parse(await readFile(await local(childDir,'record.json'),'utf8'));
        if(record.kind!=='cutout_scene')throw Error('Invalid child scene record');
      }
      await collect(await local(childDir,'scene.json'),child,[...ancestors,id]);
    }
    return spec;
  }
  const spec=await collect(root,'',[]);
  return {spec,files,backend:sceneBackend(spec)};
}

export async function openScenePage(browser,bundle,backend='auto'){
  if(backend==='auto')backend=bundle.backend;
  const assets=new Map();
  for(const [name,path] of bundle.files){
    assets.set('/'+name,{path,contentType:name.endsWith('.png')?'image/png':'application/json'});
  }
  for(const name of ['cutout-layer','cutout-scene','cutout-timeline','scene-evaluate','cutout-mesh','cutout-shadows','cutout-seams','three-scene']){
    assets.set('/'+name+'.mjs',{path:join(here,name+'.mjs'),contentType:'text/javascript'});
  }
  if(backend==='three'){
    const dir=dirname(runtime.resolve('three'));
    for(const name of ['three.module.js','three.core.js'])
      assets.set('/'+name,{path:join(dir,name),contentType:'text/javascript'});
  }
  const host='http://cutout.invalid';
  const page=await browser.newPage();
  try{
    await page.route('**/*',route=>{
      const url=new URL(route.request().url());
      if(url.origin!==host)return route.abort();
      if(url.pathname==='/')return route.fulfill({contentType:'text/html',body:'<!doctype html>'});
      const asset=assets.get(url.pathname);
      return asset?route.fulfill(asset):route.abort();
    });
    await page.goto(host);
    await page.evaluate(async backend=>{
      const {openSceneLayer}=await import('/cutout-layer.mjs');
      window.layer=await openSceneLayer('/scene.json',{backend});
    },backend);
    return page;
  }catch(error){
    await page.close();
    throw error;
  }
}

export function recordSeams(report,seams,{time,frame,audit=false}){
  for(const seam of seams){
    const row=report.get(seam.key)??{key:seam.key,max_span:0,counts:{}};
    row.max_span=Math.max(row.max_span,seam.span??0);
    row.counts[seam.status]=(row.counts[seam.status]??0)+1;
    const field=audit?'crossing_samples':'crossing_frames';
    if(seam.crossings)row[field]=(row[field]??0)+1;
    if(seam.status==='too_wide'){
      if(frame===undefined)row.first_problem_at??=time;
      else row.first_problem_frame??=frame;
    }
    report.set(seam.key,row);
  }
}

// Keep in sync with render_io.video_frames. Resolve boundary rounding using the
// same sample time as renderFrames, including the source offset.
export function videoFrames(duration,fps,start=0){
  if(!Number.isInteger(fps)||fps<1||fps>120)throw Error('Video fps must be an integer from 1 to 120');
  if(!Number.isFinite(duration)||!Number.isFinite(start)||start<0||start>=duration)
    throw Error('Video start must be within a finite scene duration');
  const whole=Math.floor((duration-start)*fps);
  if(!Number.isSafeInteger(whole))throw Error("Video frame count exceeds the browser's integer range");
  return whole+Number(start+whole/fps<duration);
}

export async function renderFrames(browser,bundle,out,{frames,fps,start=0,offset=0,film=false,opaque=true,backend}){
  const page=await openScenePage(browser,bundle,backend);
  const report=new Map();
  let last;
  try{
    for(let i=0;i<frames;i++){
      const time=start+i/fps;
      const {data,seams}=await page.evaluate(({time,opaque})=>{
        const {scene,sample}=window.layer;
        const canvas=sample(time);
        if(opaque){
          const empty=window.layer.missing();
          if(empty)throw Error('Frame at '+time.toFixed(3)+'s has '+empty+' non-opaque pixels. Add backing before export.');
        }
        return {data:canvas.toDataURL().split(',')[1],seams:scene.seamStatus()};
      },{time,opaque});
      last=seams;
      recordSeams(report,seams,{time,frame:film?i:undefined});
      await writeFile(join(out,'frame-'+String(offset+i).padStart(6,'0')+'.png'),Buffer.from(data,'base64'),{flag:film?'wx':'w'});
    }
    return opaque?[...report.values()]:last;
  }finally{await page.close();}
}
