import {createServer} from 'node:http';
import {readFile, realpath, mkdir, writeFile} from 'node:fs/promises';
import {existsSync} from 'node:fs';
import {dirname, resolve, join, sep, extname, relative, isAbsolute} from 'node:path';
import {fileURLToPath} from 'node:url';
import {createRequire} from 'node:module';
import {spawn} from 'node:child_process';
import {once} from 'node:events';

const kit = dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const mime = {'.mjs':'text/javascript','.js':'text/javascript','.json':'application/json',
  '.glb':'model/gltf-binary','.gltf':'model/gltf+json','.bin':'application/octet-stream',
  '.png':'image/png','.jpg':'image/jpeg','.jpeg':'image/jpeg','.webp':'image/webp',
  '.ktx2':'image/ktx2','.wasm':'application/wasm','.hdr':'application/octet-stream','.wav':'audio/wav'};
async function dependencyRoot(name){
  let directory=dirname(require.resolve(name));
  for(;;){
    try{if(JSON.parse(await readFile(join(directory,'package.json'),'utf8')).name===name)return directory;}catch{}
    const parent=dirname(directory);if(parent===directory)throw Error('Cannot locate dependency '+name);directory=parent;
  }
}
const shell = (entry, width, height) => `<!doctype html><html lang="en"><meta charset="utf-8">
<title>AnimWeaver preview</title><style>html,body{margin:0;background:#17191c;color:#ddd;font:13px system-ui;height:100%}body{display:flex;flex-direction:column}canvas{display:block;min-height:0;flex:1;width:100%;object-fit:contain}footer{display:flex;gap:12px;align-items:center;padding:12px 20px}input{flex:1}button{background:#33373d;color:inherit;border:1px solid #555;border-radius:5px;padding:5px 12px}output{min-width:130px}</style>
<script type="importmap">{"imports":{"three":"/vendor/three/build/three.module.js","three/addons/":"/vendor/three/examples/jsm/","three-mesh-bvh":"/vendor/bvh/src/index.js","meshoptimizer":"/vendor/meshoptimizer/index.js","animweaver/":"/kit/"}}</script>
<canvas width="${width}" height="${height}"></canvas><footer><button id="play">Play</button><input id="seek" type="range" min="0" value="0"><output id="time"></output></footer>
<script type="module">
const {createProduction}=await import(${JSON.stringify(entry)});
const production=await createProduction({canvas:document.querySelector('canvas'),width:${width},height:${height}});
const session=production.session;
if(!session?.renderFrame||!session.shot?.context)throw Error('createProduction must return a native ThreeRenderSession as session');
const {fps,frame_count}=session.shot.context;
if(!Number.isInteger(frame_count)||frame_count<1||!Number.isFinite(fps)||fps<=0)throw Error('Invalid production frame count/fps');
const slider=document.querySelector('#seek'),time=document.querySelector('#time'),play=document.querySelector('#play');
slider.max=frame_count-1;let playing=false,busy=false,epoch=0,pending=null;
let audio=null;if(production.audio){audio=new Audio(URL.createObjectURL(new Blob([production.audio],{type:'audio/wav'})));}
async function draw(frame){const result=await session.renderFrame(frame);slider.value=frame;time.value=(frame/fps).toFixed(2)+' / '+(frame_count/fps).toFixed(2)+' s';return result;}
slider.addEventListener('input',()=>{playing=false;play.textContent='Play';audio?.pause();pending=+slider.value;});
play.onclick=()=>{playing=!playing;if(playing&&+slider.value===frame_count-1)slider.value=0;play.textContent=playing?'Pause':'Play';epoch=performance.now()-(+slider.value/fps)*1000;if(audio){audio.currentTime=+slider.value/fps;if(playing)audio.play();else audio.pause();}};
async function tick(now){if(!busy&&(playing||pending!==null)){busy=true;try{const frame=pending??Math.min(frame_count-1,Math.floor((now-epoch)*fps/1000));pending=null;await draw(frame);if(frame===frame_count-1){playing=false;play.textContent='Play';audio?.pause();}}finally{busy=false;}}requestAnimationFrame(tick);}
await draw(0);window.animweaverProduction={production,draw};requestAnimationFrame(tick);
addEventListener('pagehide',()=>production.dispose?.());
</script></html>`;

/** Serves only the explicitly selected production directory and installed dependencies. */
export async function serveProduction({entry, width=1920, height=1080, port=0, root}) {
  const entryFile=await realpath(resolve(entry));
  const work=root?await realpath(resolve(root)):dirname(entryFile);
  const local=relative(work,entryFile);
  if(isAbsolute(local)||local==='..'||local.startsWith('..'+sep))throw Error('Production entry leaves --root');
  const three=dirname(dirname(require.resolve('three')));
  const roots=[['/work/',work],['/kit/',kit],['/vendor/three/',three],
    ['/vendor/bvh/',await dependencyRoot('three-mesh-bvh')],
    ['/vendor/meshoptimizer/',await dependencyRoot('meshoptimizer')]];
  if(![width,height].every(v=>Number.isInteger(v)&&v>0&&v<=16384))throw Error('Invalid output dimensions');
  const entryUrl='/work/'+local.split(sep).map(encodeURIComponent).join('/');
  const server=createServer(async(req,res)=>{
    try{
      const url=new URL(req.url,'http://localhost');
      if(req.method!=='GET'&&req.method!=='HEAD'){res.writeHead(405).end();return;}
      if(url.pathname==='/'){res.setHeader('Content-Type','text/html; charset=utf-8');res.end(shell(entryUrl,width,height));return;}
      for(const [prefix,root] of roots){
        if(!url.pathname.startsWith(prefix))continue;
        const file=await realpath(resolve(root,decodeURIComponent(url.pathname.slice(prefix.length))));
        if(!file.startsWith(root+sep)){res.writeHead(403).end();return;}
        res.setHeader('Content-Type',mime[extname(file)]||'application/octet-stream');
        res.setHeader('Cache-Control','no-store');res.end(await readFile(file));return;
      }
      res.writeHead(404).end();
    }catch{res.writeHead(404).end();}
  });
  server.listen(port,'127.0.0.1');await once(server,'listening');
  return {url:`http://127.0.0.1:${server.address().port}/`,close:()=>new Promise(resolve=>server.close(resolve))};
}

function base64(bytes){return Buffer.from(bytes,'base64');}

/** Headless host for caller-owned native Three render sessions; no scene translation. */
export async function renderProduction({entry,out,width=1920,height=1080,root,browser:executablePath,
  video=false,frames=[],start=0,end,audio,ffmpeg=process.env.REFERENCE_FFMPEG||'ffmpeg',crf=17}){
  out=resolve(out);
  if(existsSync(out))throw Error('Output directory already exists; choose a new directory');
  if(!Number.isFinite(crf)||crf<0||crf>51)throw Error('H.264 CRF must be between 0 and 51');
  const {chromium}=require('playwright-core');
  executablePath ||= process.env.REFERENCE_BROWSER_EXECUTABLE;
  if(!executablePath)executablePath=[
    'C:/Program Files/Google/Chrome/Application/chrome.exe',
    'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
    chromium.executablePath()].find(existsSync);
  const host=await serveProduction({entry,width,height,root});
  let browser,encoder,encoding;
  const errors=[];const written=[];
  try{
    browser=await chromium.launch({executablePath,headless:true,args:['--enable-unsafe-swiftshader']});
    const page=await browser.newPage({viewport:{width,height},deviceScaleFactor:1});
    page.on('pageerror',error=>errors.push(error.message));
    const initializationFailure=new Promise((_,reject)=>page.once('pageerror',reject));
    initializationFailure.catch(()=>{});
    await page.goto(host.url);
    await Promise.race([page.waitForFunction(()=>window.animweaverProduction,null,{timeout:120000}),initializationFailure]);
    const context=await page.evaluate(()=>{const {fps,frame_count}=window.animweaverProduction.production.session.shot.context;return {fps,frame_count};});
    // Only serializable timing metadata crosses the browser boundary.
    const timing={fps:context.fps,frame_count:context.frame_count};
    end ??= timing.frame_count;
    if(!Number.isInteger(start)||!Number.isInteger(end)||start<0||end<=start||end>timing.frame_count)throw Error('Frame range leaves production');
    if(!frames.every(f=>Number.isInteger(f)&&f>=0&&f<timing.frame_count))throw Error('Still frame leaves production');
    if(video&&(width%2||height%2))throw Error('H.264 yuv420p output requires even dimensions');
    await mkdir(out,{recursive:true});
    await page.exposeFunction('saveProductionArtifact',async(name,data)=>{
      if(!/^[A-Za-z0-9][A-Za-z0-9_.-]*$/.test(name))throw Error('Artifact must be a single filename');
      if(name==='render.json'||name==='film.mp4'||/^frame-\d+\.png$/.test(name))throw Error('Artifact name is reserved by the renderer');
      await writeFile(join(out,name),base64(data));written.push(name);
    });
    await page.evaluate(async()=>{
      const encode=bytes=>{let s='';for(let i=0;i<bytes.length;i+=16384)s+=String.fromCharCode(...bytes.subarray(i,i+16384));return btoa(s);};
      const p=window.animweaverProduction.production;
      for(const [name,value] of Object.entries(p.artifacts??{})){
        const bytes=typeof value==='string'?new TextEncoder().encode(value):value;
        await window.saveProductionArtifact(name,encode(bytes));
      }
      if(p.audio)await window.saveProductionArtifact('sound.wav',encode(p.audio));
    });
    const inspections=[];
    for(const frame of frames){
      const result=await page.evaluate(async frame=>{
        const r=await window.animweaverProduction.production.session.renderFrame(frame,{png:true});
        let s='';for(let i=0;i<r.png.length;i+=16384)s+=String.fromCharCode(...r.png.subarray(i,i+16384));
        return {data:btoa(s),inspection:r.inspection};
      },frame);
      await writeFile(join(out,`frame-${String(frame).padStart(5,'0')}.png`),base64(result.data));
      inspections.push({frame,...result.inspection});
    }
    let sequence=null;
    if(video){
      const soundtrack=audio?resolve(audio):written.includes('sound.wav')?join(out,'sound.wav'):null;
      const args=['-hide_banner','-loglevel','error','-f','rawvideo','-pixel_format','rgba','-video_size',`${width}x${height}`,'-framerate',String(timing.fps),'-i','pipe:0'];
      if(soundtrack)args.push('-ss',String(start/timing.fps),'-i',soundtrack);
      args.push('-map','0:v:0');
      if(soundtrack)args.push('-map','1:a:0','-af','apad','-c:a','aac','-b:a','192k');
      args.push('-c:v','libx264','-preset','medium','-crf',String(crf),'-pix_fmt','yuv420p','-t',String((end-start)/timing.fps),'-movflags','+faststart',join(out,'film.mp4'));
      encoder=spawn(ffmpeg,args,{windowsHide:true,stdio:['pipe','ignore','pipe']});
      let stderr='';encoder.stderr.on('data',data=>{stderr+=data;});
      encoding=new Promise((resolve,reject)=>{encoder.on('error',reject);encoder.on('close',code=>code===0?resolve():reject(Error(`FFmpeg failed (${code}): ${stderr}`)));});
      // Register rejection immediately while the browser is still producing frames.
      encoding.catch(()=>{});encoder.stdin.on('error',()=>{});
      await page.exposeFunction('writeProductionFrame',async(data)=>{
        if(encoder.exitCode!==null||encoder.stdin.destroyed)throw Error('FFmpeg stopped before all frames were written');
        if(!encoder.stdin.write(base64(data)))await Promise.race([once(encoder.stdin,'drain'),encoding.then(()=>{throw Error('FFmpeg ended before all frames were written');})]);
      });
      sequence=await page.evaluate(async({start,end})=>{
        return window.animweaverProduction.production.session.renderSequence({start_frame:start,end_frame:end,on_frame:async r=>{
          if(r.inspection.transparent_fraction>0)throw Error('Video frame contains transparency; set a scene background');
          let s='';for(let i=0;i<r.pixels.length;i+=16384)s+=String.fromCharCode(...r.pixels.subarray(i,i+16384));
          await window.writeProductionFrame(btoa(s));
        }});
      },{start,end});
      encoder.stdin.end();await encoding;
    }
    if(errors.length)throw Error(errors.join('\n'));
    const report={entry:resolve(entry),width,height,...timing,start_frame:start,end_frame:end,video,artifacts:written,stills:inspections,sequence};
    await writeFile(join(out,'render.json'),JSON.stringify(report,null,2)+'\n');
    await page.evaluate(()=>window.animweaverProduction.production.dispose?.());
    return report;
  }finally{
    if(encoder&&encoder.exitCode===null)encoder.kill();
    await browser?.close();await host.close();
  }
}
