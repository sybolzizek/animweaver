import {launchBrowser, sceneBundle, renderFrames} from './cutout-host.mjs';

const [specFile,out,format,time,requestedFps,backend='auto']=process.argv.slice(2);
const bundle=await sceneBundle(specFile);
const video=format==='.mp4';
const fps=video?Number(requestedFps):1;
const start=video?0:Number(time);
if(!Number.isFinite(fps)||fps<=0||!Number.isFinite(start))throw Error('Invalid shot timing');
const frames=video?Math.ceil(bundle.spec.duration*fps):1;
const browser=await launchBrowser();
try{
  const seams=await renderFrames(browser,bundle,out,{frames,fps,start,opaque:video,backend});
  const result=video?{frames,fps,duration:frames/fps}:{time:start,frames};
  result.backend=backend==='auto'?bundle.backend:backend;
  if(seams.length)result.seam_report=seams;
  console.log(JSON.stringify(result));
}finally{await browser.close();}
