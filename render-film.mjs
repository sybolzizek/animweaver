import {readFile} from 'node:fs/promises';
import {launchBrowser,sceneBundle,renderFrames,videoFrames} from './cutout-host.mjs';

const [jobFile,out]=process.argv.slice(2);
const job = JSON.parse(await readFile(jobFile, 'utf8'));
if (!Number.isInteger(job.fps) || job.fps < 1 || job.fps > 120) throw Error('Film fps must be 1-120');
if (!Number.isInteger(job.frames) || job.frames < 1) throw Error('Film must contain frames');
if (!Number.isInteger(job.width) || !Number.isInteger(job.height) || job.width < 1 || job.height < 1)
  throw Error('Film dimensions are invalid');
if (!Array.isArray(job.shots) || !job.shots.length) throw Error('Film has no shots');

const browser=await launchBrowser();
const reports=[];
try{
  let offset=0;
  for(const shot of job.shots){
    if(!Number.isInteger(shot.frames)||shot.frames<1||shot.start_frame!==offset)
      throw Error(`Shot ${shot.key} has invalid frame bounds`);
    const bundle=await sceneBundle(shot.spec_file);
    const {spec}=bundle;
    if(spec.width!==job.width||spec.height!==job.height)
      throw Error(`Shot ${shot.key} canvas differs from its film`);
    const start=shot.source_start;
    if(!Number.isFinite(start)||start<0||start>=spec.duration||
       shot.frames>videoFrames(spec.duration,job.fps,start))
      throw Error(`Shot ${shot.key} source range is invalid`);
    const seam_report=await renderFrames(browser,bundle,out,{
      frames:shot.frames,fps:job.fps,start,offset,film:true,backend:shot.backend,
    });
    const backend=shot.backend && shot.backend!=='auto'?shot.backend:bundle.backend;
    reports.push({key:shot.key,scene:shot.scene,start_frame:offset,frames:shot.frames,source_start:start,backend,seam_report});
    offset+=shot.frames;
  }
}finally{await browser.close();}

const written = reports.reduce((sum, shot) => sum + shot.frames, 0);
if (written !== job.frames) throw Error(`Film rendered ${written} frames instead of ${job.frames}`);
console.log(JSON.stringify({
  frames:job.frames,
  fps:job.fps,
  duration:job.frames / job.fps,
  shots:reports,
}));
