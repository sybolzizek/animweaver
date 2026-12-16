import {parseArgs} from 'node:util';
import {cp,mkdir} from 'node:fs/promises';
import {existsSync} from 'node:fs';
import {dirname,resolve,join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {serveProduction,renderProduction} from './production-host.mjs';
import {stageProductionAsset} from './production-assets.mjs';
const here=dirname(fileURLToPath(import.meta.url));

export async function runProductionCommand(command,args){
  const {values,positionals}=parseArgs({args,allowPositionals:true,strict:true,options:{
    out:{type:'string'},width:{type:'string',default:'1920'},height:{type:'string',default:'1080'},
    port:{type:'string',default:'0'},browser:{type:'string'},video:{type:'boolean',default:false},
    frames:{type:'string',default:''},start:{type:'string',default:'0'},end:{type:'string'},
    audio:{type:'string'},ffmpeg:{type:'string'},crf:{type:'string',default:'17'},
    root:{type:'string'},'asset-root':{type:'string'},include:{type:'string',multiple:true},
  }});
  if(command==='paths'){
    if(positionals.length)throw Error('paths does not accept positional arguments');
    console.log(JSON.stringify({root:here,operators:join(here,'operators'),skill:join(here,'skills/animweaver')},null,2));return;
  }
  if(command==='skill'){
    if(!values.out)throw Error('--out is required');
    if(command==='skill'&&positionals.length)throw Error('skill takes --out <skill-directory>');
    const output=resolve(values.out);if(existsSync(output))throw Error('Destination already exists; choose a new directory');
    await mkdir(dirname(output),{recursive:true});
    await cp(join(here,'skills/animweaver'),output,{recursive:true,errorOnExist:true,force:false});
    console.log(output);return;
  }
  if(command==='asset'){
    if(positionals.length!==1||!values.out)throw Error('asset requires <model.glb|model.gltf> --out <new-directory>');
    console.log(JSON.stringify(await stageProductionAsset({input:positionals[0],out:values.out,
      assetRoot:values['asset-root'],include:values.include}),null,2));return;
  }
  if(positionals.length!==1)throw Error(`${command} requires one production entry module`);
  const entry=resolve(positionals[0]),width=Number(values.width),height=Number(values.height);
  if(command==='preview'){
    const host=await serveProduction({entry,width,height,port:Number(values.port),root:values.root});console.log(host.url);
    for(const signal of ['SIGINT','SIGTERM'])process.once(signal,async()=>{await host.close();process.exit(0);});
  }else{
    if(!values.out)throw Error('render requires --out <new-directory>');
    const frames=values.frames?values.frames.split(',').map(Number):values.video?[]:[0];
    console.log(JSON.stringify(await renderProduction({entry,out:values.out,width,height,root:values.root,browser:values.browser,
      video:values.video,frames,start:Number(values.start),end:values.end===undefined?undefined:Number(values.end),
      audio:values.audio,ffmpeg:values.ffmpeg,crf:Number(values.crf)}),null,2));
  }
}
