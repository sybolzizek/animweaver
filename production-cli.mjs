import {parseArgs} from 'node:util';
import {cp,mkdir,readFile,writeFile} from 'node:fs/promises';
import {existsSync} from 'node:fs';
import {dirname,resolve,join,extname} from 'node:path';
import {fileURLToPath} from 'node:url';
const here=dirname(fileURLToPath(import.meta.url));

async function assetJob(command,source,extra){
  const {launch}=await import('./authoring-runtime.mjs');
  const script=join(here,'operators/character_io.py');
  const cut=extname(source).toLowerCase()==='.npz';
  const result=launch(cut?'python':'blender',[script,...(cut?['--']:[]),command,source,...extra],
    {encoding:'utf8',maxBuffer:32*1024*1024});
  if(result.error)throw result.error;
  const row=result.stdout.split(/\r?\n/).findLast(line=>line.startsWith('AW_RESULT '));
  if(result.status!==0||!row)throw Error((result.stdout+'\n'+result.stderr).trim().slice(-1800)||'Asset operation failed');
  return JSON.parse(row.slice('AW_RESULT '.length));
}

export async function runProductionCommand(command,args){
  const {values,positionals}=parseArgs({args,allowPositionals:true,strict:true,options:{
    out:{type:'string'},parts:{type:'string'},width:{type:'string',default:'1920'},height:{type:'string',default:'1080'},
    port:{type:'string',default:'0'},browser:{type:'string'},video:{type:'boolean',default:false},
    frames:{type:'string',default:''},start:{type:'string',default:'0'},end:{type:'string'},
    audio:{type:'string'},ffmpeg:{type:'string'},crf:{type:'string',default:'17'},
    root:{type:'string'},'asset-root':{type:'string'},include:{type:'string',multiple:true},
  }});
  if(command==='compare-mesh'){
    if(positionals.length!==3)throw Error('Expected baseline.blend candidate.blend mesh-name');
    const [source,target,name]=positionals;
    const diff=await assetJob(command,resolve(source),[resolve(target),name]);
    console.log(JSON.stringify(diff,null,2));
    if(Object.values(diff).some(items=>items.length))process.exitCode=1;
    return;
  }
  if(command==='inspect'||command==='assemble'){
    if(positionals.length!==1)throw Error('Expected one asset path');
    const source=resolve(positionals[0]);
    const {inspectProductionAsset,stageProductionAsset}=await import('./production-assets.mjs');
    let result;
    if(command==='inspect'){
      const type=extname(source).toLowerCase();
      if(['.glb','.gltf'].includes(type))result=await inspectProductionAsset(source,values['asset-root']);
      else if(['.blend','.npz'].includes(type))result=await assetJob(command,source,[]);
      else if(existsSync(join(source,'project3d.json'))){
        const project=JSON.parse(await readFile(join(source,'project3d.json'),'utf8'));
        const info=JSON.parse(await readFile(join(source,'asset-info.json'),'utf8'));
        result={...info,kind:'production',instances:project.instances,shots:project.shots};
      }else throw Error('Expected .blend, .glb, .gltf, a wardrobe cut .npz or staged 3D directory');
    }else{
      if(!values.parts||!values.out||extname(source).toLowerCase()!=='.blend')
        throw Error('assemble requires <body.blend> --parts <bindings.json> --out <new-directory>');
      const output=resolve(values.out);
      if(existsSync(output))throw Error('Output directory already exists; choose a new directory');
      const actor=await assetJob(command,source,[resolve(values.parts),output]);
      const glb=join(output,'actor.glb');
      const shot=await stageProductionAsset({input:glb,out:join(output,'shot')});
      result={...actor,...shot,blend:join(output,'actor.blend'),glb};
    }
    console.log(JSON.stringify(result,null,2));return;
  }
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
  if(command==='init' && !['.glb','.gltf'].includes(extname(positionals[0]??'').toLowerCase())){
    if(!values.out || positionals.length>1 || values.include || values['asset-root'])
      throw Error('init accepts an optional image and --out <new-directory>. Asset options require GLB or glTF.');
    const ext=extname(positionals[0]??'').toLowerCase();
    if(positionals.length && !['.png','.jpg','.jpeg','.webp','.svg','.json'].includes(ext))
      throw Error('Expected artwork, a cutout scene JSON, GLB or glTF. Omit the file for a blank project.');
    const bundle=ext==='.json' ? await (await import('./cutout-host.mjs')).sceneBundle(
      positionals[0],{storeRoot:process.env.ANIMWEAVER_SCENE_STORE}
    ) : null;
    const image=!bundle && positionals.length ? await readFile(positionals[0]) : null;
    const directory=resolve(values.out),entry=join(directory,'production.mjs');
    const source=bundle ? 'scene.json' : image ? 'source'+ext : null;
    const template=await readFile(join(here,'templates/canvas-production/production.mjs'),'utf8');
    await mkdir(dirname(directory),{recursive:true});
    await mkdir(directory);
    if(bundle)for(const [key,path] of bundle.files){
      const to=join(directory,key);
      await mkdir(dirname(to),{recursive:true});
      await cp(path,to,{force:false,errorOnExist:true});
    }
    if(image) await writeFile(join(directory,source),image,{flag:'wx'});
    await writeFile(entry,'const source = '+JSON.stringify(source)+';\n'+template,{flag:'wx'});
    console.log(JSON.stringify({directory,entry,source},null,2));return;
  }
  if(command==='asset'||command==='init'){
    const {stageProductionAsset}=await import('./production-assets.mjs');
    if(positionals.length!==1||!values.out)throw Error('asset requires <model.glb|model.gltf> --out <new-directory>');
    console.log(JSON.stringify(await stageProductionAsset({input:positionals[0],out:values.out,
      assetRoot:values['asset-root'],include:values.include}),null,2));return;
  }
  if(positionals.length!==1)throw Error(`${command} requires one production entry module`);
  const entry=resolve(positionals[0]),width=Number(values.width),height=Number(values.height);
  const {serveProduction,renderProduction}=await import('./production-host.mjs');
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
