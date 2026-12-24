import {spawnSync} from 'node:child_process';
import {existsSync, mkdirSync, readFileSync, statSync, writeFileSync} from 'node:fs';
import {homedir} from 'node:os';
import {delimiter, dirname, join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {parseArgs} from 'node:util';

const root=dirname(fileURLToPath(import.meta.url));
const profile=resolve(process.env.ANIMWEAVER_CONFIG || join(homedir(),'.animweaver','runtime.json'));
const settings={python:'ANIMWEAVER_PYTHON',blender:'ANIMWEAVER_BLENDER',lab:'ANIMWEAVER_LAB',
  moge:'AW_MOGE',parsing:'AW_PARSING'};
function readProfile(){
  return existsSync(profile)?JSON.parse(readFileSync(profile,'utf8').replace(/^\uFEFF/,'')):{};
}

export function configure(args){
  const {values}=parseArgs({args,options:Object.fromEntries(Object.keys(settings).map(k=>[k,{type:'string'}]))});
  const config=readProfile();
  for(const [key,path] of Object.entries(values)){
    if(!path){delete config[key];continue;}
    const value=resolve(path),stats=statSync(value);
    if(key==='lab'?!stats.isDirectory():!stats.isFile())throw Error('Invalid '+key+' path: '+value);
    config[key]=value;
  }
  if(Object.keys(values).length){
    mkdirSync(dirname(profile),{recursive:true});
    writeFileSync(profile,JSON.stringify(config,null,2)+'\n');
  }
  return {profile,config};
}

export function runtime(){
  const config=readProfile();
  const env={...process.env,ANIMWEAVER_ROOT:root,
    PYTHONPATH:[root,process.env.PYTHONPATH].filter(Boolean).join(delimiter)};
  for(const [key,variable] of Object.entries(settings))if(config[key])env[variable] ||= config[key];
  const python=env.ANIMWEAVER_PYTHON||env.REFERENCE_PYTHON||(process.platform==='win32'?'python':'python3');
  const blender=env.ANIMWEAVER_BLENDER||'blender';
  return {env,python,blender};
}

export function launch(command,args,options={}){
  const {env,python,blender}=runtime();
  const flags=command==='blender'?['--background','--factory-startup','--disable-autoexec','--python-exit-code','1',
    '--python-expr',"import os,sys;sys.path.insert(0,os.environ['ANIMWEAVER_ROOT'])",
    '--python',resolve(args[0]),'--',...args.slice(1)]:
    command==='portrait'?[join(root,'operators/portrait_run/run.py'),...args]:args;
  return spawnSync(command==='blender'?blender:python,flags,{windowsHide:true,env,...options});
}

export async function doctor(){
  const {env,blender,python}=runtime();
  function probe(executable,args){
    const result=spawnSync(executable,args,{env,encoding:'utf8',windowsHide:true,timeout:30000});
    return result.status===0?{ok:true,output:result.stdout.trim()}:
      {ok:false,error:result.error?.message||result.stderr?.trim().slice(-800)||'Probe failed'};
  }
  const report={profile,python,blender};
  const check=probe(python,['-X','utf8',join(root,'operators/portrait_run/run.py'),'--check-runtime']);
  if(check.ok)Object.assign(report,JSON.parse(check.output.trim().split('\n').at(-1)));
  else report.python_error=check.error;
  for(const [label,exe,args] of [['blender_version',blender,['--version']],['ffmpeg',env.REFERENCE_FFMPEG||'ffmpeg',['-version']]]){
    const info=probe(exe,args);
    report[label]=info.ok?info.output.split(/\r?\n/)[0]:info;
  }
  try{
    const {launchBrowser}=await import('./cutout-host.mjs');
    const browser=await launchBrowser();
    try{report.chromium=browser.version();}finally{await browser.close();}
  }catch(error){report.chromium={ok:false,error:error.message.slice(0,300)};}
  return report;
}
