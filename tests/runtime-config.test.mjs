import assert from 'node:assert/strict';
import {execFileSync,spawnSync} from 'node:child_process';
import {mkdtemp,readFile,rm,writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join,resolve} from 'node:path';
import {test} from 'node:test';
import {fileURLToPath} from 'node:url';

const root=resolve(fileURLToPath(new URL('../',import.meta.url)));
const cli=join(root,'reference-materials.mjs');
const {version}=JSON.parse(await readFile(join(root,'package.json'),'utf8'));

async function fixture(t){
  const dir=await mkdtemp(join(tmpdir(),'animweaver settings '));
  t.after(()=>rm(dir,{recursive:true,force:true}));
  const missing=join(dir,'missing');
  const env={...process.env,ANIMWEAVER_CONFIG:join(dir,'runtime.json'),REFERENCE_RUNTIME_DIR:dir,
    ANIMWEAVER_LAB:missing,ANIMWEAVER_BLENDER:missing,REFERENCE_FFMPEG:missing,
    REFERENCE_BROWSER_EXECUTABLE:missing};
  for(const key of ['ANIMWEAVER_PYTHON','REFERENCE_PYTHON','AW_MOGE','AW_PARSING'])delete env[key];
  const run=(...args)=>execFileSync(process.execPath,[cli,...args],
    {env,cwd:dir,encoding:'utf8',stdio:'pipe',windowsHide:true}).trim();
  return {dir,env,run,missing};
}

function findPython(){
  for(const [exe,...flags] of [[process.env.ANIMWEAVER_PYTHON],[process.env.REFERENCE_PYTHON],
    ['python3'],['python'],['py','-3']]){
    if(!exe)continue;
    const result=spawnSync(exe,[...flags,'-c',
      'import sys,json; assert sys.version_info >= (3,11); print(json.dumps([sys.executable,sys.version.split()[0]]))'],
      {encoding:'utf8',windowsHide:true});
    if(result.status===0)return JSON.parse(result.stdout);
  }
}

test('doctor reports package identity and configured files even without Python',async t=>{
  const {dir,env,run,missing}=await fixture(t);
  env.ANIMWEAVER_PYTHON=missing;
  const model=join(dir,'depth.onnx');
  await writeFile(model,'');
  run('configure','--moge',model);
  env.AW_PARSING=missing;
  assert.equal(run('--version'),version);
  const report=JSON.parse(run('doctor'));
  assert.equal(report.version,version);
  assert.equal(report.node_version,process.versions.node);
  assert.equal(report.root,root);
  assert.equal(report.profile,env.ANIMWEAVER_CONFIG);
  assert.ok(report.python_error);
  assert.deepEqual(report.dense_models,{[model]:true,[missing]:false});
  assert.throws(()=>run('setup','--help'),/ANIMWEAVER_PYTHON/);
});

test('setup and doctor honor Python overrides, saved profile and legacy fallback',async t=>{
  const found=findPython();
  if(!found)return t.skip('Python 3.11+ unavailable');
  const [python,pythonVersion]=found;
  const {dir,env,run,missing}=await fixture(t);
  const model=join(dir,'parse.onnx');
  await writeFile(model,'');
  run('configure','--python',python,'--parsing',model);
  env.REFERENCE_PYTHON=missing;
  env.AW_MOGE=missing;
  assert.match(run('setup','--help'),/--workspace/);
  const report=JSON.parse(run('doctor'));
  assert.equal(report.python,python);
  assert.equal(report.python_version,pythonVersion);
  assert.ok(report.portrait_errors.lab);
  assert.deepEqual(report.dense_models,{[model]:true,[missing]:false});
  env.ANIMWEAVER_PYTHON=missing;
  assert.throws(()=>run('setup','--help'),/ANIMWEAVER_PYTHON/);
  run('configure','--python','');
  env.ANIMWEAVER_PYTHON=python;
  assert.match(run('setup','--help'),/--workspace/);
  delete env.ANIMWEAVER_PYTHON;
  env.REFERENCE_PYTHON=python;
  assert.match(run('setup','--help'),/--workspace/);
});
