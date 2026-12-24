#!/usr/bin/env node
import { spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { homedir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const [command, ...args] = process.argv.slice(2);
const here = dirname(fileURLToPath(import.meta.url));
const {name, version} = JSON.parse(readFileSync(join(here, 'package.json'), 'utf8'));
const help = [
  'AnimWeaver  '+version,
  '  animweaver configure [--python <exe>] [--blender <exe>] [--lab <dir>] [--moge <file>] [--parsing <file>]',
  '  animweaver doctor                        Check the effective local runtime',
  '  animweaver inspect <asset>               Inspect a blend, GLB, glTF, or production',
  '  animweaver wear <inputs.json> <new-folder>  Register garment layers on a captured torso',
  '  animweaver evidence <new-folder> <images...>  Review relative depth, normals and support',
  '  animweaver identity-study <portrait-folder> <sheet> <new-folder> [--head groom.blend] [--body body.blend --mesh name]',
  '  animweaver compare-mesh baseline.blend candidate.blend mesh-name',
  '  animweaver assemble <body.blend> --parts <bindings.json> --out <new-directory>',
  '  animweaver tools [area] [--brief]        List areas or show one workflow',
  '  animweaver init [image.svg|image.png|scene.json|model.glb|model.gltf] --out <new-directory>',
  '  animweaver preview <production.mjs> [--width 1920 --height 1080]',
  '  animweaver render <production.mjs> --out <new-directory> [--video] [--frames 0,90]',
  '  animweaver python <script.py> [args...]',
  '  animweaver blender <script.py> [args...]',
  '  animweaver portrait <views> <new-directory> [--lab <directory>] [options]',
  '  animweaver groom <Portrait.blend> <views-folder> <new-directory> [--motion]  Fit loose hair from portraits',
  '  animweaver reconstruct <recipe.json> <new-directory>  Reconstruct metric asset layers from calibrated image masks',
  '  animweaver setup --workspace <directory> [--client codex|claude|config] [--browser <executable> | --materials-only]',
  '  animweaver paths',
  '  animweaver skill --out <new-skill-directory>',
  '  animweaver asset <model.glb|model.gltf> --out <new-directory> [--asset-root <directory>] [--include <file>]',
].join('\n');
if (!command || ['-h', '--help'].includes(command)) {
  console.log(help);
} else if (command === '--version') {
  console.log(version);
} else if (command === 'tools') {
  const areas = JSON.parse(readFileSync(join(here, 'tools.json'), 'utf8'));
  const brief = args.includes('--brief');
  const [area,extra] = args.filter(arg=>arg!=='--brief');
  if (extra !== undefined || args.length > 1 + Number(brief) || (area !== undefined && !Object.hasOwn(areas, area))) {
    console.error('Choose one of '+Object.keys(areas).join(', '));
    process.exitCode = 2;
  } else {
    const info = area ? {area,...(brief ? areas[area].start : areas[area])} :
      {areas:Object.fromEntries(Object.entries(areas).map(([key,value])=>[key,value.title]))};
    const wrapper = process.env.ANIMWEAVER_CLI_PATH;
    if (wrapper && area && brief) {
      const entry = resolve('aw.cmd') === wrapper ? '.\\aw.cmd' : '& "'+wrapper+'"';
      info.command = info.command.replace(/^animweaver\b/,()=>entry);
    }
    console.log(JSON.stringify({root:here,...info},null,2));
  }
} else if (['doctor','configure'].includes(command)) {
  try {
    const {configure,doctor}=await import('./authoring-runtime.mjs');
    console.log(JSON.stringify(command==='doctor'?await doctor():configure(args),null,2));
  } catch(error){console.error(error.message); process.exitCode=1;}
} else if (['python','portrait','blender','reconstruct','groom','identity-study','evidence','wear'].includes(command)) {
  if (!args.length) {
    console.error(help);
    process.exitCode = 2;
  } else {
    const {launch}=await import('./authoring-runtime.mjs');
    const script={evidence:'reference_readout', 'identity-study':'portrait_identity',
      groom:'groom_project',reconstruct:'reference_project',wear:'wear_project'}[command];
    const cp=script
      ? launch('python',[join(here,'operators/'+script+'.py'),...args],{stdio:'inherit'})
      : launch(command,args,{stdio:'inherit'});
    if (cp.error) console.error(cp.error.message);
    process.exitCode = cp.status ?? 1;
  }
} else if (['paths','init','compare-mesh','inspect','assemble','asset','preview','render','skill'].includes(command)) {
  try { await (await import('./production-cli.mjs')).runProductionCommand(command,args); }
  catch(error) { console.error(error.message);process.exitCode=1; }
} else if (command !== 'setup') {
  console.error(help);
  process.exitCode = 2;
} else {
  const candidates = process.env.REFERENCE_PYTHON ? [[process.env.REFERENCE_PYTHON]] :
    process.platform === 'win32' ? [['py', '-3'], ['python'], ['python3']] : [['python3'], ['python']];
  const python = candidates.find(([name, ...flags]) => spawnSync(name, [
    ...flags, '-c', 'import sys; sys.exit(sys.version_info < (3, 11))',
  ], {stdio:'ignore', windowsHide:true}).status === 0);
  if (!python) {
    console.error('Python 3.11+ is required for image processing. Install it or set REFERENCE_PYTHON.');
    process.exitCode = 1;
  } else {
    const base = process.platform === 'win32' ? (process.env.LOCALAPPDATA || join(homedir(), 'AppData', 'Local')) :
      process.platform === 'darwin' ? join(homedir(), 'Library', 'Caches') : (process.env.XDG_CACHE_HOME || join(homedir(), '.cache'));
    const cp = spawnSync(python[0], [...python.slice(1), join(here, 'install_mcp.py'), ...args], {
      stdio:'inherit', windowsHide:true,
      env: {...process.env,
        REFERENCE_SETUP_NODE: process.execPath,
        REFERENCE_SETUP_PLAYWRIGHT: join(dirname(createRequire(import.meta.url).resolve('playwright-core/package.json')), 'cli.js'),
        REFERENCE_RUNTIME_DIR: resolve(process.env.REFERENCE_RUNTIME_DIR || join(base, name, version)),
      },
    });
    if (cp.error) console.error(cp.error.message);
    process.exitCode = cp.status ?? 1;
  }
}
