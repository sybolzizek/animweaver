// Exercise a tarball in an empty prefix, without linking the checkout or touching global installs.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {access, mkdtemp, readFile, realpath, rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join, dirname, basename, resolve} from 'node:path';

const root = resolve(import.meta.dirname, '..');
const temp = await realpath(tmpdir());
const sandbox = await mkdtemp(join(temp, 'aw-release-'));
const run = (exe, args, cwd) => execFileSync(exe, args, {
  cwd, encoding:'utf8', windowsHide:true, timeout:180000, maxBuffer:8*1024*1024
});
const npm = (cwd,...args) => run(process.execPath, [process.env.npm_execpath, ...args], cwd);
try {
  const pkg = JSON.parse(await readFile(join(root,'package.json'),'utf8'));
  const [pack] = JSON.parse(npm(root,'pack','--json','--ignore-scripts','--pack-destination',sandbox));
  const tracked = new Set(run('git',['ls-files','-z'],root).split('\0'));
  const files = new Set(pack.files.map(f => f.path));
  for (const path of files) {
    const ts = 'src/' + path.replace(/^runtime\//, '').replace(/\.mjs$/, '.mts');
    assert.ok(tracked.has(path) || (path.endsWith('.mjs') && tracked.has(ts)),
      'Release depends on untracked file ' + path);
    assert.doesNotMatch(path, /^(?:tests|showcase|benchmarks)\//);
  }
  for (const path of tracked) {
    if (/^(?:operators|docs|runtime)\/.*\.(?:py|mjs|md|txt)$/.test(path)) assert.ok(files.has(path), path);
  }
  npm(sandbox,'install','--prefix',sandbox,'--no-save','--prefer-offline','--no-fund','--no-audit',
    '--ignore-scripts',join(sandbox,pack.filename));
  const installed = join(sandbox,'node_modules',pkg.name);
  const cli = (...args) => run(process.execPath,[join(installed,pkg.bin.animweaver),...args],sandbox);
  assert.equal(cli('--version').trim(),pkg.version);
  const {root:location,areas} = JSON.parse(cli('tools'));
  assert.equal(await realpath(location),await realpath(installed));
  const directory = JSON.parse(await readFile(join(root,'tools.json'),'utf8'));
  assert.deepEqual(Object.keys(areas),Object.keys(directory));
  for (const [area,info] of Object.entries(directory)) {
    assert.deepEqual(JSON.parse(cli('tools',area,'--brief')),{root:location,area,...info.start});
    for(const file of [...info.guides,...info.modules]) await access(join(installed,file));
  }
  const entry = JSON.parse(cli('init','--out',join(sandbox,'shot'))).entry;
  await access(entry);
  await access(join(installed,'server.py'));
  await access(join(installed,'runtime/install_mcp.py'));
  for (const name of ['animweaver', 'reference-materials']) assert.equal(pkg.bin[name], 'reference-materials.mjs');
  run(process.execPath, ['--input-type=module', '--eval', `
    import {createCanvasSession} from '${pkg.name}/three-render-session.mjs';
    import {createSoftboxStudio3D} from '${pkg.name}/operators/studio.mjs';
    import '${pkg.name}/operators/project-assets.mjs';
    if ([createCanvasSession, createSoftboxStudio3D].some(api=>typeof api!=='function')) process.exit(1);
  `], sandbox);
  await access(join(installed,'skills/animweaver/SKILL.md'));
  console.log(pkg.name,pkg.version,files.size,'packed files,',Object.keys(areas).length,'areas. Installed CLI created a shot.');
} finally {
  if (dirname(sandbox)===temp && basename(sandbox).startsWith('aw-release-') &&
      await realpath(sandbox)===sandbox) await rm(sandbox,{recursive:true,force:true,maxRetries:3});
}
