#!/usr/bin/env node
import {readFileSync} from 'node:fs';
import {resolve} from 'node:path';
import {inspectProject3D,parseProject3D,serializeProject3D} from './project-3d.mjs';

const [command,pathValue]=process.argv.slice(2);
if (!['inspect','normalize'].includes(command)||!pathValue) {
  process.stderr.write('Usage: project-3d-cli.mjs inspect|normalize PROJECT_JSON\n');
  process.exitCode=2;
} else {
  try {
    const project=parseProject3D(readFileSync(resolve(pathValue),'utf8'));
    const summary=inspectProject3D(project);
    process.stdout.write(`${JSON.stringify(
      command==='inspect'?summary:{summary,serialized:serializeProject3D(project)},
    )}\n`);
  } catch (error) {
    process.stderr.write(`${error?.stack??error}\n`);
    process.exitCode=1;
  }
}
