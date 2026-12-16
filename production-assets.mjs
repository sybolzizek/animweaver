import {readFile, realpath, mkdir, writeFile, copyFile, constants} from 'node:fs/promises';
import {existsSync} from 'node:fs';
import {dirname, resolve, relative, isAbsolute, join, sep, extname} from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';
import {validateGltf3D, assertValidGltf3D, gltfValidationSummary3D} from './three-asset-pipeline.mjs';

const here=dirname(fileURLToPath(import.meta.url));
const digest=bytes=>createHash('sha256').update(bytes).digest('hex');
const portable=path=>path.split(sep).join('/');

function contained(root,path){
  const name=relative(root,path);
  if(isAbsolute(name)||name==='..'||name.startsWith('..'+sep))throw Error(`Asset dependency leaves --asset-root: ${path}`);
  return name;
}

/** Copies original asset bytes and explicitly referenced local resources into an editable project. */
export async function stageProductionAsset({input,out,assetRoot,include=[]}){
  const source=await realpath(resolve(input));
  const root=await realpath(resolve(assetRoot??dirname(source)));
  const output=resolve(out);
  if(existsSync(output))throw Error('Output directory already exists; choose a new directory');
  const mainRelative=contained(root,source);
  const bytes=new Uint8Array(await readFile(source));
  const extension=extname(source).toLowerCase();
  if(!['.gltf','.glb'].includes(extension))throw Error('Asset must be a .gltf or .glb file');
  let document;
  if(extension==='.gltf')document=JSON.parse(new TextDecoder().decode(bytes));
  else{
    const view=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
    if(bytes.length<20||view.getUint32(0,true)!==0x46546c67||view.getUint32(16,true)!==0x4e4f534a)throw Error('Invalid binary glTF header');
    const length=view.getUint32(12,true);
    document=JSON.parse(new TextDecoder().decode(bytes.subarray(20,20+length)));
  }
  const files=new Map([[mainRelative,{source,bytes,runtime:true}]]);
  const resources=new Map();
  for(const resource of [...(document.buffers??[]),...(document.images??[])]){
    if(!resource.uri||resource.uri.startsWith('data:'))continue;
    const url=new URL(resource.uri,pathToFileURL(source));
    if(url.protocol!=='file:'||url.search||url.hash)throw Error(`Stage a local copy of external resource ${resource.uri}`);
    const logical=fileURLToPath(url);
    const path=await realpath(logical);
    contained(root,path);
    const name=contained(root,logical);
    if(!files.has(name))files.set(name,{source:path,bytes:new Uint8Array(await readFile(path)),runtime:true});
    resources.set(resource.uri,files.get(name).bytes);
  }
  for(const name of include){
    const path=await realpath(resolve(root,name));
    const key=contained(root,path);
    if(!files.has(key))files.set(key,{source:path,bytes:new Uint8Array(await readFile(path)),runtime:false});
  }
  // Khronos, not a second glTF parser, checks the structure and actual external bytes.
  const validation=assertValidGltf3D(await validateGltf3D(bytes,{
    uri:portable(mainRelative),external_resource:uri=>{
      const data=resources.get(uri);if(!data)throw Error(`Undeclared external resource: ${uri}`);return data;
    },
  }));
  const manifest={
    source:portable(mainRelative),
    files:[...files].map(([name,value])=>({uri:'assets/'+portable(name),sha256:digest(value.bytes),bytes:value.bytes.length,runtime:value.runtime})),
    animations:(document.animations??[]).map((clip,index)=>({index,name:clip.name??String(index)})),
    materials:(document.materials??[]).map((material,index)=>({index,name:material.name??String(index)})),
    validation:gltfValidationSummary3D(validation),
  };
  const project={format:'animweaver.project-3d',version:2,key:'asset-study',revision:1,
    assets:[{key:'subject',uri:'assets/'+portable(mainRelative),sha256:digest(bytes)}],
    instances:[{key:'subject',asset:'subject'}],shots:[{key:'study',duration:6,fps:30}],
    metadata:{resource_manifest:'asset-info.json'}};
  // Validate everything before creating the delivery directory. Existing user files are never replaced.
  await mkdir(dirname(output),{recursive:true});await mkdir(output);
  for(const [name,value] of files){
    const target=resolve(output,'assets',name);contained(resolve(output,'assets'),target);
    await mkdir(dirname(target),{recursive:true});await writeFile(target,value.bytes,{flag:'wx'});
  }
  for(const name of ['production.mjs','README.md'])await copyFile(join(here,'templates/asset-production',name),join(output,name),constants.COPYFILE_EXCL);
  await writeFile(join(output,'project3d.json'),JSON.stringify(project,null,2)+'\n',{flag:'wx'});
  await writeFile(join(output,'asset-info.json'),JSON.stringify(manifest,null,2)+'\n',{flag:'wx'});
  return {directory:output,entry:join(output,'production.mjs'),files:manifest.files.length,
    animations:manifest.animations,materials:manifest.materials,validation:manifest.validation};
}
