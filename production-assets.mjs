import {readFile, realpath, mkdir, writeFile, copyFile, constants} from 'node:fs/promises';
import {existsSync} from 'node:fs';
import {dirname, resolve, relative, isAbsolute, join, sep, extname} from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {createHash} from 'node:crypto';
import {validateGltf3D, assertValidGltf3D, gltfValidationSummary3D} from './three-asset-pipeline.mjs';

const here=dirname(fileURLToPath(import.meta.url));
const digest=bytes=>createHash('sha256').update(bytes).digest('hex');
const portable=path=>path.split(sep).join('/');

function sourceTimeline(document){
  const {nodes=[],animations=[],accessors=[]}=document;
  const timing=nodes.find(node=>node.extras?.aw_fps>0)?.extras;
  const fps=Number.isFinite(timing?.aw_fps)?timing.aw_fps:30;
  const parts=nodes.flatMap(({name,extras},node)=>extras?.aw_part
    ?[{node,name,part:extras.aw_part,source:extras.aw_source}]:[]);
  const firstByName=new Map();
  const clips=animations.map((clip,index)=>{
    // Match GLTFLoader's generated names too, e.g. a later explicit "animation_0".
    const nativeName=clip.name||'animation_'+index;
    if(!firstByName.has(nativeName))firstByName.set(nativeName,index);
    const end=clip.samplers.reduce((last,s)=>Math.max(last,accessors[s.input].max?.[0]??0),0);
    return {index,name:clip.name||String(index),duration:end};
  });
  // Blender exports one synchronized scene clip. Independent takes in other
  // assets need separate shots, never simultaneous full-weight playback.
  const shots=clips.filter(c=>c.duration>0).map(({index,name,duration},i)=>{
    const frames=clips.length===1 && Number.isSafeInteger(timing?.aw_frames) && timing.aw_frames>0
      ?timing.aw_frames:Math.max(1,Math.ceil(duration*fps-1e-5));
    // Preserve name-first string references unless a name shadows the index.
    const ref=name.trim()&&firstByName.get(name)===index?name:firstByName.has(String(index))?index:String(index);
    return {key:i?'take-'+index:'study',duration:frames/fps,fps,
      clips:[{key:'source',instance:'subject',clip:ref,loop:'once'}]};
  });
  return {parts,clips,shots:shots.length?shots:[{key:'study',duration:6,fps:30}]};
}

function contained(root,path){
  const name=relative(root,path);
  if(isAbsolute(name)||name==='..'||name.startsWith('..'+sep))throw Error(`Asset dependency leaves --asset-root: ${path}`);
  return name;
}

/** Copies original asset bytes and explicitly referenced local resources into an editable project. */
async function readProductionAsset({input,assetRoot,include=[]}){
  const source=await realpath(resolve(input));
  const root=await realpath(resolve(assetRoot??dirname(source)));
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
  const {parts,clips,shots}=sourceTimeline(document);
  const manifest={
    source:portable(mainRelative),
    files:[...files].map(([name,value])=>({uri:'assets/'+portable(name),sha256:digest(value.bytes),bytes:value.bytes.length,runtime:value.runtime})),
    parts,animations:clips,
    materials:(document.materials??[]).map((material,index)=>({index,name:material.name??String(index),
      approximation:material.extras?.aw_approximation})),
    validation:gltfValidationSummary3D(validation),
  };
  const project={format:'animweaver.project-3d',version:2,key:'asset-study',revision:1,
    assets:[{key:'subject',uri:'assets/'+portable(mainRelative),sha256:digest(bytes)}],
    instances:[{key:'subject',asset:'subject'}],shots,
    metadata:{resource_manifest:'asset-info.json'}};
  return {files,manifest,project,document};
}

export async function inspectProductionAsset(input,assetRoot){
  const {manifest,project,document}=await readProductionAsset({input,assetRoot});
  const nodes=document.nodes??[];
  return {kind:'gltf',...manifest,shots:project.shots,
    meshes:nodes.flatMap((n,index)=>n.mesh===undefined?[]:[{index,name:n.name,skin:n.skin,
      materials:document.meshes[n.mesh].primitives.map(p=>p.material)}]),
    rigs:(document.skins??[]).map(s=>({name:s.name,bones:s.joints.map(j=>nodes[j].name??j)}))};
}

export async function stageProductionAsset({input,out,assetRoot,include=[]}){
  const output=resolve(out);
  if(existsSync(output))throw Error('Output directory already exists; choose a new directory');
  const {files,manifest,project}=await readProductionAsset({input,assetRoot,include});
  await mkdir(dirname(output),{recursive:true});await mkdir(output);
  for(const [name,value] of files){
    const target=resolve(output,'assets',name);contained(resolve(output,'assets'),target);
    await mkdir(dirname(target),{recursive:true});await writeFile(target,value.bytes,{flag:'wx'});
  }
  for(const name of ['production.mjs','README.md'])await copyFile(join(here,'templates/asset-production',name),join(output,name),constants.COPYFILE_EXCL);
  await writeFile(join(output,'project3d.json'),JSON.stringify(project,null,2)+'\n',{flag:'wx'});
  await writeFile(join(output,'asset-info.json'),JSON.stringify(manifest,null,2)+'\n',{flag:'wx'});
  return {directory:output,entry:join(output,'production.mjs'),files:manifest.files.length,
    animations:manifest.animations,parts:manifest.parts,materials:manifest.materials,validation:manifest.validation};
}
