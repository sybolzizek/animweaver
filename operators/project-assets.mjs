import {LoadingManager} from 'three';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
import {MeshoptDecoder} from 'meshoptimizer';
import {openThreeProject3D} from '../runtime/three-project-runtime.mjs';

const hex=bytes=>[...bytes].map(value=>value.toString(16).padStart(2,'0')).join('');
const mediaType=url=>({png:'image/png',jpg:'image/jpeg',jpeg:'image/jpeg',webp:'image/webp',
  gltf:'model/gltf+json',bin:'application/octet-stream',ktx2:'image/ktx2'})[new URL(url).pathname.split('.').pop().toLowerCase()]??'application/octet-stream';

/** Resolves Project3D URIs without changing the persisted project or native objects. */
export async function openProductionProject3D(projectUrl,{resources,loader_factory,fetch:fetchImpl=globalThis.fetch}={}){
  const url=new URL(projectUrl,globalThis.location?.href);
  const get=async target=>{
    const response=await fetchImpl(target);
    if(!response.ok)throw Error(`Cannot load production resource (${response.status}): ${target}`);
    return new Uint8Array(await response.arrayBuffer());
  };
  const project=JSON.parse(new TextDecoder().decode(await get(url.href)));
  const urls=new Map(),cache=new Map();
  try{
    if(resources){
      for(const file of resources){
        if(file.runtime===false)continue;
        const absolute=new URL(file.uri,url).href;
        const bytes=await get(absolute);
        const hash=hex(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)));
        if(hash!==file.sha256)throw Error(`Production resource sha256 does not match: ${file.uri}`);
        cache.set(absolute,bytes);
        urls.set(absolute,URL.createObjectURL(new Blob([bytes],{type:mediaType(absolute)})));
      }
    }
    const resolved={...project,assets:project.assets.map(asset=>{
      const uri=new URL(asset.uri,url).href;
      return {...asset,uri,base_uri:asset.base_uri?new URL(asset.base_uri,url).href:new URL('.',uri).href};
    })};
    const manager=new LoadingManager();
    manager.setURLModifier(resource=>{
      if(resource.startsWith('data:')||resource.startsWith('blob:'))return resource;
      const mapped=urls.get(new URL(resource,url).href);
      if(resources&&!mapped)throw Error(`Resource is not in the supplied manifest: ${resource}`);
      return mapped??resource;
    });
    const loader=loader_factory?loader_factory(manager):new GLTFLoader(manager).setMeshoptDecoder(MeshoptDecoder);
    const runtime=await openThreeProject3D(resolved,{
      read:asset=>cache.get(asset.uri)??get(asset.uri),loader:()=>loader,
    });
    let disposed=false;
    return {project,runtime,dispose(){
      if(disposed)return;disposed=true;
      runtime.dispose();for(const value of urls.values())URL.revokeObjectURL(value);
    }};
  }catch(error){for(const value of urls.values())URL.revokeObjectURL(value);throw error;}
}
