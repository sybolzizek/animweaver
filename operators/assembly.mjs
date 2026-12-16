import {Vector3} from 'three';

/** Explicit parent-local offsets from a captured native pose. No easing or staging policy. */
export function createExplodedAssembly3D(parts){
  const records=parts.map(({object,offset})=>{
    if(!object?.isObject3D||!Array.isArray(offset)||offset.length!==3||!offset.every(Number.isFinite))throw Error('Assembly part needs an Object3D and finite offset');
    return {object,parent:object.parent,rest:object.position.clone(),offset:new Vector3(...offset)};
  });
  return {
    parts:records,
    sample(amount){
      if(!Number.isFinite(amount))throw Error('Assembly amount must be finite');
      for(const part of records){
        if(part.object.parent!==part.parent)throw Error('Assembly part was reparented; capture its new rest pose');
        part.object.position.copy(part.rest).addScaledVector(part.offset,amount);
      }
    },
    reset(){for(const part of records)part.object.position.copy(part.rest);},
  };
}
