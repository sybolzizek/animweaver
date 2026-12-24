import {assertLocalTime, localTimeAt, sceneBackend} from './cutout-timeline.mjs';

// One sampling interface for CLI productions, direct shots, audits and films.
export async function openSceneLayer(source, {
  backend='auto', clock, canvas=document.createElement('canvas'),
}={}) {
  const url=new URL(source,document.baseURI);
  assertLocalTime(clock,'Scene layer');
  if(!['auto','three','canvas2d'].includes(backend))throw Error('Unknown scene render backend');
  if(backend==='auto'){
    const response=await fetch(url);
    if(!response.ok)throw Error('Cannot load scene '+url);
    const spec=await response.json();
    backend=sceneBackend(spec);
  }
  const scene=backend==='three'
    ?await (await import('./three-scene.mjs')).loadThreeScene(canvas,url,{sceneRoot:new URL('scenes/',url)})
    :await (await import('./cutout-scene.mjs')).loadCutoutScene(canvas,url);
  let probe;
  function missing(){
    if(!probe){
      const buffer=document.createElement('canvas');
      buffer.width=canvas.width;
      buffer.height=canvas.height;
      probe=buffer.getContext('2d',{willReadFrequently:true});
      probe.globalCompositeOperation='copy';
    }
    probe.drawImage(canvas,0,0);
    const rgba=probe.getImageData(0,0,canvas.width,canvas.height).data;
    let count=0;
    for(let i=3;i<rgba.length;i+=4)if(rgba[i]<255)count++;
    return count;
  }
  return {
    canvas,scene,backend,missing,
    coverage(){
      if(scene.coverage)return scene.coverage();
      const unfilled=missing();
      if(!scene.spec.backing)return {exposed:unfilled,unfilled};
      scene.backing(false);
      try{return {exposed:missing(),unfilled};}
      finally{scene.backing(true);}
    },
    sample(time){
      scene.seek(localTimeAt(clock,time));
      return canvas;
    },
    dispose(){scene.dispose?.();},
  };
}
