import {createCanvasSession} from 'animweaver/three-render-session.mjs';
import {openSceneLayer} from 'animweaver/cutout-layer.mjs';

export async function createProduction({canvas, width, height}) {
  const ctx = canvas.getContext('2d');
  const layer = source === 'scene.json' && await openSceneLayer(new URL(source, import.meta.url));
  const image = !layer && source && new Image();
  if (image) {
    image.src = new URL(source, import.meta.url).href;
    await image.decode();
  }
  const session = createCanvasSession({
    canvas, fps: 30, frameCount: layer ? Math.ceil(layer.scene.spec.duration * 30) : 180,
    draw({frame, time}) {
      ctx.reset();
      if (!layer) {
        ctx.fillStyle = '#ffffff';
        ctx.fillRect(0, 0, width, height);
      }
      // Author the layers at this absolute frame or time. The initial artwork stays still.
      const art = layer ? layer.sample(time) : image;
      if (art) {
        const fit = Math.min(width / art.width, height / art.height);
        const w = art.width * fit, h = art.height * fit;
        ctx.drawImage(art, (width - w) / 2, (height - h) / 2, w, h);
      }
    },
  });
  return {session, dispose() { if (layer) layer.dispose(); session.dispose(); }};
}
