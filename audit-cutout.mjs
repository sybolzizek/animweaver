import {launchBrowser,sceneBundle,openScenePage,recordSeams} from './cutout-host.mjs';

const [specFile, requestedFps, requestedMaxFrames, requestedPopRatio,backend='auto'] = process.argv.slice(2);
const fps = Number(requestedFps);
const maxFrames = Number(requestedMaxFrames);
const popRatio = Number(requestedPopRatio);
if (!Number.isFinite(fps) || fps < 1 || fps > 60) throw Error('Audit fps must be 1-60');
if (!Number.isInteger(maxFrames) || maxFrames < 2 || maxFrames > 1200) throw Error('Audit maxFrames must be 2-1200');
if (!Number.isFinite(popRatio) || popRatio < 1.5 || popRatio > 20) throw Error('Audit popRatio must be 1.5-20');

const bundle=await sceneBundle(specFile);
const {spec}=bundle;

function eventTimes() {
  const events = new Map();
  const groups = new Map(spec.groups.map(node => [node.key, node]));
  const usesLocalTime = node => {
    let current = node;
    while (current) {
      if (current.local_time) return true;
      current = current.parent == null ? null : groups.get(current.parent);
    }
    return false;
  };
  const addEvent = (time, reason) => {
    if (!Number.isFinite(time) || time < 0 || time > spec.duration) return;
    const key = Number(time.toFixed(6));
    if (!events.has(key)) events.set(key, new Set());
    events.get(key).add(reason);
  };
  addEvent(0, 'scene:start');
  addEvent(spec.duration, 'scene:end');
  for (const node of [...spec.groups, ...spec.layers]) {
    // Local tracks can cross the same key many times. The regular frame pass
    // still samples them; do not mislabel a local key value as a global second.
    if (usesLocalTime(node)) continue;
    for (const pose of node.motion ?? []) addEvent(pose.time, `motion:${node.key}`);
    for (const key of node.opacity ?? []) addEvent(key.time, `opacity:${node.key}`);
  }
  for (const layer of spec.layers) {
    if (usesLocalTime(layer)) continue;
    for (const key of layer.depth ?? []) addEvent(key.time, `depth:${layer.key}`);
    for (const key of layer.appearance?.light ?? []) addEvent(key.time, `light:${layer.key}`);
  }
  for (const key of spec.camera?.motion ?? []) addEvent(key.time, 'camera:motion');
  for (const [index, shake] of (spec.camera?.shakes ?? []).entries()) {
    const end = shake.time + shake.duration;
    addEvent(shake.time, `camera:shake:start:${index}`);
    addEvent(shake.time + Math.min(shake.duration / 2, 0.25 / shake.frequency), `camera:shake:impact:${index}`);
    addEvent(end, `camera:shake:end:${index}`);
  }
  for (const [kind, rows] of [['seam', spec.seams ?? []], ['matte', spec.mattes ?? []]]) {
    for (const row of rows) for (const [start, end] of row.windows ?? []) {
      const label = row.key ?? `${row.target}:${row.mask}`;
      addEvent(start, `${kind}:start:${label}`);
      addEvent(end, `${kind}:end:${label}`);
      addEvent(Math.max(start, end - 1 / fps), `${kind}:inside:${label}`);
    }
  }
  return [...events.entries()].sort((a, b) => a[0] - b[0]).map(([time, reasons]) => ({
    time, reasons:[...reasons].sort(),
  }));
}

const browser=await launchBrowser();
try {
  const page=await openScenePage(browser,bundle,backend);
  await page.evaluate(() => {
    const {canvas,scene,coverage,sample}=window.layer;
    const audit=document.createElement('canvas');
    const width = Math.min(320, canvas.width);
    audit.width = width;
    audit.height = Math.max(1, Math.round(canvas.height * width / canvas.width));
    const context = audit.getContext('2d', {willReadFrequently:true});
    window.auditScene = {
      sample(time) {
        sample(time);
        context.clearRect(0, 0, audit.width, audit.height);
        context.drawImage(canvas, 0, 0, audit.width, audit.height);
        return {
          pixels:Array.from(context.getImageData(0, 0, audit.width, audit.height).data),
          seams:scene.seamStatus(),
        };
      },
      event(time) {
        sample(time);
        return {coverage:coverage(), seams:scene.seamStatus()};
      },
      size:[audit.width, audit.height],
    };
  });

  const nominalFrames = Math.max(2, Math.ceil(spec.duration * fps) + 1);
  const frames = Math.min(maxFrames, nominalFrames);
  const effectiveFps = (frames - 1) / spec.duration;
  const differences = [];
  const alphaRatios = [];
  const seamReport = new Map();
  let previous = null;
  for (let i = 0; i < frames; i++) {
    const time = i * spec.duration / (frames - 1);
    const sample = await page.evaluate(time => window.auditScene.sample(time), time);
    const pixels = sample.pixels;
    let translucent = 0;
    for (let p = 3; p < pixels.length; p += 4) if (pixels[p] < 255) translucent++;
    alphaRatios.push(translucent / (pixels.length / 4));
    if (previous) {
      let total = 0;
      for (let p = 0; p < pixels.length; p++) total += Math.abs(pixels[p] - previous[p]);
      differences.push({time, mean_absolute_delta:total / pixels.length});
    }
    previous = pixels;
    recordSeams(seamReport,sample.seams,{time,audit:true});
  }

  const popCandidates = [];
  for (let i = 1; i < differences.length - 1; i++) {
    const neighbour = (differences[i - 1].mean_absolute_delta + differences[i + 1].mean_absolute_delta) / 2;
    const ratio = differences[i].mean_absolute_delta / Math.max(neighbour, 1e-6);
    if (ratio >= popRatio && differences[i].mean_absolute_delta >= 0.25) {
      popCandidates.push({
        kind:'isolated_delta',
        time:Number(differences[i].time.toFixed(6)),
        mean_absolute_delta:Number(differences[i].mean_absolute_delta.toFixed(6)),
        neighbour_ratio:Number(ratio.toFixed(3)),
      });
    }
  }
  // A one-frame wrong pose often produces two adjacent deltas: entering the bad
  // frame and returning immediately. Compare that pair with its outer neighbours.
  for (let i = 1; i < differences.length - 2; i++) {
    const outer = (differences[i - 1].mean_absolute_delta + differences[i + 2].mean_absolute_delta) / 2;
    const pair = Math.min(differences[i].mean_absolute_delta, differences[i + 1].mean_absolute_delta);
    const ratio = pair / Math.max(outer, 1e-6);
    if (ratio >= popRatio && pair >= 0.25) {
      popCandidates.push({
        kind:'return_pair',
        time:Number(differences[i].time.toFixed(6)),
        end_time:Number(differences[i + 1].time.toFixed(6)),
        mean_absolute_delta:Number(pair.toFixed(6)),
        neighbour_ratio:Number(ratio.toFixed(3)),
      });
    }
  }

  const events = [];
  for (const event of eventTimes()) {
    const result = await page.evaluate(time => window.auditScene.event(time), event.time);
    events.push({...event, ...result});
  }
  const maxBy = (rows, field) => rows.reduce((best, row) =>
    !best || row[field] > best[field] ? row : best, null);
  const maxExposed = maxBy(events.map(row => ({time:row.time, pixels:row.coverage.exposed})), 'pixels');
  const maxUnfilled = maxBy(events.map(row => ({time:row.time, pixels:row.coverage.unfilled})), 'pixels');
  const maxAlpha = Math.max(...alphaRatios);
  const warnings = [];
  if (maxUnfilled?.pixels) warnings.push('unfilled_pixels_at_key_event');
  if ([...seamReport.values()].some(row => row.counts.too_wide)) warnings.push('seam_span_exceeded');
  if (popCandidates.length) warnings.push('single_frame_jump_candidates');
  if (maxAlpha > 0 && !spec.backing) warnings.push('transparent_output_without_backing');

  console.log(JSON.stringify({
    scene:specFile,
    backend:backend==='auto'?bundle.backend:backend,
    duration:spec.duration,
    requested_fps:fps,
    effective_fps:effectiveFps,
    frames_sampled:frames,
    downsample_size:await page.evaluate(() => window.auditScene.size),
    max_translucent_ratio:Number(maxAlpha.toFixed(8)),
    max_exposed:maxExposed,
    max_unfilled:maxUnfilled,
    seam_report:[...seamReport.values()],
    pop_candidates:popCandidates,
    events,
    warnings,
  }));
} finally {
  await browser.close();
}
