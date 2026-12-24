// Regenerate the five paired films and their silent GitHub previews.
// Requires FFmpeg with drawtext, libx264 and libwebp_anim, plus ffprobe.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {existsSync, mkdirSync} from 'node:fs';

const cwd = import.meta.dirname;
const font = [
  process.env.ANIMWEAVER_LABEL_FONT,
  'C:/Windows/Fonts/consolab.ttf',
  '/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf',
  '/System/Library/Fonts/Supplemental/Courier New Bold.ttf',
].find(path => path && existsSync(path));
if (!font) throw Error('Set ANIMWEAVER_LABEL_FONT to a bold monospace font file.');
const fontfile = font.replaceAll('\\', '/').replace(':', '\\:');

function timing(path) {
  const {streams:[info], frames} = JSON.parse(execFileSync('ffprobe', [
    '-v','error','-select_streams','v:0','-show_entries',
    'stream=width,height,avg_frame_rate,duration:frame=best_effort_timestamp_time',
    '-of','json',path
  ], {cwd, windowsHide:true}));
  return {...info, timestamps:frames.map(f => f.best_effort_timestamp_time)};
}

function label(text, x, color) {
  return [
    `drawbox=x=${x}:y=20:w=118:h=46:color=0x100f14@0.87:t=fill`,
    `drawbox=x=${x}:y=20:w=6:h=46:color=${color}:t=fill`,
    `drawtext=fontfile='${fontfile}':text=${text}:fontsize=30:fontcolor=0xfff7eb:x=${x+62}-tw/2:y=43-th/2`
  ];
}

mkdirSync(new URL('compare/',import.meta.url), {recursive:true});
for (const id of ['jamie','mo-yuan','tifa','johnny','leon']) {
  const clay = 'clay/' + id + '.mp4', final = 'final/' + id + '.mp4';
  const name = 'compare/' + id;
  const source = timing(clay);
  assert.deepEqual(timing(final),source,'Frame alignment mismatch in ' + id);
  const width = source.width * 2;
  const filters = [
    '[0:v][1:v]hstack=inputs=2',
    `drawbox=x=${source.width-1}:y=0:w=2:h=ih:color=0x100f14@0.85:t=fill`,
    ...label('CLAY',20,'0xfff7eb'), ...label('FINAL',width-138,'0xff5028'),
    'split=2[film][small]'
  ].join(',');
  const preview = id === 'jamie' ? 'fps=10,scale=1024:288' : 'fps=12,scale=768:384';
  execFileSync('ffmpeg', [
    '-v','error','-xerror','-y','-threads','2','-i',clay,'-threads','2','-i',final,
    '-filter_complex_threads','2','-filter_complex',filters+';[small]'+preview+':flags=lanczos,format=bgra[web]',
    '-map','[film]','-map','1:a?','-c:a','copy','-c:v','libx264','-threads','4','-preset','medium',
    '-crf','17','-pix_fmt','yuv420p','-colorspace','bt709','-movflags','+faststart',name+'.mp4',
    '-map','[web]','-an','-c:v','libwebp_anim','-quality','68','-compression_level','4','-loop','0',name+'.webp'
  ], {cwd, windowsHide:true, stdio:'inherit'});
  assert.deepEqual(timing(name+'.mp4'),{...source,width});
  console.log(id, width+'x'+source.height, source.timestamps.length+' aligned frames');
}
