// The gallery works from a local checkout without a server, a build or a CDN.
const studies = [
  {id:'jamie', name:'Jamie', study:'Critical Art', frames:474, fps:30},
  {id:'mo-yuan', name:'Mo Yuan', study:'Portrait', frames:156, fps:24},
  {id:'tifa', name:'Tifa Lockhart', study:'Expression', frames:150, fps:24},
  {id:'johnny', name:'Johnny Silverhand', study:'DeepSeek Flash · Face', frames:156, fps:24},
  {id:'leon', name:'Leon S. Kennedy', study:'Costume', frames:156, fps:24}
];
const get = selector => document.querySelector(selector);
const dialog = get('dialog');
const video = get('video');
const canvas = get('canvas');
const ctx = canvas.getContext('2d', {alpha:false});
const divider = get('#divider');
const playhead = get('#playhead');
let shot = studies[0];
let pass;
function selectStudy(index) {
  shot = studies[index];
  get('.art').src = 'showcase/posters/' + shot.id + '.jpg';
  get('.art').classList.toggle('square', index !== 0);
  get('#shot').textContent = shot.name + (index ? '' : ' · Critical Art');
  get('#format').textContent = (shot.frames / shot.fps).toFixed(2) + ' s  /  ' + shot.fps + ' fps';
  [...get('.strip').children].forEach((item,i) => item.setAttribute('aria-pressed', String(i === index)));
}
studies.forEach(({name,id,study},i) => {
  const item = document.createElement('button');
  item.className = 'study';
  item.innerHTML = `<img src="showcase/posters/${id}.jpg" alt=""><span class="kicker"><b>0${i+1}</b>${study}</span><strong>${name}</strong>`;
  item.onclick = () => {
    selectStudy(i);
    get('.hero').scrollIntoView({block:'nearest'});
  };
  get('.strip').append(item);
});
selectStudy(0);

function frame() {
  return Math.min(shot.frames - 1, Math.floor(video.currentTime * shot.fps + 1e-5));
}
function seek(index) {
  video.currentTime = (Math.max(0, Math.min(shot.frames - 1, index)) + 0.1) / shot.fps;
}
// Both halves come from one decoded frame, including during seeks and slow playback.
function paint() {
  if (pass !== 'wipe' || !dialog.open || video.readyState < 2) return;
  const w = video.videoWidth / 2, h = video.videoHeight;
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const x = Math.round(w * divider.valueAsNumber / 100);
  if (x) ctx.drawImage(video,0,0,x,h,0,0,x,h);
  if (x < w) ctx.drawImage(video,w+x,0,w-x,h,x,0,w-x,h);
}
let repaint;
function animate() {
  if (repaint !== undefined) {
    if (video.cancelVideoFrameCallback) video.cancelVideoFrameCallback(repaint);
    else cancelAnimationFrame(repaint);
    repaint = undefined;
  }
  paint();
  if (pass !== 'wipe' || !dialog.open || video.paused) return;
  repaint = video.requestVideoFrameCallback?.(animate) ?? requestAnimationFrame(animate);
}
divider.oninput = () => {
  divider.parentElement.style.setProperty('--x', divider.value + '%');
  divider.setAttribute('aria-valuetext', divider.value + '% clay');
  paint();
};
get('#toggle').onclick = () => video.paused ? video.play().catch(() => {}) : video.pause();
playhead.oninput = () => {
  video.pause();
  seek(playhead.valueAsNumber - 1);
};
video.onplay = video.onpause = () => {
  get('#toggle').textContent = video.paused ? 'Play' : 'Pause';
  animate();
};
video.onloadeddata = paint;
function openPass(next) {
  const opening = !dialog.open;
  if (!opening && next === pass) return;
  const resume = opening || !video.paused;
  const start = opening ? 0 : frame();
  pass = next;
  const wipe = pass === 'wipe';
  const film = view => 'showcase/' + view + '/' + shot.id + '.mp4';
  const path = film(wipe ? 'compare' : pass);
  get('.mp4').href = film(pass);
  dialog.classList.toggle('wiping',wipe);
  video.controls = !wipe;
  playhead.max = shot.frames;
  get('#now').textContent = shot.name;
  dialog.classList.toggle('wide', shot.id === 'jamie');
  video.setAttribute('aria-label', shot.name + ' · ' +
    (pass === 'compare' || wipe ? 'Clay on the left, final on the right' : pass));
  document.querySelectorAll('.passes button').forEach(button =>
    button.setAttribute('aria-pressed', String(button.dataset.pass === pass)));
  if (opening) {
    divider.value = 50;
    divider.oninput();
    dialog.showModal();
  }
  if (!opening && video.getAttribute('src') === path) {
    animate();
    return;
  }
  ctx.clearRect(0,0,canvas.width,canvas.height);
  video.onloadedmetadata = () => { if (start) seek(start); };
  video.src = path;
  if (resume) video.play().catch(() => {}); // Native controls stay available if autoplay is blocked.
}
function step(n) {
  if (!video.readyState) return;
  video.pause();
  seek(frame() + n);
}
document.querySelectorAll('[data-pass]').forEach(b => b.onclick = () => openPass(b.dataset.pass));
document.querySelectorAll('[data-step]').forEach(b => b.onclick = () => step(Number(b.dataset.step)));
video.ontimeupdate = () => {
  playhead.value = frame() + 1;
  get('output').textContent = String(frame() + 1).padStart(3,'0') + ' / ' + shot.frames;
};
video.onseeked = () => { video.ontimeupdate(); paint(); };
get('.close').onclick = () => dialog.close();
dialog.onclose = () => video.pause();
dialog.onkeydown = e => {
  if (e.target === video || e.target.matches('input') || !['ArrowLeft','ArrowRight'].includes(e.key)) return;
  e.preventDefault();
  step(e.key === 'ArrowRight' ? 1 : -1);
};
