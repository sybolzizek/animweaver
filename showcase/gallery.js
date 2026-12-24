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
function openPass(next) {
  const opening = !dialog.open;
  if (!opening && next === pass) return;
  const resume = opening || !video.paused;
  const start = opening ? 0 : frame();
  pass = next;
  get('#now').textContent = shot.name;
  dialog.classList.toggle('wide', shot.id === 'jamie');
  video.setAttribute('aria-label', shot.name + ' · ' +
    (pass === 'compare' ? 'Clay on the left, final on the right' : pass));
  document.querySelectorAll('.passes button').forEach(button =>
    button.setAttribute('aria-pressed', String(button.dataset.pass === pass)));
  if (opening) dialog.showModal();
  video.onloadedmetadata = () => { if (start) seek(start); };
  video.src = get('.mp4').href = 'showcase/' + pass + '/' + shot.id + '.mp4';
  if (resume) video.play().catch(() => {}); // Native controls stay available if autoplay is blocked.
}
function step(n) {
  if (!video.readyState) return;
  video.pause();
  seek(frame() + n);
}
document.querySelectorAll('[data-pass]').forEach(b => b.onclick = () => openPass(b.dataset.pass));
document.querySelectorAll('[data-step]').forEach(b => b.onclick = () => step(Number(b.dataset.step)));
video.ontimeupdate = video.onseeked = () => {
  get('output').textContent = String(frame() + 1).padStart(3,'0') + ' / ' + shot.frames;
};
get('.close').onclick = () => dialog.close();
dialog.onclose = () => video.pause();
dialog.onkeydown = e => {
  if (e.target === video || !['ArrowLeft','ArrowRight'].includes(e.key)) return;
  e.preventDefault();
  step(e.key === 'ArrowRight' ? 1 : -1);
};
