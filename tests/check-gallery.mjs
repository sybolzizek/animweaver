// --covers refreshes the original banners. --wipe-cover captures the split README banner.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {readFile} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import {launchBrowser} from '../runtime/cutout-host.mjs';

const root = new URL('../',import.meta.url);
const browser = await launchBrowser();
try {
  const page = await browser.newPage({viewport:{width:1600,height:1000},hasTouch:true});
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.goto(new URL('index.html',root).href);
  const pkg = JSON.parse(await readFile(new URL('package.json', root),'utf8'));
  assert.ok((await page.locator('footer').innerText()).includes(pkg.version));
  assert.equal(await page.locator('.study').count(), 5);
  assert.ok(await page.evaluate(() => [...document.images].every(i => i.naturalWidth > 0)));
  for (const width of [320,390,700,1024,1600]) {
    await page.setViewportSize({width,height:900});
    assert.equal(await page.evaluate(() => document.body.scrollWidth <= innerWidth),true);
  }
  const wipeCover = process.argv.includes('--wipe-cover');
  if (process.argv.includes('--covers') || wipeCover) {
    const css = await page.addStyleTag({content:`
      .controls button { display:none }
      .controls:after { content:'▶   PLAY FULL FILM';font:700 1.2cqw Consolas,monospace;letter-spacing:.06em }
      .meta { bottom:18% }
      .tag { font-size:1.22cqw }
      #format { font-size:1.1cqw }
      .hero .seam { position:absolute; inset:0 auto 0 65.5%; width:2px; background:#fff4daab }
      .seam:before,.seam:after { position:absolute; bottom:9%; padding:.46em .65em; background:#0c0c0ed9;
        font:bold 1.2cqw/1 Consolas,monospace; letter-spacing:.08em }
      .seam:before { content:'CLAY';right:1cqw;border-left:3px solid var(--white) }
      .seam:after { content:'FINAL';left:1cqw;border-left:3px solid var(--orange) }
    `});
    for (const pass of (wipeCover ? ['clay','final'] : ['final','clay'])) {
      const still = execFileSync('ffmpeg',['-v','error','-i',fileURLToPath(new URL('showcase/'+pass+'/jamie.mp4',root)),
        '-vf','select=eq(n\\,99)','-frames:v','1','-f','image2pipe','-vcodec','png','-'],{maxBuffer:5e6,windowsHide:true});
      await page.evaluate(async ({pass,url,wipeCover}) => {
        const base = document.querySelector('.art');
        const image = wipeCover && pass === 'final' ? base.cloneNode() : base;
        if (image !== base) {
          // Follow the nose in the cover frame. The films themselves split at 50%.
          image.style.clipPath = 'inset(0 0 0 52.08333%)';
          base.after(image);
          const seam = document.createElement('div');
          seam.className = 'seam';
          base.parentElement.append(seam);
        }
        image.src = url;
        await image.decode();
        document.querySelector('#shot').textContent = pass === 'final' ? 'Jamie · Critical Art' : 'Jamie · Clay render';
      },{pass,wipeCover,url:'data:image/png;base64,'+still.toString('base64')});
      if (wipeCover && pass === 'clay') continue;
      const folder = wipeCover ? 'wipe' : pass;
      await page.locator('.hero').screenshot({path:fileURLToPath(new URL('showcase/'+folder+'/cover.jpg',root)),quality:93});
    }
    if (wipeCover) await page.locator('.art + .art,.seam').evaluateAll(nodes => nodes.forEach(n => n.remove()));
    await css.evaluate(node=>node.remove());
  }
  const ready = () => page.waitForFunction(() => {
    const v = document.querySelector('video');
    if (v.error) throw Error(v.error.message);
    return v.readyState >= 2 && !v.seeking && v.currentSrc === v.src;
  },null,{timeout:6000});
  const stats = () => page.evaluate(() => {
    const v = document.querySelector('video');
    return { duration:v.duration, width:v.videoWidth, height:v.videoHeight, paused:v.paused,
      frame:document.querySelector('output').value };
  });
  async function checkView(pass) {
    await ready();
    const src = await page.locator('video').getAttribute('src');
    assert.ok(src.startsWith('showcase/' + (pass === 'wipe' ? 'compare' : pass) + '/'));
    const href = await page.locator('.mp4').getAttribute('href');
    assert.equal(href, pass === 'wipe' ? src.replace('/compare/', '/wipe/') : src);
    assert.equal(await page.locator('.passes [aria-pressed=true]').getAttribute('data-pass'),pass);
    assert.ok(await page.locator('dialog').evaluate(d =>
      d.scrollWidth <= d.clientWidth && d.scrollHeight <= d.clientHeight));
  }
  const views = [[320,640],[740,360],[1600,900],[390,844],[1024,768]];
  for (const [index,study] of (await page.locator('.study').all()).entries()) {
    const [width,height] = views[index];
    await page.setViewportSize({width,height});
    await study.click();
    await page.click('.play');
    await checkView('compare');
    await page.evaluate(() => {
      const v = document.querySelector('video');
      v.pause();
      v.currentTime = v.duration * .53;
    });
    await ready();
    const before = await stats();
    assert.ok(before.duration > 6 && before.paused);
    const single = {...before,width:before.width/2};
    await page.click('.passes [data-pass=clay]');
    await checkView('clay');
    assert.deepEqual(await stats(),single);
    await page.click('[data-step="1"]');
    await ready();
    const stepped = await stats();
    assert.equal(parseInt(stepped.frame),parseInt(before.frame)+1);
    await page.click('.passes [data-pass=final]');
    await checkView('final');
    assert.deepEqual(await stats(),stepped);
    await page.click('.passes [data-pass=compare]');
    await checkView('compare');
    assert.deepEqual(await stats(),{...before,frame:stepped.frame});
    await page.click('[data-step="-1"]');
    await ready();
    assert.deepEqual(await stats(),before);
    await page.click('.passes [data-pass=wipe]');
    await checkView('wipe');
    assert.deepEqual(await stats(),before);
    const canvas = page.locator('canvas');
    assert.deepEqual(await canvas.evaluate(c => [c.width,c.height]),[single.width,single.height]);
    const box = await canvas.boundingBox();
    assert.ok(Math.abs(box.width / box.height - single.width / single.height) < .01);
    const divider = page.locator('#divider');
    await divider.press('ArrowRight');
    assert.equal(await divider.inputValue(),'51');
    // Sample two patches clear of the divider, labels and handle. Only the patch
    // crossed by the wipe should change while the decoded frame stays paused.
    const patch = x => page.screenshot({clip:{x:box.x+x*box.width,y:box.y+.23*box.height,
      width:box.width*.1,height:box.height*.45}});
    const left = await patch(.33), right = await patch(.62);
    await page.touchscreen.tap(box.x+.2*box.width,box.y+.45*box.height);
    assert.ok(Math.abs(Number(await divider.inputValue()) - 20) <= 1);
    assert.deepEqual(await stats(),before);
    assert.ok(!left.equals(await patch(.33)) && right.equals(await patch(.62)));
    await page.locator('#playhead').press('ArrowRight');
    await ready();
    assert.deepEqual(await stats(),{...before,frame:stepped.frame});
    await page.click('#toggle');
    await page.waitForFunction(n => !document.querySelector('video').paused &&
      parseInt(document.querySelector('output').value) > n,parseInt(stepped.frame));
    await page.click('#toggle');
    await page.click('.passes [data-pass=compare]');
    await checkView('compare');
    assert.ok((await stats()).paused && await canvas.isHidden());
    await page.keyboard.press('Escape');
    await page.waitForSelector('dialog',{state:'hidden'});
    console.log(await study.locator('strong').innerText(),before.frame,'compare / wipe / clay / final OK');
  }
  assert.deepEqual(errors,[]);
} finally {
  await browser.close();
}
