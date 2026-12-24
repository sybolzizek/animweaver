// Run from the checkout with Node and an H.264-capable Chrome. --covers refreshes the two README banners.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {readFile} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import {launchBrowser} from '../runtime/cutout-host.mjs';

const root = new URL('../',import.meta.url);
const browser = await launchBrowser();
try {
  const page = await browser.newPage({viewport:{width:1600,height:1000}});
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
  if (process.argv.includes('--covers')) {
    const css = await page.addStyleTag({content:`
      .controls button { display:none }
      .controls:after { content:'▶   PLAY FULL FILM';font:700 1.2cqw Consolas,monospace;letter-spacing:.06em }
      .meta { bottom:18% }
      .tag { font-size:1.22cqw }
      #format { font-size:1.1cqw }
    `});
    for (const pass of ['final','clay']) {
      const still = execFileSync('ffmpeg',['-v','error','-i',fileURLToPath(new URL('showcase/'+pass+'/jamie.mp4',root)),
        '-vf','select=eq(n\\,99)','-frames:v','1','-f','image2pipe','-vcodec','png','-'],{maxBuffer:5e6,windowsHide:true});
      await page.evaluate(async ({pass,url}) => {
        const image = document.querySelector('.art');
        image.src = url;
        await image.decode();
        document.querySelector('#shot').textContent = pass === 'final' ? 'Jamie · Critical Art' : 'Jamie · Clay render';
      },{pass,url:'data:image/png;base64,'+still.toString('base64')});
      await page.locator('.hero').screenshot({path:fileURLToPath(new URL('showcase/'+pass+'/cover.jpg',root)),quality:93});
    }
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
    assert.ok(src.startsWith('showcase/' + pass + '/'));
    assert.equal(await page.locator('.mp4').getAttribute('href'), src);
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
    await page.keyboard.press('Escape');
    await page.waitForSelector('dialog',{state:'hidden'});
    console.log(await study.locator('strong').innerText(),before.frame,'compare / clay / final OK');
  }
  assert.deepEqual(errors,[]);
} finally {
  await browser.close();
}
