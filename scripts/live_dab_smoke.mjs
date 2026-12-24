import assert from 'node:assert/strict';
import { writeFileSync } from 'node:fs';

// Exercise the real pointer path. Count visible previews separately from
// committed revisions, which can finish several frames after pointer-up.
export async function liveDabSmoke({ send, waitFor, width, height, out, exceptions, consoleLines }) {
  const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
  const read = async expression => {
    const {result, exceptionDetails} = await send('Runtime.evaluate', {expression, returnByValue: true});
    if (exceptionDetails) throw Error(exceptionDetails.exception?.description ?? exceptionDetails.text);
    return result.value;
  };
  const wait = async expr => {
    if (!await waitFor(expr, 60000)) throw Error(JSON.stringify({expr, exceptions,
      state: await read('[window.__sdfError, window.__sdfStrokes, document.body.innerText.slice(-300)]')}));
  };
  const click = id => read("document.getElementById('" + id + "').click()");
  const move = (type, offset, dy = 0) => send('Input.dispatchMouseEvent', {
    type, x: width / 2 + offset, y: height / 2 + dy,
    button: 'left', buttons: type === 'mouseReleased' ? 0 : 1, clickCount: 1,
  });
  const capture = async label => {
    const {data} = await send('Page.captureScreenshot', {format:'png'});
    writeFileSync(out.replace(/\.png$/, '') + '-' + label + '.png', Buffer.from(data, 'base64'));
  };
  const patch = async () => (await send('Page.captureScreenshot', {format:'png', clip: {
    x:width/2-80, y:height/2-40, width:160, height:80, scale:1,
  }})).data;
  const stats = '__sdfPerf.snapshot()';
  const strokes = 'window.__sdfStrokes';
  const settled = '!/refining|updating/i.test(document.getElementById("sculpt-lod-stats").innerText)';
  const published = stats + '.some(s => s.kind === "edit-to-submit")';
  const replaced = stats + '.filter(s => s.kind.startsWith("render-")).at(-1)?.liveDabs === 0';
  const summary = values => {
    const a = values.sort((a,b) => a-b);
    const q = p => Math.round(a[Math.ceil(p * a.length)-1] * 10) / 10;
    return {p50:q(.5), p95:q(.95), max:q(1)};
  };
  await wait('window.__sdfReady && window.__sdfFrames > 4');
  assert(await read('!!window.__sdfPerf'), 'Use perf=1');
  await pause(1000);
  await wait(settled);
  const checkErrors = async () => {
    assert(!exceptions.length && !await read('window.__sdfError'), JSON.stringify(exceptions));
    assert(!consoleLines.some(line => /^(error:)|validation error|uncaptured error/i.test(line)), consoleLines.join('\n'));
  };
  const direct = await read('new URL(location.href).searchParams.get("perf_live_dabs")==="0"');
  await read('document.getElementById("brush-cursor").style.visibility="hidden"');
  let previousDeferred = 0;
  for (const [label, tool, sign] of [['first','add',1], ['cut','subtract',-1], ['repeat','add',1]]) {
    await click('sculpt-' + tool);
    await pause(300);
    const before = await read(strokes);
    const original = await patch();
    const start = await read('(__sdfPerf.clear(),performance.now())');
    await move('mousePressed', -62 * sign);
    for (let i=1; i<=60; i++) {
      await move('mouseMoved', sign * (i*2 - 62));
      await pause(16);
    }
    const end = await read('performance.now()');
    if (!direct) {
      await wait(stats + '.some(s => s.kind === "dab-to-submit" && s.liveDabs > 1)');
      assert.equal(await read(stats + '.filter(s => s.kind === "edit-enqueue").length'), 0);
      assert.equal(await read(strokes), before);
      // Compare at rest, after any temporary screen-resolution limit lifts.
      await pause(250);
      assert.notEqual(await patch(), original, 'The held preview must change the rendered surface');
      await capture(label + '-held');
    }
    const up = await read('performance.now()');
    await move('mouseReleased', 58 * sign);
    await wait(published + ' && ' + replaced + ' && ' + strokes + ' > ' + before);
    await wait(settled);
    await pause(300);
    assert.notEqual(await patch(), original, 'The published stroke must change the rendered surface');
    await capture(label + '-settled');
    const events = await read(stats);
    const by = kind => events.filter(s => s.kind === kind);
    const count = await read(strokes) - before;
    const edits = by('edit-enqueue').length;
    const feedback = by(direct ? 'stamp-to-submit' : 'dab-to-submit');
    assert(count > 3 && feedback.length > 0);
    if (!direct) {
      assert.equal(edits, 1);
      assert.equal(count, by('dab-preview').length);
      assert.equal(count, feedback.length);
      assert.equal(count, by('edit-to-submit')[0].stamps);
    }
    const during = kind => by(kind).filter(e => e.start >= start && e.start < end);
    const last = by('stream').filter(s => s.publishedEdit).at(-1);
    const renders = events.filter(s => s.kind.startsWith('render-') && s.start >= last.end);
    const handoff = renders.find(s => !s.liveDabs);
    // Stream counters are cumulative over the lifetime of the renderer.
    const deferred = last.deferredEditCells - previousDeferred;
    previousDeferred = last.deferredEditCells;
    if (!direct) {
      assert(handoff, 'A settled frame must retire the preview');
      if (deferred) assert(renders[0].liveDabs, 'Coarse publication dropped the preview');
    }
    console.log(JSON.stringify({label, direct, count, edits,
      latencyMs:summary(feedback.map(s => s.ms)),
      presentHz:Math.round(during('present-submit').length * 1000 / (end-start)),
      blocked:during('frame-backpressure').length,
      traceHeights:[...new Set(during('render-submit').map(s => s.traceHeight))],
      baked:by('stream').reduce((n,s) => n+s.baked,0),
      releaseToPublishMs:Math.round(last.end-up),
      releaseToReplacementMs:direct ? null : Math.round(handoff.end-up), deferred}));
  }
  if (direct) return checkErrors();
  const before = await read(strokes);
  await click('sculpt-symmetry');
  await pause(200);
  await read('__sdfPerf.clear()');
  // Force interpolation with just one move and start the next stroke
  // immediately, before the first revision can reach the displayed world.
  for (const dy of [-18, 12]) {
    await move('mousePressed', -60, dy);
    await move('mouseMoved', -10, dy);
    await move('mouseReleased', -10, dy);
  }
  await wait(stats + '.filter(s => s.kind === "edit-to-submit").length === 2 && ' + replaced);
  const extra = await read(stats + '.filter(s => s.kind === "dab-preview").length');
  assert(extra >= 6);
  await wait(strokes + ' === ' + (before+extra));
  await click('sculpt-undo');
  await wait(strokes + ' === ' + (before+extra-1));
  await click('sculpt-redo');
  await wait(strokes + ' === ' + (before+extra));
  await wait(settled);
  console.log(JSON.stringify({mirroredRapidDabs:extra, undoRedo:true}));

  // Force a source refresh within a single stroke, crossing the 256-dab
  // staging capacity. Each long move also batches many picks in one frame.
  await click('sculpt-symmetry');
  await pause(500);
  await wait(settled);
  const prior = await read(strokes);
  await read('__sdfPerf.clear()');
  await move('mousePressed', -60);
  for (let i=0; i<20; i++) {
    await move('mouseMoved', i%2 ? -60 : 60);
    await pause(30);
  }
  await wait(stats + '.some(s => s.kind === "dab-preview" && s.count > 256)');
  const total = await read(stats + '.filter(s => s.kind === "dab-preview").at(-1).count');
  assert.equal(await read(strokes), prior);
  await move('mouseReleased', -60);
  await wait(strokes + ' === ' + (prior+total) + ' && ' + published + ' && ' + replaced);
  assert.equal(await read(stats + '.filter(s => s.kind === "edit-enqueue").length'), 1);
  await checkErrors();
  console.log(JSON.stringify({singleStrokeDabs:total}));
}
