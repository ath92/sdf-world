// Run through web_smoke.mjs with --sculpt-deform and ?scene=sculpt&perf=1.
// Exercise actual browser pointer gestures, including a tenth-stroke preview.
import { writeFileSync } from 'node:fs';
import assert from 'node:assert/strict';

export async function sculptSmoke({ send, waitFor, state, width, height, out, args, exceptions, consoleLines }) {
  const evaluate = async expression => {
    const { result, exceptionDetails } = await send('Runtime.evaluate', { expression, returnByValue: true });
    if (exceptionDetails) throw new Error(exceptionDetails.exception?.description);
    return result.value;
  };
  const button = id => evaluate(`document.getElementById('sculpt-${id}').click()`);
  const set = (id, value, event) => evaluate(`(() => {
    const e = document.getElementById('sculpt-${id}');
    e.value = '${value}';
    e.dispatchEvent(new Event('${event}', { bubbles: true }));
  })()`);
  const x = Math.round(width / 2), y = Math.round(height / 2);
  const volume = await evaluate("new URL(location.href).searchParams.get('sculpt_preview') !== 'adaptive'");
  const rest = ms => new Promise(resolve => setTimeout(resolve, ms));
  const mouse = (type, dx, dy = 0, held = false) => send('Input.dispatchMouseEvent', {
    type, x: x + dx, y: y + dy, button: type === 'mouseMoved' && !held ? 'none' : 'left',
    buttons: held ? 1 : 0, clickCount: type === 'mouseMoved' ? 0 : 1,
  });
  const key = (code, value, modifiers = 0) => send('Input.dispatchKeyEvent', {
    type: 'keyDown', code, key: value, modifiers,
  }).then(() => send('Input.dispatchKeyEvent', { type: 'keyUp', code, key: value, modifiers }));
  const renderedPatch = async () => (await send('Page.captureScreenshot', { format: 'png',
    clip: { x: x - 64, y: y - 64, width: 128, height: 128, scale: 1 } })).data;
  const hideCursor = () => evaluate("document.getElementById('brush-cursor').style.setProperty('visibility', 'hidden', 'important')");
  const restoreCursor = () => evaluate("document.getElementById('brush-cursor').style.removeProperty('visibility')");
  const volumeSubmitted = `(() => {
    const samples = window.__sdfPerf.snapshot();
    const update = samples.filter(s => s.kind === 'sculpt-volume-preview').at(-1);
    return update && samples.some(s => s.kind === 'present-submit' && s.previewId === update.previewId);
  })()`;
  const waitForVolumePreview = async () => {
    assert(await waitFor(volumeSubmitted), 'missing submitted volume preview');
    assert(await evaluate(`(() => {
      const samples = window.__sdfPerf.snapshot();
      const captures = samples.filter(s => s.kind === 'sculpt-volume-begin');
      return captures.length === 1 && captures[0].accepted &&
        !samples.some(s => s.kind === 'edit-enqueue');
    })()`), 'volume preview must capture once without a live edit');
  };
  const drag = async (dx, dy = 0, preview = false) => {
    await mouse('mouseMoved', 0);
    const inspect = volume && preview;
    if (inspect) await hideCursor();
    const before = inspect ? await renderedPatch() : null;
    await mouse('mousePressed', 0, 0, true);
    if (preview) {
      await mouse('mouseMoved', dx / 2, dy / 2, true);
      if (volume) {
        await waitForVolumePreview();
        await rest(100);
        assert.notEqual(await renderedPatch(), before, 'held volume preview must visibly change the surface');
      } else {
        assert(await waitFor("window.__sdfPerf.snapshot().some(s => s.kind === 'edit-enqueue')"), 'missing preview');
      }
    }
    await mouse('mouseMoved', dx, dy, true);
    await mouse('mouseReleased', dx, dy);
    if (inspect) await restoreCursor();
  };
  const capture = async path => {
    const { data } = await send('Page.captureScreenshot', { format: 'png' });
    writeFileSync(path, Buffer.from(data, 'base64'));
  };
  const status = `[window.__sdfError, window.__sdfStrokes, window.__sdfEdits,
    document.getElementById('hud-status').innerText, window.__sdfTiming]`;
  const traces = [];
  async function check(name, strokes, edits, action) {
    await evaluate('window.__sdfPerf.clear(); window.lastRelease = null');
    await action();
    const ok = await waitFor(`window.__sdfStrokes === ${strokes} && window.__sdfEdits === ${edits} &&
      window.__sdfPerf.snapshot().some(s => s.kind === 'stream' && s.publishedEdit) &&
      window.__sdfPerf.snapshot().filter(s => s.kind === 'stream').at(-1)?.queuedRevisions === 0 &&
      window.__sdfPerf.snapshot().filter(s => s.kind === 'stream').at(-1)?.pending === 0 &&
      !window.__sdfPerf.snapshot().filter(s => s.kind === 'present-submit').at(-1)?.previewId &&
      window.__sdfPerf.snapshot().filter(s => s.kind === 'present-submit').at(-1)?.revision >=
      Math.max(...window.__sdfPerf.snapshot().filter(s => s.kind.endsWith('-enqueue') && s.accepted)
        .map(s => s.revision))`, 8000);
    const samples = await evaluate('window.__sdfPerf.snapshot()');
    if (!ok) {
      const last = samples.filter(s => s.kind === 'stream' || s.kind.endsWith('enqueue')).slice(-3);
      throw new Error(JSON.stringify({name, state:await evaluate(status), last, exceptions, consoleLines:consoleLines.slice(-6)}));
    }
    const release = await evaluate('window.lastRelease');
    if (volume && samples.some(s => s.kind === 'sculpt-volume-begin' && s.accepted)) {
      const edits = samples.filter(s => s.kind === 'edit-enqueue' && s.accepted);
      assert.equal(edits.length, 1, 'a successful volume drag must enqueue one commit');
      assert(samples.some(s => s.kind === 'present-submit' && s.revision === edits[0].revision && !s.previewId),
        'volume preview must retire once the final revision has refilled');
    }
    traces.push({ name, release, samples });
  }

  assert(await evaluate('!!window.__sdfPerf'), 'enable perf=1');
  if (state.startVisible) await evaluate("document.getElementById('start').click()");
  assert(await waitFor("!document.getElementById('sculpt-ui').hidden && window.__sdfFrames > 2"));
  assert(await evaluate(`(() => {
    const groups = document.querySelectorAll('.sculpt-operation');
    const buttons = [...document.querySelectorAll('.sculpt-operation .sculpt-op')];
    return groups.length === 1 &&
      buttons.map(button => button.id).join(',') === 'sculpt-add,sculpt-subtract,sculpt-grab' &&
      buttons.every(button => button.querySelector('.sculpt-icon')?.textContent.trim() ||
        button.querySelector('svg.sculpt-glyph path')?.getAttribute('d')?.trim());
  })()`), 'Add, Subtract and Grab must be one icon-button row');
  await evaluate("window.addEventListener('pointerup', e => { window.lastRelease = e.timeStamp; })");
  await set('material', 3, 'change');
  await set('size', 15, 'input');
  await mouse('mouseMoved', 25, -10);
  assert(await waitFor("!document.getElementById('brush-cursor').hidden"));
  // The main ring should move in the pointer callback, before the next
  // render timer. Only its surface projection needs a fresh CPU pick.
  assert(await evaluate(`(() => {
    const canvas = document.getElementById('view');
    const ring = document.getElementById('brush-cursor');
    window.__sdfPerf.clear();
    canvas.dispatchEvent(new PointerEvent('pointermove', {
      pointerType: 'mouse', clientX: ${x}, clientY: ${y}, bubbles: true,
    }));
    const rect = ring.getBoundingClientRect();
    return Math.abs(rect.x + rect.width / 2 - ${x}) < 0.5 &&
      Math.abs(rect.y + rect.height / 2 - ${y}) < 0.5;
  })()`), 'hover position must update synchronously');
  assert(await waitFor(`(() => {
    const samples = window.__sdfPerf.snapshot();
    return samples.some(s => s.kind === 'cursor-pick' && s.hit && !s.reused) &&
      samples.some(s => s.kind === 'render-reuse');
  })()`), 'moving the ring must reuse settled clay');
  // A stationary hover and the press share a ray. Releasing the dab
  // changes the surface under that same pixel and must force a fresh pick.
  assert(await waitFor(`window.__sdfPerf.snapshot().some(s =>
    s.kind === 'cursor-pick' && s.hit && s.reused)`), 'stationary hover must reuse its hit');
  await check('copper', 1, 1, () => drag(0));
  assert(await evaluate(`(() => {
    const samples = window.__sdfPerf.snapshot();
    const first = samples.find(s => s.kind === 'present-submit' && s.revision === 1);
    return samples.some(s => s.kind === 'render-submit' && s.frame === first?.frame);
  })()`), 'publishing a dab must invalidate the previous image');
  assert(await evaluate(`window.__sdfPerf.snapshot().some(s =>
    s.kind === 'pick' && s.hit && s.reused)`), 'press must reuse the hover pick');
  assert(await waitFor(`(() => {
    const samples = window.__sdfPerf.snapshot();
    const press = samples.find(s => s.kind === 'pick');
    return samples.some(s => s.kind === 'cursor-pick' && s.start >= press.end && s.hit && !s.reused);
  })()`), 'a new revision at the same pixel must retrace');
  await set('size', 30, 'input');
  await button('grab');
  assert(await waitFor("document.getElementById('sculpt-grab').getAttribute('aria-pressed') === 'true'"));
  await evaluate('window.__sdfPerf.clear()');
  await drag(0);
  await rest(120);
  assert.equal(await evaluate('window.__sdfStrokes'), 1, 'a stationary Grab must be a no-op');
  if (volume) {
    assert(await evaluate("!window.__sdfPerf.snapshot().some(s => s.kind === 'edit-enqueue')"));
    await evaluate('window.__sdfPerf.clear()');
    await mouse('mouseMoved', 0);
    await hideCursor();
    const original = await renderedPatch();
    await mouse('mousePressed', 0, 0, true);
    await mouse('mouseMoved', 18, 4, true);
    await waitForVolumePreview();
    await mouse('mouseMoved', 0, 0, true);
    assert(await waitFor(`window.__sdfPerf.snapshot().some(s => s.kind === 'sculpt-volume-preview' && !s.warped)
      && ${volumeSubmitted}`), 'return to press must submit the undeformed preview');
    await rest(100);
    assert.equal((await renderedPatch()) === original, true, 'return to press must restore the original surface');
    await mouse('mouseReleased', 0);
    await restoreCursor();
    assert(await waitFor('window.__sdfStrokes === 1'), 'return to press must be a no-op');
    assert(await evaluate("!window.__sdfPerf.snapshot().some(s => s.kind === 'edit-enqueue')"));
  }
  // Compare only rendered pixels, with the DOM cursor outside the capture.
  const patch = async () => {
    await mouse('mouseMoved', 180, 0);
    await rest(100);
    return renderedPatch();
  };
  const initial = await patch();
  const count = Number(args.get('warps') ?? 12);
  assert(Number.isSafeInteger(count) && count > 0);
  for (let i = 1; i <= count; i++) {
    await button('grab');
    await check(`grab-${i}`, i + 1, 1, () => drag(i % 2 ? 18 : -18, 4, i === 1 || i === 10));
  }
  const deformed = await patch();
  assert.notEqual(deformed === initial, true, 'the rendered surface must visibly change');
  await check('undo', count, 1, () => button('undo'));
  await check('redo', count + 1, 1, () => button('redo'));
  await check('undo-key', count, 1, () => key('KeyZ', 'z'));
  await check('redo-key', count + 1, 1, () => key('KeyZ', 'z', 8));
  assert.equal((await patch()) === deformed, true, 'redo must restore the rendered patch');
  await button('subtract');
  await set('size', 5, 'input');
  await check('cut', count + 2, 2, () => drag(0));
  await check('undo-cut', count + 1, 1, () => button('undo'));
  await button('grab');
  await rest(200);
  // Dispatch undo and a fresh Grab press in one task. With the press ahead
  // of the queued history command, undo would cancel the new stroke instead
  // of the previous one.
  await check('undo-press-race', count, 1, () => evaluate(`(() => {
    const key = (type) => window.dispatchEvent(
      new KeyboardEvent(type, { code: 'KeyZ', key: 'z', bubbles: true }));
    key('keydown');
    key('keyup');
    const canvas = document.getElementById('view');
    const init = {
      pointerId: 77, pointerType: 'mouse', button: 0, buttons: 1,
      clientX: ${x}, clientY: ${y}, bubbles: true, isPrimary: true,
    };
    canvas.dispatchEvent(new PointerEvent('pointerdown', init));
    canvas.dispatchEvent(new PointerEvent('pointermove',
      { ...init, clientX: ${x + 18}, clientY: ${y + 4} }));
    canvas.dispatchEvent(new PointerEvent('pointerup',
      { ...init, buttons: 0, clientX: ${x + 18}, clientY: ${y + 4} }));
    return true;
  })()`));
  await check('redo-after-race', count + 1, 1, () => button('redo'));
  await capture(out);
  const camera = await evaluate('window.__sdfCamera');
  await mouse('mousePressed', width / 2 - 60, 12, true);
  await mouse('mouseMoved', width / 2 - 100, -16, true);
  await mouse('mouseReleased', width / 2 - 100, -16);
  assert(await waitFor(`window.__sdfCamera !== ${JSON.stringify(camera)}`), 'empty canvas must orbit');
  assert.equal(await evaluate('window.__sdfStrokes'), count + 1, 'orbit must not sculpt');

  // A drag appends independent sphere edits, so undo removes one dab at a time.
  await button('add');
  await set('size', 15, 'input');
  assert(await waitFor("document.getElementById('sculpt-add').getAttribute('aria-pressed') === 'true'"));
  const countsExpr = '({ strokes: window.__sdfStrokes, edits: window.__sdfEdits })';
  const beforeDrag = await evaluate(countsExpr);
  await mouse('mouseMoved', 0);
  await mouse('mousePressed', 0, 0, true);
  for (let i = 1; i <= 8; i++) {
    await mouse('mouseMoved', i * 10, 0, true);
    await rest(60);
  }
  await mouse('mouseReleased', 80, 0);
  let afterDrag = beforeDrag;
  for (let attempt = 0; attempt < 25; attempt++) {
    await rest(120);
    afterDrag = await evaluate(countsExpr);
    await rest(120);
    const settled = await evaluate(countsExpr);
    if (settled.strokes === afterDrag.strokes && settled.edits === afterDrag.edits) break;
    afterDrag = settled;
  }
  assert(afterDrag.edits >= beforeDrag.edits + 2,
    `a drag must append several sphere dabs, got ${JSON.stringify({ beforeDrag, afterDrag })}`);
  assert.equal(afterDrag.strokes - beforeDrag.strokes, afterDrag.edits - beforeDrag.edits,
    'each sphere dab must be one undo entry');
  await button('undo');
  assert(await waitFor(`window.__sdfStrokes === ${afterDrag.strokes - 1} &&
    window.__sdfEdits === ${afterDrag.edits - 1}`), 'undo must remove one sphere dab');
  if (args.has('perf-out')) writeFileSync(args.get('perf-out'), JSON.stringify(traces));
  assert.deepEqual(exceptions, []);
  assert(!await evaluate('window.__sdfError'));
  const errors = consoleLines.filter(line => /validation error|uncaptured error|GPUDevice|^error:/i.test(line));
  assert.deepEqual(errors, []);
  const summary = traces.map(({ name, samples, release }) => {
    const submissions = samples.filter(s => s.kind === 'edit-to-submit');
    const end = submissions.at(-1)?.end;
    const frames = samples.filter(s => s.kind === 'frame');
    const gaps = frames.slice(1).map((s, i) => s.start - frames[i].start);
    return {
      name,
      submitMs: submissions.map(s => +s.ms.toFixed(2)),
      releaseMs: release && end ? +(end - release).toFixed(2) : null,
      maxFrameMs: gaps.length ? Math.round(Math.max(...gaps)) : null,
    };
  });
  console.log(JSON.stringify({ scene: state.scene, result:await evaluate(status), out, summary }));
}
