// Run through web_smoke.mjs --sculpt-symmetry with scene=sculpt&perf=1.
import assert from 'node:assert/strict';
import { writeFileSync } from 'node:fs';

export async function symmetrySmoke({ send, waitFor, state, width, height, out, args, exceptions, consoleLines }) {
  const evaluate = async expression => {
    const { result, exceptionDetails } = await send('Runtime.evaluate', { expression, returnByValue: true });
    if (exceptionDetails) throw new Error(exceptionDetails.exception?.description);
    return result.value;
  };
  const require = async (condition, message) => {
    assert(await waitFor(condition, 20000), message);
  };
  const prefix = args.has('touch') ? 'sculpt-m' : 'sculpt';
  const button = id => evaluate(`document.getElementById('${prefix}-${id}').click()`);
  const pressed = (id, value) => `document.getElementById('${prefix}-${id}').getAttribute('aria-pressed') === '${value}'`;
  const foldout = open => `(() => {
    const trigger = document.getElementById('${prefix}-fold-symmetry');
    const popover = document.getElementById(trigger.getAttribute('aria-controls'));
    const visible = popover.getClientRects().length > 0;
    if (trigger.getAttribute('aria-expanded') !== '${open}' || visible !== ${open}) return false;
    if (!visible) return true;
    const panel = popover.getBoundingClientRect();
    const button = trigger.getBoundingClientRect();
    const tip = panel.left + parseFloat(getComputedStyle(popover, '::after').left);
    return Math.abs(tip - button.left - button.width / 2) < 1 &&
      panel.left >= 0 && panel.right <= innerWidth + 1;
  })()`;
  const active = enabled => `document.getElementById('${prefix}-fold-symmetry').hasAttribute('data-active') === ${enabled}`;
  const toggleFoldout = async open => {
    const point = await evaluate(`(() => {
      const rect = document.getElementById('${prefix}-fold-symmetry').getBoundingClientRect();
      return { x: rect.x + rect.width / 2, y: rect.y + rect.height / 2 };
    })()`);
    if (args.has('touch')) {
      await send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: [point] });
      await send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] });
    } else {
      await send('Input.dispatchMouseEvent', { type: 'mousePressed', ...point, button: 'left', clickCount: 1 });
      await send('Input.dispatchMouseEvent', { type: 'mouseReleased', ...point, button: 'left', clickCount: 1 });
    }
    await require(foldout(open), `symmetry foldout should be ${open ? 'open' : 'closed'}`);
  };
  const setOffset = value => evaluate(`(() => {
    const input = document.getElementById('${prefix}-symmetry-offset-x');
    input.value = '${value}';
    input.dispatchEvent(new Event('change', { bubbles: true }));
  })()`);
  const x = Math.round(width / 2), y = Math.round(height / 2);
  const rest = ms => new Promise(resolve => setTimeout(resolve, ms));
  const touch = (type, dx, dy) => send('Input.dispatchTouchEvent', {
    type, touchPoints: type === 'touchEnd' ? [] : [{ x: x + dx, y: y + dy, id: 1 }],
  });
  const mouse = (type, dx = 0, dy = 0, held = false) => send('Input.dispatchMouseEvent', {
    type, x: x + dx, y: y + dy, button: type === 'mouseMoved' && !held ? 'none' : 'left',
    buttons: held ? 1 : 0, clickCount: type === 'mouseMoved' ? 0 : 1,
  });
  const down = () => args.has('touch') ? touch('touchStart', 0, 0) : mouse('mousePressed', 0, 0, true);
  const move = (dx, dy) => args.has('touch') ? touch('touchMove', dx, dy) : mouse('mouseMoved', dx, dy, true);
  const up = (dx = 0, dy = 0) => args.has('touch') ? touch('touchEnd', dx, dy) : mouse('mouseReleased', dx, dy);
  const click = async () => { await down(); await up(); };
  const clear = () => evaluate('window.__sdfPerf.clear()');
  const settled = (strokes, edits) => require(`window.__sdfStrokes === ${strokes} && window.__sdfEdits === ${edits} && (() => {
    const samples = window.__sdfPerf.snapshot();
    const last = samples.filter(s => s.kind.endsWith('-enqueue') && s.accepted).at(-1);
    return last && samples.some(s => s.kind === 'present-submit' && s.revision === last.revision && !s.previewId);
  })()`, `stroke ${strokes}, edits ${edits} must publish`);
  const history = async (id, strokes, edits) => {
    await clear();
    await button(id);
    await settled(strokes, edits);
  };
  if (state.startVisible) await evaluate("document.getElementById('start').click()");
  await require('!!window.__sdfPerf && !document.getElementById("sculpt-ui").hidden && window.__sdfFrames > 2', 'sculpt ready');
  await button('fold-help');
  await require(`(() => {
    const trigger = document.getElementById('${prefix}-fold-help');
    const popover = document.getElementById('sculpt-panel-help');
    const panel = popover.getBoundingClientRect();
    const button = trigger.getBoundingClientRect();
    const tip = panel.left + parseFloat(getComputedStyle(popover, '::after').left);
    return trigger.getAttribute('aria-expanded') === 'true' && panel.top > button.bottom &&
      Math.abs(tip - button.left - button.width / 2) < 1 &&
      panel.left >= 0 && panel.right <= innerWidth + 1 &&
      document.getElementById('sculpt-help-keyboard').open === ${!args.has('touch')};
  })()`, 'controls reference opens below its button with the appropriate layout');
  await evaluate("document.querySelector('#sculpt-panel-help .sculpt-popover-close').click()");
  await require("!document.getElementById('sculpt-panel-help').getClientRects().length", 'help closes');
  for (const hidden of [true, false]) {
    await send('Input.dispatchKeyEvent', { type: 'keyDown', key: 'h', code: 'KeyH' });
    await send('Input.dispatchKeyEvent', { type: 'keyUp', key: 'h', code: 'KeyH' });
    await require(`document.getElementById('sculpt-ui').hidden === ${hidden}`, 'H toggles the active sculpt UI on each press');
  }
  await require(`(() => {
    const values = window.__sdfCamera.match(/-?\\d+\\.\\d+/g).map(Number);
    return values[0] === 0 && values[3] === 0 && values[1] === values[4] && values[2] > values[5];
  })()`, 'opening camera faces straight down Z with X centered');
  await require(pressed('symmetry', false), 'symmetry should default off');
  await require(pressed('symmetry-x', true), 'X should be preselected');
  await require(foldout(false) + ' && ' + active(false), 'symmetry foldout should start closed and inactive');
  await toggleFoldout(true);
  await require(pressed('symmetry', false) + ` && !!document.getElementById('${prefix}-symmetry-offset-x').offsetParent`, 'opening shows offsets without enabling symmetry');
  await require(`(() => {
    const rect = id => document.getElementById('${prefix}-' + id).getBoundingClientRect();
    const center = r => r.y + r.height / 2;
    const toggle = rect('symmetry');
    const knob = document.querySelector('#${prefix}-symmetry .sculpt-toggle-knob').getBoundingClientRect();
    const axes = ['symmetry-x', 'symmetry-y', 'symmetry-z'].map(rect);
    const guides = document.getElementById('${prefix}-symmetry-guides').parentElement.getBoundingClientRect();
    return axes.every(axis => Math.abs(center(axis) - center(toggle)) < 0.5) &&
      Math.abs(center(knob) - center(toggle)) < 0.5 && rect('symmetry-reset').left - guides.right >= 16;
  })()`, 'toggle, knob and axis buttons align with space between guides and Reset');
  await button('symmetry');
  await require(pressed('symmetry', true) + ' && ' + active(true), 'symmetry toggle and active icon');
  await require(`(() => {
    const canvas = document.getElementById('symmetry-overlay');
    const x = Math.floor(canvas.width / 2), y = Math.floor(canvas.height / 3);
    const context = canvas.getContext('2d');
    return !canvas.hidden && context.getImageData(x, y, 1, 1).data[3] > 0;
  })()`, 'X reflection guide passes through the center of the viewport');
  await button('symmetry-y');
  await button('symmetry-z');
  await require(pressed('symmetry-y', true) + ' && ' + pressed('symmetry-z', true), 'select all axes');
  await setOffset(0.15);
  await require('Number(document.getElementById("sculpt-symmetry-offset-x").value) === 0.15 && Number(document.getElementById("sculpt-m-symmetry-offset-x").value) === 0.15', 'offset must synchronize desktop/mobile');
  await button('symmetry-reset');
  await require('Number(document.getElementById("sculpt-symmetry-offset-x").value) === 0', 'reset plane offsets');
  await require('!document.getElementById("symmetry-overlay").hidden', 'show guides');
  await evaluate(`document.getElementById('${prefix}-symmetry-guides').click()`);
  await require('!document.getElementById("sculpt-symmetry-guides").checked && !document.getElementById("sculpt-m-symmetry-guides").checked', 'guide option synchronizes');
  await evaluate(`document.querySelector('#${prefix}-panel-symmetry .sculpt-popover-close').click()`);
  await require(foldout(false) + ' && ' + active(true), 'closing keeps symmetry enabled');

  await clear();
  await click();
  await settled(1, 1);
  assert.equal(await evaluate('window.__sdfPerf.snapshot().filter(s => s.kind === "edit-enqueue" && s.accepted).length'), 1);
  await button('subtract');
  await require(pressed('subtract', true), 'subtract selected');
  await clear();
  await click();
  await settled(2, 2);
  await history('undo', 1, 1);
  await history('redo', 2, 2);
  await button('grab');
  await require(pressed('grab', true), 'Grab selected');
  // The front-view opening pick is near x=0, so these captures overlap across a
  // nonzero reflection plane. Exercise the blended GPU sampling path.
  await toggleFoldout(true);
  await setOffset(0.05);
  await require('Number(document.getElementById("sculpt-symmetry-offset-x").value) === 0.05', 'offset for overlapping Grab');
  await toggleFoldout(false);
  // Give any fine-region refill a chance to settle before the measured press.
  await rest(500);
  await evaluate('for (const id of ["brush-cursor", "symmetry-overlay"]) document.getElementById(id).style.visibility = "hidden"');
  const screenshot = () => send('Page.captureScreenshot', { format: 'png', clip: {
    x: x - 60, y: y - 60, width: 120, height: 120, scale: 1,
  } });
  const before = (await screenshot()).data;
  await clear();
  await down();
  await rest(100);
  await move(16, 5);
  await require(`(() => {
    const samples = window.__sdfPerf.snapshot();
    const capture = samples.find(s => s.kind === 'sculpt-volume-begin');
    const update = samples.find(s => s.kind === 'sculpt-volume-preview' && s.warped && s.accepted);
    return capture?.accepted && capture.captureRegions === 8 && update && samples.some(s => s.kind === 'present-submit' && s.previewId === update.previewId) && !samples.some(s => s.kind === 'edit-enqueue');
  })()`, 'mirrored Grab must submit a GPU preview without a live edit');
  await rest(150);
  assert.notEqual((await screenshot()).data, before, 'live mirrored preview must alter geometry');
  await move(23, 8);
  await up(23, 8);
  await settled(3, 2);
  assert.equal(await evaluate('window.__sdfPerf.snapshot().filter(s => s.kind === "edit-enqueue" && s.accepted).length'), 1);
  await history('undo', 2, 2);
  await history('redo', 3, 2);
  await evaluate('for (const id of ["brush-cursor", "symmetry-overlay"]) document.getElementById(id).style.removeProperty("visibility")');
  await toggleFoldout(true);
  await button('symmetry-reset');
  await button('symmetry-guides');
  await toggleFoldout(false);
  if (!args.has('touch')) {
    await mouse('mouseMoved');
    const key = type => send('Input.dispatchKeyEvent', { type, code: 'KeyM', key: 'm' });
    await key('keyDown'); await key('keyUp');
    await require(pressed('symmetry', false) + ' && ' + active(false), 'M should disable symmetry');
    await key('keyDown'); await key('keyUp');
    await require(pressed('symmetry', true) + ' && ' + active(true), 'M should restore axes');
  }
  await toggleFoldout(true);
  const { data } = await send('Page.captureScreenshot', { format: 'png' });
  writeFileSync(out, Buffer.from(data, 'base64'));
  assert.equal(exceptions.length, 0, exceptions.join('\n'));
  assert(!consoleLines.some(line => /^(error:)|validation error|uncaptured error/i.test(line)), consoleLines.join('\n'));
  console.log(JSON.stringify({ symmetry: 'XYZ', strokes: 3, edits: 2, gpuPreview: true, mobile: args.has('touch'), screenshot: out }));
}
