#!/usr/bin/env node
// Headless Sculpt addition benchmark.
//
// Usage:
//   python3 -m http.server 8090 --directory web
//   node scripts/sculpt_addition_bench.mjs --url http://127.0.0.1:8090/ \
//     --out /tmp/sculpt_addition_bench.json
//
// For close-up cursor tracking, pass --modes hover --adds 480 --grabs 6 --zoom 430.
// For repeated Grab on dense clay, pass --modes grab-full,grab --adds 192 --grabs 12.
// For sustained held Add on a dense patch, pass --modes circle-full,circle --size 25.
// Add --grabs 6 to either circle or parity workload to deform the brush path first.
// For deterministic browser image and history checks, pass --modes parity-full,parity.
// For sustained CSG latency, pass --modes history --history-edits 320 --size 40.
// Add --symmetry X or --symmetry XYZ to reflect the entire workload.
// Repeat 20 additions and 20 subtractions on the same grid, waiting for first
// submission between clicks and full refinement only after the final click.
//
// Attach to an already-running Chrome DevTools endpoint (default :9222). The
// benchmark builds the regular Clay Sphere with 20 smooth additions, applies
// 18 Grab operations, then measures eight more smooth additions: four away
// from the deformation and four over it. It repeats the additions without
// Grab operations with workers on (`baseline`) and off (`baseline-serial`),
// and with Grabs on and off too (`deformed`, `deformed-serial`). Comparing the
// runs separates the loss of edit-worker offload from the cost of planning the
// additions themselves. Each probe also records the
// loaded sample-bound count against resident atlas slots; `--settle-ms` adds a
// pause before the probe group to test whether async readback is still behind.
// Pass `--out-image /tmp/worker.png` to save the final canvas for each mode as
// `/tmp/worker-<mode>.png` (the HUD is hidden for the capture).

import { writeFileSync } from 'node:fs';

const args = new Map();
for (let i = 2; i < process.argv.length; i++) {
  const token = process.argv[i];
  if (!token.startsWith('--')) continue;
  const key = token.slice(2);
  const next = process.argv[i + 1];
  if (next === undefined || next.startsWith('--')) {
    args.set(key, 'true');
  } else {
    args.set(key, next);
    i += 1;
  }
}
const port = Number(args.get('port') ?? 9222);
const baseUrl = args.get('url') ?? 'http://127.0.0.1:8090/';
const width = Number(args.get('width') ?? 1280);
const height = Number(args.get('height') ?? 720);
const adds = Number(args.get('adds') ?? 20);
const grabs = Number(args.get('grabs') ?? 18);
const priorGrabs = args.has('grabs') ? grabs : 0;
if (!Number.isInteger(grabs) || grabs < 0) throw Error('--grabs must be a nonnegative integer');
const historyEdits = Number(args.get('history-edits') ?? 320);
const circleSize = Number(args.get('size') ?? 25);
const historySize = Number(args.get('size') ?? 40);
const editMs = args.get('edit-ms');
const settleMs = Number(args.get('settle-ms') ?? 0);
const symmetry = (args.get('symmetry') ?? '').toUpperCase();
if (!/^[XYZ]*$/.test(symmetry) || new Set(symmetry).size !== symmetry.length) throw new Error('Invalid symmetry axes');
const outPath = args.get('out');
const imagePrefix = args.get('out-image');
const modeNames = (args.get('modes') ?? 'baseline,baseline-serial,deformed')
  .split(',')
  .map((name) => name.trim())
  .filter(Boolean);
const knownModes = {
  hover: { worker: true, hover: true },
  'grab-full': { worker:true, grab:true, incremental:false },
  grab: { worker:true, grab:true, incremental:true },
  'parity-full': { worker: true, parity: true, incremental: false },
  parity: { worker: true, parity: true, incremental: true },
  'circle-full': { worker: true, circle: true, incremental: false },
  circle: { worker: true, circle: true, incremental: true },
  history: { worker: true, grabs: 0, history: true },
  baseline: { worker: true, grabs: 0 },
  'baseline-serial': { worker: false, grabs: 0 },
  deformed: { worker: true, grabs },
  'deformed-serial': { worker: false, grabs },
};
for (const name of modeNames) {
  if (!knownModes[name]) throw new Error(`unknown mode: ${name}`);
}

if (modeNames.includes('history') &&
    (!Number.isInteger(historyEdits) || historyEdits < 40 || historyEdits % 40)) {
  throw new Error('--history-edits must be a positive multiple of 40');
}

if (modeNames.some(name => knownModes[name].history || knownModes[name].circle) &&
    (!Number.isInteger(historySize) || historySize < 5 || historySize > 80)) {
  throw new Error('--size must be a whole number of centimetres from 5 to 80');
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const finite = (values) => values.filter(Number.isFinite).sort((a, b) => a - b);
const median = (values) => {
  const sorted = finite(values);
  if (!sorted.length) return null;
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
};
const p95 = (values) => {
  const sorted = finite(values);
  if (!sorted.length) return null;
  return sorted[Math.ceil(sorted.length * 0.95) - 1];
};
const round = (value, digits = 2) =>
  value === null || value === undefined ? null : +Number(value).toFixed(digits);
const sum = (values) => values.reduce((total, value) => total + (Number.isFinite(value) ? value : 0), 0);

const probeSpecs = [
  { group: 'off-center', x: 420, y: 220 },
  { group: 'off-center', x: 860, y: 220 },
  { group: 'off-center', x: 420, y: 500 },
  { group: 'off-center', x: 860, y: 500 },
  { group: 'center', x: 640, y: 360 },
  { group: 'center', x: 600, y: 360 },
  { group: 'center', x: 680, y: 360 },
  { group: 'center', x: 640, y: 300 },
];

function historyProbe(i) {
  const n = i % 20;
  return {
    group: i % 40 < 20 ? 'add' : 'subtract',
    x: width / 2 + ((n % 5) - 2) * 65,
    y: height / 2 + (Math.floor(n / 5) - 1.5) * 65,
  };
}

function modeUrl(mode) {
  const url = new URL(baseUrl);
  if (!mode.hover || !url.searchParams.has('scene')) url.searchParams.set('scene', 'sculpt');
  url.searchParams.set('perf', '1');
  url.searchParams.set('perf_plan_breakdown', '1');
  // These two microbenchmarks require a published revision for each
  // pointer sample to isolate incremental brick baking and pixel parity.
  if (mode.circle || mode.parity) url.searchParams.set('perf_live_dabs', '0');
  if (mode.circle || mode.parity || mode.grab) url.searchParams.set('perf_incremental', mode.incremental ? '1' : '0');
  if (!mode.worker) url.searchParams.set('perf_edit_worker', '0');
  if (editMs) url.searchParams.set('perf_edit_ms', editMs);
  return url.href;
}

async function connect() {
  const response = await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, {
    method: 'PUT',
  });
  if (!response.ok) throw new Error(`could not open a DevTools target: ${response.status}`);
  const target = await response.json();
  const socket = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    socket.addEventListener('open', resolve, { once: true });
    socket.addEventListener('error', reject, { once: true });
  });
  let nextId = 1;
  const pending = new Map();
  const consoleLines = [];
  const exceptions = [];
  socket.addEventListener('message', (event) => {
    const message = JSON.parse(event.data);
    if (message.id && pending.has(message.id)) {
      const { resolve, reject } = pending.get(message.id);
      pending.delete(message.id);
      if (message.error) reject(new Error(`${message.error.message} (${message.error.code})`));
      else resolve(message.result);
      return;
    }
    if (message.method === 'Runtime.consoleAPICalled') {
      const text = message.params.args
        .map((arg) => arg.value ?? arg.description ?? '')
        .join(' ');
      consoleLines.push(`${message.params.type}: ${text}`);
    }
    if (message.method === 'Runtime.exceptionThrown') {
      exceptions.push(
        message.params.exceptionDetails.exception?.description ??
          message.params.exceptionDetails.text,
      );
    }
  });
  const send = (method, params = {}) =>
    new Promise((resolve, reject) => {
      const id = nextId++;
      pending.set(id, { resolve, reject });
      socket.send(JSON.stringify({ id, method, params }));
    });
  return { socket, send, consoleLines, exceptions };
}

// Deform the actual 65 px brush path. Wait for each committed revision,
// including its fine refill, before starting the next gesture.
async function deformPath({ center, mouse, button, set, waitFor, evaluate, idleExpr }) {
  await button('grab');
  await set('size', 30);
  await sleep(120);
  for (let i = 0; i < priorGrabs; i++) {
    const angle = 2 * Math.PI * i / priorGrabs;
    const x = center + Math.round(65 * Math.cos(angle));
    const y = height / 2 + Math.round(65 * Math.sin(angle));
    const dx = i % 2 ? -32 : 32;
    await evaluate('window.__sdfPerf.clear()');
    await mouse('mouseMoved', x, y);
    await mouse('mousePressed', x, y, true);
    await mouse('mouseMoved', x + dx / 2, y + 4, true);
    await mouse('mouseMoved', x + dx, y + 8, true);
    await mouse('mouseReleased', x + dx, y + 8);
    if (!await waitFor(`window.__sdfStrokes === ${i + 1} && window.__sdfEdits === 0 &&
        window.__sdfPerf.snapshot().some(s => s.kind === 'edit-to-submit') && ${idleExpr}`, 30000)) {
      throw Error(`Grab ${i + 1} did not settle on the brush path`);
    }
  }
  await button('add');
  await sleep(200);
  return evaluate("window.__sdfPerf.snapshot().filter(s => s.kind === 'present-submit').at(-1).revision");
}

// One continuous press, two revolutions per window. The pointer travels
// between patches without lifting, so both sample the same press surface.
async function circleStroke({ mouse, evaluate, waitFor, set, idleExpr, status, startRevision }) {
  const point = (center, k) => [
    width / 2 + center + 65 * Math.cos(Math.PI * k / 24),
    height / 2 + 65 * Math.sin(Math.PI * k / 24),
  ];
  await set('size', circleSize);
  await sleep(600);
  await mouse('mouseMoved', ...point(-180, 0));
  await sleep(200);
  await evaluate('window.__sdfPerf.clear()');
  await mouse('mousePressed', ...point(-180, 0), true);
  const windows = [];
  let previous = 0;
  for (const [phase, center, count] of [['local', -180, 10], ['fresh', 180, 2], ['return', -180, 2]]) {
    for (let i = 0; i < count; i++) {
      for (let k = 1; k <= 96; k++) {
        await mouse('mouseMoved', ...point(center, k), true);
        await sleep(18);
      }
      // Do not clear the pending edit timings across window boundaries.
      const { samples, end } = await evaluate(`(() => {
        const all = window.__sdfPerf.snapshot();
        if (all.length === 4096 && all[0].end > ${previous}) throw Error('perf ring overflow');
        return { samples: all.filter(s => s.end > ${previous}), end: performance.now() };
      })()`);
      previous = end;
      const ofKind = kind => samples.filter(s => s.kind === kind);
      const frames = ofKind('present-submit');
      const gaps = frames.slice(1).map((s, j) => s.end - frames[j].end);
      const stamps = ofKind('stamp-to-submit').map(s => s.ms);
      const streams = ofKind('stream');
      if (!gaps.length || !stamps.length || streams.some(s => s.failed)) {
        throw new Error(`Incomplete circle window ${phase} ${i}`);
      }
      const bakeRefs = sum(streams.map(s => s.bakeRefs));
      const reusedRefs = sum(streams.map(s => s.reusedRefs));
      windows.push({
        phase, index: i, revision: frames.at(-1).revision, dabs: frames.at(-1).revision - startRevision,
        fps: round(1000 * gaps.length / sum(gaps)),
        p95GapMs: round(p95(gaps)), skippedFrames: ofKind('frame-backpressure').length,
        stamps: stamps.length, medianStampMs: round(median(stamps)), p95StampMs: round(p95(stamps)),
        bakeRefs, reusedRefs, reusePercent: round(100 * reusedRefs / (bakeRefs + reusedRefs)),
      });
    }
  }
  await mouse('mouseReleased', ...point(-180, 0));
  if (!await waitFor(idleExpr, 30000)) throw new Error('Circle refinement did not settle');
  await sleep(300);
  const finalState = await evaluate(status);
  if (finalState.error || finalState.edits < windows.at(-1).dabs ||
      finalState.edits + priorGrabs !== finalState.strokes) {
    throw new Error(`Circle history mismatch: ${JSON.stringify(finalState)}`);
  }
  return { priorGrabs, startRevision, windows, finalState };
}

// Fixed positions and one submitted revision per move. The timed stroke can
// sample different pointer positions under load, so compare pixels separately.
const referenceImages = new Map();
async function checkParity({ name, send, button, set, mouse, evaluate, waitFor, status, startRevision }) {
  const x = width / 2, y = height / 2;
  const point = k => [x + 65 * Math.cos(Math.PI * k / 12), y + 65 * Math.sin(Math.PI * k / 12)];
  const captures = [];
  let revision = startRevision;
  let reused = false;
  const submitted = async () => {
    revision++;
    if (!await waitFor(`window.__sdfPerf.snapshot().some(s =>
      s.kind === 'present-submit' && s.revision === ${revision})`, 10000)) {
      throw Error(`Missing revision ${revision}: ${JSON.stringify(await evaluate(status))}`);
    }
  };
  const capture = async tag => {
    await sleep(250);
    const { data } = await send('Page.captureScreenshot', {
      format: 'png', clip: { x: x - 240, y: y - 220, width: 480, height: 440, scale: 1 },
    });
    if (imagePrefix) {
      const path = imagePrefix.replace(/(\.png)?$/i, `-${name}-${tag}.png`);
      writeFileSync(path, Buffer.from(data, 'base64'));
    }
    if (referenceImages.has(tag) && referenceImages.get(tag) !== data) {
      throw Error(`Rendered patch differs between bake modes at ${tag}`);
    }
    referenceImages.set(tag, data);
    captures.push(data);
    return data;
  };
  await evaluate(`for (const id of ['hud', 'sculpt-ui', 'brush-cursor', 'symmetry-overlay', 'shortcuts', 'overlay']) {
    document.getElementById(id)?.style.setProperty('visibility', 'hidden', 'important');
  }`);
  if (priorGrabs) {
    const deformed = await capture('grab');
    await button('undo');
    await submitted();
    const before = await capture('undo-grab');
    await button('redo');
    await submitted();
    const restored = await capture('redo-grab');
    if (before === deformed || restored !== deformed) throw Error('Grab history pixel mismatch');
  }
  await evaluate('window.__sdfPerf.clear()');
  for (const [tool, material, size, count] of [
    ['add', 0, 25, 192], ['add', 3, 20, 24], ['add', 4, 15, 12], ['subtract', 0, 20, 12],
  ]) {
    await button(tool);
    if (tool === 'add') await set('material', material);
    await set('size', size);
    await sleep(120);
    await mouse('mouseMoved', ...point(0));
    await mouse('mousePressed', ...point(0), true);
    await submitted();
    for (let k = 1; k < count; k++) {
      await mouse('mouseMoved', ...point(k), true);
      await submitted();
    }
    await mouse('mouseReleased', ...point(count - 1));
    await capture(`rev${revision}`);
    reused ||= await evaluate("window.__sdfPerf.snapshot().some(s => s.reusedRefs > 0)");
  }
  for (const action of ['undo', 'redo']) {
    for (let i = 0; i < 12; i++) {
      await button(action);
      await submitted();
    }
    await capture(action);
  }
  const finalState = await evaluate(status);
  if (captures.at(-4) === captures.at(-3) || captures.at(-4) !== captures.at(-2) || captures.at(-3) !== captures.at(-1) ||
      finalState.error || finalState.edits !== 240 || finalState.strokes !== 240 + priorGrabs ||
      reused !== knownModes[name].incremental) {
    throw Error(`History or cache mismatch: ${JSON.stringify({ finalState, reused })}`);
  }
  return { priorGrabs, finalState, reused, captures: captures.length };
}

// Each pointer move in the setup must publish exactly one new Add dab.
async function primeCircle({mouse, set, waitFor, idleExpr}, startRevision = 0) {
  const point = k => [
    width / 2 + 65 * Math.cos(Math.PI * k / 12),
    height / 2 + 65 * Math.sin(Math.PI * k / 12),
  ];
  await set('size', 25);
  await sleep(200);
  await mouse('mouseMoved', ...point(0));
  await mouse('mousePressed', ...point(0), true);
  for (let i = 0; i < adds; i++) {
    if (i) await mouse('mouseMoved', ...point(i), true);
    if (!await waitFor(`window.__sdfPerf.snapshot().some(s => s.kind === 'present-submit' && s.revision === ${startRevision+i+1})`)) {
      throw Error(`Setup missed Add ${i+1}`);
    }
  }
  await mouse('mouseReleased', ...point(adds-1));
  if (!await waitFor(idleExpr)) throw Error('Setup did not settle');
  return point;
}

// Record when the DOM ring reaches each delivered pointer position. A later
// event can supersede a move before the frame loop sees it. Count both.
async function hover({mouse, set, waitFor, evaluate, idleExpr, send, status}, startRevision) {
  const zoom = Number(args.get('zoom') ?? 430);
  if (!Number.isInteger(adds) || adds < 0 || !Number.isFinite(zoom)) throw Error('Invalid hover setup');
  if (adds) await primeCircle({mouse, set, waitFor, idleExpr}, startRevision);
  const x = width / 2, y = height / 2;
  await mouse('mouseMoved', x, y);
  await sleep(250);
  if (zoom) {
    await evaluate('window.__sdfPerf.clear()');
    await send('Input.dispatchMouseEvent', {type: 'mouseWheel', x, y, deltaX: 0, deltaY: zoom});
    if (!await waitFor(idleExpr, 60000)) throw Error('Zoom did not settle');
  }
  await sleep(500);
  await evaluate(`(() => {
    const ring = document.getElementById('brush-cursor');
    let pending;
    window.hoverStats = { moves: 0, delays: [], handlerDelays: [] };
    window.addEventListener('pointermove', e => {
      pending = { clientX: e.clientX, clientY: e.clientY, timeStamp: e.timeStamp, received: performance.now() };
      hoverStats.moves++;
    }, true);
    new MutationObserver(() => {
      if (!pending || ring.hidden) return;
      const rect = ring.getBoundingClientRect();
      if (Math.abs(rect.x + rect.width / 2 - pending.clientX) > 0.5 ||
          Math.abs(rect.y + rect.height / 2 - pending.clientY) > 0.5) return;
      hoverStats.delays.push(performance.now() - pending.timeStamp);
      hoverStats.handlerDelays.push(performance.now() - pending.received);
      pending = null;
    }).observe(ring, {attributes: true, attributeFilter: ['style']});
    window.__sdfPerf.clear();
  })()`);
  for (let k = 0; k < 120; k++) {
    const radius = 170 * (1 + 0.39 * Math.sin(0.35 * k));
    await mouse('mouseMoved', Math.round(x + radius * Math.cos(k * 0.22)),
      Math.round(y + radius * Math.sin(k * 0.22)));
    await sleep(13);
  }
  await sleep(50);
  const {moves, delays, handlerDelays, samples} = await evaluate('({...hoverStats, samples:window.__sdfPerf.snapshot()})');
  const ofKind = kind => samples.filter(s => s.kind === kind);
  const frames = ofKind('present-submit');
  const gaps = frames.slice(1).map((s, i) => s.end - frames[i].end);
  const picks = ofKind('cursor-pick').filter(s => !s.reused);
  const finalState = await evaluate(status);
  if (!gaps.length || !delays.length || !picks.some(s => s.hit) || ofKind('stream').length ||
      finalState.error || finalState.edits !== adds || finalState.strokes !== adds + priorGrabs) {
    throw Error('Invalid hover run: ' + JSON.stringify({moves, picks:picks.length, finalState}));
  }
  return {zoom, moves, positioned: delays.length, freshPicks: picks.length,
    medianRingMs: round(median(delays)), p95RingMs: round(p95(delays)),
    p95HandlerToRingMs: round(p95(handlerDelays)), p95PickMs: round(p95(picks.map(s => s.traceMs))),
    presentFps: round(1000 * gaps.length / sum(gaps)), p95GapMs: round(p95(gaps)),
    traces: ofKind('render-submit').length, reused: ofKind('render-reuse').length, finalState};
}

// Prime a reproducible dense patch and then measure the deformation itself.
async function grabCircle({name, mouse, button, set, waitFor, evaluate, idleExpr, send, status}) {
  if (!Number.isInteger(adds) || adds < 1 || grabs < 2) throw Error('Use --adds >= 1 and --grabs >= 2');
  const point = await primeCircle({mouse, set, waitFor, idleExpr});
  await button('grab');
  await set('size', 30);
  await evaluate(`window.addEventListener('pointerup', e => { window.lastRelease = e.timeStamp; });
    for (const id of ['hud', 'sculpt-ui', 'brush-cursor', 'symmetry-overlay', 'shortcuts', 'overlay']) {
      document.getElementById(id)?.style.setProperty('visibility', 'hidden', 'important');
    }`);
  await sleep(300);
  const measures = [];
  const capture = async tag => {
    await sleep(150);
    const { data } = await send('Page.captureScreenshot', { format:'png',
      clip: { x: width / 2 - 240, y: height / 2 - 220, width: 480, height: 440, scale: 1 } });
    if (imagePrefix) writeFileSync(imagePrefix.replace(/(\.png)?$/i, `-${name}-${tag}.png`), Buffer.from(data, 'base64'));
    if (referenceImages.has(tag) && referenceImages.get(tag) !== data) throw Error(`Grab mismatch at ${tag}`);
    referenceImages.set(tag, data);
    return data;
  };
  const settle = async n => {
    if (!await waitFor(`window.__sdfStrokes === ${adds+n} && window.__sdfEdits === ${adds} &&
        window.__sdfPerf.snapshot().some(s => s.kind === 'edit-to-submit') && ${idleExpr}`, 30000)) {
      throw Error(`Grab ${n} did not settle: ${JSON.stringify(await evaluate(status))}`);
    }
  };
  await capture('setup');
  for (let i = 0; i < grabs; i++) {
    const [x,y] = point(i % 3 - 1);
    const dx = i % 2 ? -32 : 32;
    await mouse('mouseMoved', x, y);
    await sleep(80);
    await evaluate('window.__sdfPerf.clear(); window.lastRelease = null');
    await mouse('mousePressed', x, y, true);
    await mouse('mouseMoved', x + dx / 2, y + 4, true);
    await sleep(50);
    await mouse('mouseMoved', x + dx, y + 8, true);
    await mouse('mouseReleased', x + dx, y + 8);
    await settle(i+1);
    await capture(`grab-${i+1}`);
    const {samples, release} = await evaluate('({ samples:window.__sdfPerf.snapshot(), release:window.lastRelease })');
    const streams = samples.filter(s => s.kind === 'stream');
    const submit = samples.filter(s => s.kind === 'edit-to-submit').at(-1);
    const gpu = samples.filter(s => s.kind === 'gpu-stream-bake');
    if (!release || submit.end < release || streams.some(s => s.failed)) throw Error('Invalid Grab submission');
    measures.push({ grab:i+1, releaseMs:round(submit.end-release), editMs:round(submit.ms),
      planMs:round(sum(streams.map(s => s.planMs))), gpuMs:gpu.length ? round(sum(gpu.map(s => s.gpuMs))) : null,
      bricks:sum(streams.map(s => s.baked)), partialBricks:sum(streams.map(s => s.partialBricks)),
      reusedRefs:sum(streams.map(s => s.reusedRefs)), bakeRefs:sum(streams.map(s => s.bakeRefs)) });
  }
  for (const action of ['undo', 'redo']) {
    await evaluate('window.__sdfPerf.clear()');
    await button(action);
    const n = action === 'undo' ? grabs-1 : grabs;
    await settle(n);
    if (await capture(action) !== referenceImages.get(`grab-${n}`)) throw Error(`Grab ${action} mismatch`);
  }
  const finalState = await evaluate(status);
  if (finalState.error || measures.some(m => m.partialBricks > 0) !== knownModes[name].incremental ||
      referenceImages.get(`grab-${grabs}`) === referenceImages.get(`grab-${grabs-1}`)) {
    throw Error(`Invalid history or missing partial reuse: ${JSON.stringify(measures)}`);
  }
  return { finalState, measures, summary: {
    medianReleaseMs:round(median(measures.map(m => m.releaseMs))), p95ReleaseMs:round(p95(measures.map(m => m.releaseMs))),
    medianGpuMs:round(median(measures.map(m => m.gpuMs))), medianPlanMs:round(median(measures.map(m => m.planMs))),
    partialBricks:sum(measures.map(m => m.partialBricks)), bricks:sum(measures.map(m => m.bricks)),
  } };
}

async function runMode(name, mode) {
  const url = modeUrl(mode);
  let screenshotPath = null;
  const { socket, send, consoleLines, exceptions } = await connect();
  const evaluate = async (expression) => {
    const { result, exceptionDetails } = await send('Runtime.evaluate', {
      expression,
      returnByValue: true,
      awaitPromise: true,
    });
    if (exceptionDetails) {
      throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.text);
    }
    return result.value;
  };
  const waitFor = async (expression, timeout = 20000) => {
    const end = Date.now() + timeout;
    while (Date.now() < end) {
      if (await evaluate(expression)) return true;
      await sleep(mode.history || mode.parity || mode.grab || mode.hover ? 8 : 50);
    }
    return false;
  };
  const mouse = (type, x, y, held = false) =>
    send('Input.dispatchMouseEvent', {
      type,
      x,
      y,
      button: type === 'mouseMoved' && !held ? 'none' : 'left',
      buttons: held ? 1 : 0,
      clickCount: type === 'mouseMoved' ? 0 : 1,
    });
  const button = (id) => evaluate(`document.getElementById('sculpt-${id}').click()`);
  const set = (id, value) =>
    evaluate(`(() => {
      const e = document.getElementById('sculpt-${id}');
      e.value = '${value}';
      e.dispatchEvent(new Event('input', { bubbles: true }));
      e.dispatchEvent(new Event('change', { bubbles: true }));
    })()`);
  const click = async (x, y) => {
    await mouse('mouseMoved', x, y);
    await mouse('mousePressed', x, y, true);
    await mouse('mouseReleased', x, y);
  };
  const idleExpr = `(() => {
    const samples = window.__sdfPerf.snapshot();
    const stream = samples.filter(sample => sample.kind === 'stream').at(-1);
    return !!stream && stream.queuedRevisions === 0 && stream.pending === 0 &&
      ${mode.history || mode.circle || mode.parity || mode.grab || mode.hover ? 'stream.cameraPending === 0 && stream.detailRemaining === 0' : 'true'};
  })()`;
  const status = `({
    strokes: window.__sdfStrokes,
    edits: window.__sdfEdits,
    error: window.__sdfError ?? null,
    status: document.getElementById('hud-status')?.innerText,
  })`;

  try {
    await send('Page.enable');
    await send('Runtime.enable');
    await send('Emulation.setDeviceMetricsOverride', {
      width,
      height,
      deviceScaleFactor: 1,
      mobile: false,
    });
    await send('Page.navigate', { url });
    if (!(await waitFor('window.__sdfReady === true', 120000))) {
      throw new Error('viewer did not become ready');
    }
    if (await evaluate('!document.getElementById("start").hidden')) {
      await evaluate('document.getElementById("start").click()');
    }
    if (!(await waitFor('!document.getElementById("sculpt-ui").hidden && window.__sdfFrames > 2'))) {
      throw new Error('Sculpt workspace did not open');
    }
    const verifyBrowser = () => {
      const error = consoleLines.find(line => /validation error|uncaptured error|GPUDevice|^error:/i.test(line));
      if (error || exceptions.length) throw Error(error || exceptions[0]);
    };
    verifyBrowser();
    if (symmetry) {
      await evaluate(`(() => {
        const axes = ${JSON.stringify(symmetry)};
        for (const axis of 'XYZ') {
          const button = document.getElementById('sculpt-symmetry-' + axis.toLowerCase());
          if ((button.getAttribute('aria-pressed') === 'true') !== axes.includes(axis)) button.click();
        }
      })()`);
      await sleep(250);
      if (!await evaluate('document.getElementById("sculpt-symmetry").getAttribute("aria-pressed") === "true"')) {
        await button('symmetry');
      }
      if (!await waitFor('document.getElementById("sculpt-symmetry").getAttribute("aria-pressed") === "true"')) {
        throw new Error('Symmetry did not activate');
      }
    }
    // Use the same Add settings before starting each workload.
    await button('add');
    await set('size', 15);
    await set('smoothness', 50);
    await set('strength', 100);
    await sleep(100);
    if (mode.grab) {
      const result = await grabCircle({name, mouse, button, set, waitFor, evaluate, idleExpr, send, status});
      verifyBrowser();
      return {name, query:url, ...result};
    }
    const startRevision = priorGrabs && (mode.circle || mode.parity || mode.hover)
      ? await deformPath({ center: width / 2 - (mode.circle ? 180 : 0), mouse, button, set, waitFor, evaluate, idleExpr })
      : 0;
    if (mode.hover) {
      const result = await hover({mouse, set, waitFor, evaluate, idleExpr, send, status}, startRevision);
      verifyBrowser();
      return {name, query: url, ...result};
    }
    if (mode.circle) {
      const result = await circleStroke({ mouse, evaluate, waitFor, set, idleExpr, status, startRevision });
      verifyBrowser();
      if (result.windows.some(w => w.reusedRefs > 0) !== mode.incremental) {
        throw Error('Unexpected incremental bake activity');
      }
      return { name, query: url, sizeCm: circleSize, ...result };
    }
    if (mode.parity) {
      const result = await checkParity({ name, send, button, set, mouse, evaluate, waitFor, status, startRevision });
      verifyBrowser();
      return { name, query: url, ...result };
    }
    let expectedStrokes = 0;
    let expectedEdits = 0;
    const initialAdds = mode.history ? 0 : adds;
    for (let i = 0; i < initialAdds; i++) {
      const x = width / 2 + ((i % 5) - 2) * 95;
      const y = height / 2 + (Math.floor(i / 5) - 2) * 75;
      await evaluate('window.__sdfPerf.clear()');
      await click(x, y);
      expectedStrokes += 1;
      expectedEdits += 1;
      const settled = await waitFor(
        `window.__sdfStrokes === ${expectedStrokes} && window.__sdfEdits === ${expectedEdits} &&
         window.__sdfPerf.snapshot().some(sample => sample.kind === 'edit-to-submit') &&
         ${idleExpr}`,
      );
      if (!settled) {
        throw new Error(
          `initial addition ${i + 1} did not settle: ${JSON.stringify(await evaluate(status))}`,
        );
      }
    }

    if (mode.grabs > 0) {
      await button('grab');
      await set('size', 30);
      await set('strength', 100);
      await sleep(100);
      for (let i = 1; i <= mode.grabs; i++) {
        const x = width / 2 + (i % 2 === 0 ? 4 : 0);
        const y = height / 2;
        const dx = i % 2 === 1 ? 40 : -40;
        await evaluate('window.__sdfPerf.clear()');
        await mouse('mouseMoved', x, y);
        await mouse('mousePressed', x, y, true);
        await mouse('mouseMoved', x + dx / 2, y, true);
        await mouse('mouseMoved', x + dx, y, true);
        await mouse('mouseReleased', x + dx, y);
        expectedStrokes += 1;
        const settled = await waitFor(
          `window.__sdfStrokes === ${expectedStrokes} &&
           window.__sdfPerf.snapshot().some(sample => sample.kind === 'edit-to-submit') &&
           ${idleExpr}`,
          25000,
        );
        if (!settled) {
          throw new Error(
            `Grab ${i} did not settle: ${JSON.stringify(await evaluate(status))}`,
          );
        }
      }
    }

    if (settleMs > 0) await sleep(settleMs);
    // The deformation probes start away from the centre. History repeats one grid.
    await button('add');
    await set('size', mode.history ? historySize : 12);
    await set('smoothness', 50);
    await sleep(100);
    await evaluate(`(() => {
      window.__benchLongTasks = [];
      if (!window.__benchLongObserver) {
        window.__benchLongObserver = new PerformanceObserver(list => {
          for (const entry of list.getEntries()) {
            window.__benchLongTasks.push({ start: entry.startTime, duration: entry.duration });
          }
        });
        window.__benchLongObserver.observe({ type: 'longtask', buffered: false });
      }
    })()`);

    const probes = [];
    const count = mode.history ? historyEdits : probeSpecs.length;
    for (let i = 0; i < count; i++) {
      const spec = mode.history ? historyProbe(i) : probeSpecs[i];
      if (mode.history && i % 20 === 0) {
        await button(spec.group);
        await sleep(60);
      }
      await evaluate(`window.__benchSampleBoundsBefore = (() => {
        const stream = window.__sdfPerf.snapshot().filter(sample => sample.kind === 'stream').at(-1);
        return stream?.sampleBounds ?? 0;
      })(); window.__sdfPerf.clear(); window.__benchLongTasks = []`);
      await click(spec.x, spec.y);
      expectedStrokes += 1;
      expectedEdits += 1;
      // HUD counters refresh only every 200 ms. In a sustained run use the
      // submitted revision to pace clicks, then check the counters at the end.
      const submitted = `window.__sdfPerf.snapshot().some(sample => sample.kind === 'edit-to-submit')`;
      const settled = await waitFor(
        mode.history
          ? submitted
          : `window.__sdfStrokes === ${expectedStrokes} &&
             window.__sdfEdits === ${expectedEdits} && ${submitted} && ${idleExpr}`,
        30000,
      );
      if (!settled) {
        throw new Error(
          `probe ${i + 1} at ${spec.x},${spec.y} did not settle: ${JSON.stringify(await evaluate(status))}`,
        );
      }
      if (!mode.history) await sleep(120);
      const probe = await evaluate(`(() => {
        const samples = window.__sdfPerf.snapshot();
        const edit = samples.find(sample => sample.kind === 'edit-to-submit');
        const worker = samples.filter(sample => sample.kind === 'edit-worker-plan');
        const plans = samples.filter(sample => sample.kind === 'stream-plan-breakdown');
        const streams = samples.filter(sample => sample.kind === 'stream');
        return {
          edit,
          worker: worker.map(sample => ({
            workerMs: sample.workerMs, bricks: sample.bricks, totalBricks: sample.totalBricks,
            plannerMs: sample.plannerMs, occupancyMs: sample.occupancyMs,
            activeMs: sample.activeMs, boundsMs: sample.boundsMs, threads: sample.threads,
            activeRefs: sample.activeRefs, maxActive: sample.maxActive,
          })),
          plans: plans.map(sample => ({
            occupancyMs: sample.occupancyMs, activeEditsMs: sample.activeEditsMs,
            fieldBoundsMs: sample.fieldBoundsMs,
          })),
          pending: Math.max(0, ...streams.map(sample => sample.pending)),
          sampleBoundsBefore: window.__benchSampleBoundsBefore,
          sampleBoundsMax: Math.max(0, ...streams.map(sample => sample.sampleBounds ?? 0)),
          maxAtlasInUse: Math.max(0, ...streams.map(sample => sample.atlasInUse ?? 0)),
          planMs: streams.reduce((total, sample) => total + sample.planMs, 0),
          planFrames: streams.filter(sample => sample.planMs > 0).length,
          planCells: streams.reduce((total, sample) => total + (sample.planCellsResolved ?? 0), 0),
          longTasks: window.__benchLongTasks.map(entry => entry.duration),
        };
      })()`);
      if (mode.history && (probe.edit.revision !== expectedEdits || !probe.edit.fromPointer)) {
        throw new Error(`expected pointer revision ${expectedEdits}, got ${JSON.stringify(probe.edit)}`);
      }
      probes.push({
        ...spec,
        status: mode.history ? undefined : await evaluate(status),
        ...probe,
      });
      await evaluate('window.__benchLongTasks = []');
    }

    if (mode.history) {
      const settled = await waitFor(
        `window.__sdfStrokes === ${expectedStrokes} &&
         window.__sdfEdits === ${expectedEdits} && ${idleExpr}`,
        30000,
      );
      if (!settled) throw new Error('history edits did not finish refining');
    }
    const finalState = await evaluate(status);
    if (finalState.error) throw new Error(`viewer error: ${finalState.error}`);
    verifyBrowser();
    if (imagePrefix) {
      await evaluate(`(() => {
        for (const id of ['hud', 'sculpt-ui', 'shortcuts', 'overlay', 'brush-cursor', 'symmetry-overlay', 'landings']) {
          const element = document.getElementById(id);
          if (element) element.style.visibility = 'hidden';
        }
      })()`);
      await sleep(150);
      const { data } = await send('Page.captureScreenshot', { format: 'png' });
      screenshotPath = imagePrefix.replace(/(\.png)?$/i, `-${name}.png`);
      writeFileSync(screenshotPath, Buffer.from(data, 'base64'));
    }

    const summaryFor = (items) => ({
      count: items.length,
      medianMs: round(median(items.map((item) => item.edit?.ms))),
      p95Ms: round(p95(items.map((item) => item.edit?.ms))),
      maxMs: round(Math.max(...items.map((item) => item.edit?.ms ?? 0))),
      medianAdmissionToPublishMs: round(
        median(items.map((item) => item.edit?.admissionToPublishMs)),
      ),
      medianPending: median(items.map((item) => item.pending)),
      medianSampleBounds: median(items.map((item) => item.sampleBoundsMax)),
      medianPlanMs: round(median(items.map((item) => item.planMs))),
      medianPlanFrames: median(items.map((item) => item.planFrames)),
      medianPlanCells: median(items.map((item) => item.planCells)),
      medianWorkerBricks: median(
        items.map((item) => Math.max(0, ...item.worker.map((sample) => sample.totalBricks))),
      ),
      workerPlans: sum(items.map((item) => item.worker.length)),
    });
    const cleaned = probes.map((probe) => {
      const workerMs = sum(probe.worker.map((sample) => sample.workerMs));
      const occupancy = sum(
        probe.worker.length
          ? probe.worker.map((sample) => sample.occupancyMs)
          : probe.plans.map((sample) => sample.occupancyMs),
      );
      const active = sum(
        probe.worker.length
          ? probe.worker.map((sample) => sample.activeMs)
          : probe.plans.map((sample) => sample.activeEditsMs),
      );
      const bounds = sum(
        probe.worker.length
          ? probe.worker.map((sample) => sample.boundsMs)
          : probe.plans.map((sample) => sample.fieldBoundsMs),
      );
      return {
        group: probe.group,
        x: probe.x,
        y: probe.y,
        ...(mode.history ? { revision: probe.edit.revision } : { status: probe.status }),
        editMs: round(probe.edit?.ms),
        queueToAdmissionMs: round(probe.edit?.queueToAdmissionMs),
        admissionToPublishMs: round(probe.edit?.admissionToPublishMs),
        publishToSubmitMs: round(probe.edit?.publishToSubmitMs),
        pending: probe.pending,
        sampleBoundsBefore: probe.sampleBoundsBefore,
        sampleBoundsMax: probe.sampleBoundsMax,
        maxAtlasInUse: probe.maxAtlasInUse,
        planMs: round(probe.planMs),
        planFrames: probe.planFrames,
        planCells: probe.planCells,
        workerPlans: probe.worker.length,
        workerMs: round(workerMs),
        occupancyMs: round(occupancy),
        activeMs: round(active),
        boundsMs: round(bounds),
        longTasksMs: probe.longTasks.map((duration) => round(duration)),
        longTasks: probe.longTasks.length,
      };
    });
    const result = {
      name,
      query: url,
      configuredWorker: mode.worker,
      configuredGrabs: mode.grabs,
      additions: mode.history ? historyEdits / 2 : adds,
      ...(mode.history && { subtractions: historyEdits / 2, sizeCm: historySize }),
      probeCount: cleaned.length,
      summary: {
        ...(mode.history
          ? { first40: summaryFor(probes.slice(0, 40)), last40: summaryFor(probes.slice(-40)) }
          : {
              offCenter: summaryFor(probes.filter((probe) => probe.group === 'off-center')),
              center: summaryFor(probes.filter((probe) => probe.group === 'center')),
            }),
        longTasks: cleaned.reduce((total, probe) => total + probe.longTasks, 0),
      },
      probes: cleaned,
      finalState,
      screenshot: screenshotPath,
      exceptions,
      consoleErrors: [],
    };
    if (mode.history) {
      console.error(
        `benchmark ${name}: first 40 median ${result.summary.first40.medianMs} ms, ` +
          `last 40 median ${result.summary.last40.medianMs} ms, p95 ${result.summary.last40.p95Ms} ms`,
      );
      return result;
    }
    console.error(
      `benchmark ${name}: centre additions median ` +
        `${result.summary.center.medianMs} ms, off-centre ` +
        `${result.summary.offCenter.medianMs} ms, worker plans ` +
        `${result.summary.center.workerPlans}`,
    );
    return result;
  } finally {
    try {
      await send('Page.close');
    } catch {
      // The target may already be gone.
    }
    socket.close();
  }
}

const report = {
  settings: {
    ...(modeNames.some(name => !knownModes[name].history && !knownModes[name].circle && !knownModes[name].parity) && { adds, grabs }),
    ...(modeNames.includes('history') && { historyEdits, historySize }),
    width,
    height,
    editMs: editMs ?? null,
  },
  symmetry: symmetry || "off",
  modes: [],
};
for (const name of modeNames) {
  report.modes.push(await runMode(name, knownModes[name]));
}
if (outPath) {
  writeFileSync(outPath, JSON.stringify(report, null, 2));
}
console.log(JSON.stringify(report, null, 2));
