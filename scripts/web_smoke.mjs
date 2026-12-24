#!/usr/bin/env node
// Headless-browser smoke test for the web clipmap viewer.
//
// Usage:
//   node scripts/web_smoke.mjs --out /tmp/sdf-sculpt.png
//   node scripts/web_smoke.mjs --url http://127.0.0.1:8080/?scene=csg \
//     --fly --out artifacts/web_csg.png [--timeout 180] [--port 9222]
//
// Edit smoke: hold the brush, require multiple stamps, and capture the result:
//   node scripts/web_smoke.mjs --url '.../large_world&pose=hero_eye' \
//     --edit-mode 3 --brush 1.0 --click '640,600' --hold-ms 800 --out artifacts/web_edit.png
//
// The script attaches to an already-running Chrome DevTools endpoint, opens a
// tab, waits for the viewer's `window.__sdfReady` bridge, writes a screenshot,
// and prints the HUD state as JSON. Exit code 1 on timeout, page error, a
// missing render, or an edit-count mismatch.

import { writeFileSync } from 'node:fs';

const args = new Map();
for (let i = 2; i < process.argv.length; i++) {
  const token = process.argv[i];
  if (!token.startsWith('--')) {
    continue;
  }
  const key = token.slice(2);
  const next = process.argv[i + 1];
  if (next === undefined || next.startsWith('--')) {
    args.set(key, 'true');
  } else {
    args.set(key, next);
    i += 1;
  }
}
const url = args.get('url') ?? 'http://127.0.0.1:8080/';
const out = args.get('out') ?? 'artifacts/web_viewer.png';
const port = Number(args.get('port') ?? 9222);
const timeoutSeconds = Number(args.get('timeout') ?? 180);
const touch = args.has('touch');
const width = Number(args.get('width') ?? (touch ? 390 : 1280));
const height = Number(args.get('height') ?? (touch ? 844 : 800));
const edit = args.has('edit') || args.has('edit-mode');
const editMode = Number(args.get('edit-mode') ?? 1);
const clicks = (args.get('click') ?? '')
  .split(';')
  .map((pair) => pair.split(',').map(Number))
  .filter((pair) => pair.length === 2 && pair.every(Number.isFinite));
const brushPresses = Number(args.get('brush-presses') ?? 0);
const holdMs = Number(args.get('hold-ms') ?? 0);
const cameraRoute = args.get('camera-route');
const actorSampleMs = Number(args.get('actor-sample-ms') ?? 0);
if (args.has('actor-sample-ms') &&
    (!Number.isFinite(actorSampleMs) || actorSampleMs <= 0 || !args.has('perf-out'))) {
  throw new Error('--actor-sample-ms needs a positive duration and --perf-out');
}
const lookRoute = cameraRoute?.startsWith('look-');
const expectTurnQuality = args.has('expect-turn-quality');
if (cameraRoute && !['cruise-stop', 'sprint-return', 'sprint-turn', 'sprint-stop', 'look-sweep', 'look-ground'].includes(cameraRoute)) {
  throw new Error('unknown --camera-route');
}
if (cameraRoute && (!args.has('perf-out') || clicks.length)) {
  throw new Error('--camera-route needs --perf-out and runs without brush input');
}
if (expectTurnQuality && !lookRoute) {
  throw new Error('--expect-turn-quality needs a mouse-look camera route');
}
const dragTo = args.get('drag-to')?.split(',').map(Number);
const moveEdit = args.get('move-edit');
if (moveEdit && (!['strafe', 'sprint-strafe'].includes(moveEdit) || clicks.length !== 1 || !args.has('perf-out'))) {
  throw new Error('--move-edit needs strafe or sprint-strafe, one --click and --perf-out');
}
if (dragTo && (dragTo.length !== 2 || !dragTo.every(Number.isFinite) || holdMs <= 0)) {
  throw new Error('--drag-to needs x,y and a positive --hold-ms');
}
const timedStroke = Boolean(dragTo || args.has('timed-stroke'));
if (timedStroke && holdMs <= 0) {
  throw new Error('--timed-stroke needs a positive --hold-ms');
}
const expectEdits = args.has('expect-edits')
  ? Number(args.get('expect-edits'))
  : clicks.length > 0
    ? clicks.length * (holdMs > 0 ? 2 : 1)
    : -1;

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function p95(values) {
  const sorted = values.filter(Number.isFinite).sort((a, b) => a - b);
  return sorted[Math.ceil(sorted.length * 0.95) - 1] ?? null;
}

function summarizeStreaming(samples, { start, stop }) {
  const moving = samples.filter((sample) => sample.start >= start && sample.start < stop);
  const coverage = samples.filter((sample) => sample.kind === 'camera-coverage');
  const movingCoverage = coverage.filter((sample) => sample.start >= start && sample.start < stop);
  const presents = moving.filter((sample) => sample.kind === 'present-submit');
  const presentedFrames = new Set(presents.map((sample) => sample.frame));
  const streams = moving.filter((sample) => sample.kind === 'stream' && !sample.betweenFrames);
  let firstFull;
  let recoveryMs = null;
  for (const sample of coverage) {
    if (sample.start < stop) continue;
    if (sample.nearViewFineSamples < sample.nearViewSamples) {
      firstFull = undefined;
    } else {
      firstFull ??= sample.start;
      if (sample.start - firstFull >= 125) {
        recoveryMs = firstFull - stop;
        break;
      }
    }
  }
  return {
    recoveryMs,
    movingPresentGapP95: p95(presents.slice(1).map((sample, i) => sample.start - presents[i].start)),
    movingUnresolvedFineP95: p95(movingCoverage
      .map((sample) => sample.nearViewSamples - sample.nearViewFineSamples)),
    movingUnresolvedInFineP95: p95(movingCoverage.map((sample) => sample.nearViewFineUnresolved)),
    movingOutsideFineP95: p95(movingCoverage.map((sample) => sample.nearViewOutsideFine)),
    movingFullFineShare: movingCoverage.length ? movingCoverage.filter((sample) =>
      sample.nearViewFineSamples === sample.nearViewSamples).length / movingCoverage.length : null,
    movingFocusLagP95: p95(streams.map((sample) => sample.requestedFocusLagM)),
    movingPlanP95: p95(streams.map((sample) => sample.planMs)),
    movingPublishP95: p95(streams.filter((sample) => sample.published).map((sample) => sample.publishMs)),
    movingGpuTraceP95: p95(samples.filter((sample) => sample.kind === 'gpu-trace' &&
      presentedFrames.has(sample.frame)).map((sample) => sample.gpuMs)),
    streamFailures: samples.filter((sample) => sample.kind === 'stream-error' || sample.failed).length,
  };
}

function summarizeEdits(samples, gesture) {
  const edits = samples.filter((sample) => sample.kind === 'edit-to-submit');
  const stamps = samples.filter((sample) => sample.kind === 'stamp-to-submit');
  const streams = samples.filter((sample) => sample.kind === 'stream');
  const picks = samples.filter((sample) => sample.kind === 'pick');
  const start = moveEdit ? gesture?.moveStart : gesture?.start;
  const end = moveEdit ? gesture?.moveEnd : gesture?.end;
  const presents = samples.filter((sample) => sample.kind === 'present-submit' &&
    sample.start >= start && sample.start < end);
  const movingStreams = moveEdit ? streams.filter((sample) =>
    sample.start >= start && sample.start < end && !sample.betweenFrames) : [];
  const valid = (name) => edits.map((sample) => sample[name]).filter((ms) => ms >= 0);
  return {
    submittedStamps: stamps.length,
    submittedRevisions: edits.length,
    revisionsCoveredByLaterFrames: edits.filter((sample) => sample.submittedRevision > sample.revision).length,
    pickAttempts: picks.length,
    pickHits: picks.filter((sample) => sample.hit).length,
    pickP95: p95(picks.map((sample) => sample.ms)),
    stampToSubmitP95: p95(stamps.map((sample) => sample.ms)),
    sampleToEnqueueP95: p95(stamps.map((sample) => sample.sampleToEnqueueMs)),
    queueToAdmissionP95: p95(valid('queueToAdmissionMs')),
    admissionToPublishP95: p95(valid('admissionToPublishMs')),
    publishToSubmitP95: p95(valid('publishToSubmitMs')),
    releaseToLastSubmitMs: gesture && stamps.length
      ? Math.max(0, stamps.at(-1).end - gesture.end) : null,
    gesturePresentGapP95: p95(presents.slice(1).map((sample, i) => sample.start - presents[i].start)),
    blockedStrokeCallbacks: samples.filter((sample) => sample.kind === 'stroke-backpressure').length,
    reusedMisses: samples.filter((sample) => sample.kind === 'stroke-miss-reused').length,
    editBricksBaked: streams.filter((sample) => sample.activeEdit >= 0)
      .reduce((total, sample) => total + sample.baked, 0),
    cameraYieldsForEdits: streams.at(-1)?.cameraYieldsForEdits ?? 0,
    cameraPublications: streams.filter((sample) => sample.published && !sample.publishedEdit).length,
    movingCameraPublications: movingStreams.filter((sample) => sample.published && !sample.publishedEdit).length,
    movingFocusLagP95: p95(movingStreams.map((sample) => sample.requestedFocusLagM)),
    streamFailures: samples.filter((sample) => sample.kind === 'stream-error' || sample.failed).length,
  };
}

function summarizeActors(samples, { start, stop }) {
  const inWindow = samples.filter((sample) => sample.start >= start && sample.start < stop);
  const presents = inWindow.filter((sample) => sample.kind === 'present-submit');
  const frames = new Set(presents.map((sample) => sample.frame));
  const poses = inWindow.filter((sample) => sample.kind === 'actor-submit');
  const updates = inWindow.filter((sample) => sample.kind === 'stream');
  const distinct = new Set(poses.map((sample) => sample.sequence)).size;
  const atlas = poses.map((sample) => sample.atlasInUse);
  return {
    submittedFrames: presents.length,
    sampledActors: poses[0]?.actors ?? 0,
    distinctPoses: distinct,
    nominalRefreshShare: poses.length ? Math.min(1, distinct / ((stop - start) * 0.06)) : null,
    poseAgeP95: p95(poses.map((sample) => sample.ageMs)),
    frameGapP95: p95(presents.slice(1).map((sample, i) => sample.start - presents[i].start)),
    gpuTraceP95: p95(samples.filter((sample) => sample.kind === 'gpu-trace' &&
      frames.has(sample.frame)).map((sample) => sample.gpuMs)),
    distinctRevisions: new Set(presents.map((sample) => sample.revision)).size,
    atlasSlotRange: atlas.length ? Math.max(...atlas) - Math.min(...atlas) : null,
    streamSteps: updates.length,
    cameraPublications: updates.filter((sample) => sample.published && !sample.publishedEdit).length,
    editPublications: updates.filter((sample) => sample.publishedEdit).length,
    bricksBaked: updates.reduce((sum, sample) => sum + sample.baked, 0),
  };
}

async function connect() {
  const response = await fetch(
    `http://127.0.0.1:${port}/json/new?about:blank`,
    { method: 'PUT' },
  );
  if (!response.ok) {
    throw new Error(`could not open a DevTools target: ${response.status}`);
  }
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
      if (message.error) {
        reject(new Error(`${message.error.message} (${message.error.code})`));
      } else {
        resolve(message.result);
      }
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
    if (message.method === 'Log.entryAdded') {
      const entry = message.params.entry;
      if (entry.level === 'error') {
        consoleLines.push(`log: ${entry.text}`);
      }
    }
  });

  const send = (method, params = {}) =>
    new Promise((resolve, reject) => {
      const id = nextId++;
      pending.set(id, { resolve, reject });
      socket.send(JSON.stringify({ id, method, params }));
    });

  return { target, socket, send, consoleLines, exceptions };
}

const session = await connect();
const { target, socket, send, consoleLines, exceptions } = session;

await send('Page.enable');
await send('Page.bringToFront');
await send('Runtime.enable');
await send('Log.enable');
await send('Network.enable');
await send('Network.setCacheDisabled', { cacheDisabled: true });
await send('Emulation.setDeviceMetricsOverride', {
  width,
  height,
  deviceScaleFactor: 1,
  mobile: touch,
});
if (touch) {
  await send('Emulation.setTouchEmulationEnabled', { enabled: true, maxTouchPoints: 2 });
}
const query = new URL(url).searchParams;
const defaultEntry = !query.has('scene') && !query.get('project') && !query.has('model');
// Hold the binary until all four previews are usable. The chooser must
// work even when the network is much slower than the rest of the page.
if (defaultEntry) {
  await send('Fetch.enable', { patterns: [{ urlPattern: '*/pkg/sdf_web_bg.wasm*' }] });
}
const navigation = await send('Page.navigate', { url });
if (navigation.errorText) {
  throw new Error(`could not open the viewer: ${navigation.errorText}`);
}

const probe = `
(() => {
  if (!document.getElementById('overlay')) return null;
  const text = (id) => {
    const el = document.getElementById(id);
    return el ? el.textContent : null;
  };
  return JSON.stringify({
    ready: window.__sdfReady === true,
    error: window.__sdfError || null,
    scene: window.__sdfScene || null,
    buildMs: window.__sdfBuildMs || 0,
    edits: window.__sdfEdits || 0,
    frames: window.__sdfFrames || 0,
    camera: window.__sdfCamera || null,
    title: text('hud-title'),
    fps: text('hud-fps'),
    stats: text('hud-stats'),
    stream: text('hud-stream'),
    status: text('hud-status'),
    sculpt: document.getElementById('view').hasAttribute('data-sculpt-mode'),
    editMode: document.getElementById('edit-mode').value,
    brush: Number(document.getElementById('brush').value).toFixed(2) + ' m',
    smoothness: document.getElementById('smoothness').value + '%',
    uiHidden: document.getElementById('viewer-ui').hidden,
    startVisible: !document.getElementById('start').hidden,
    overlay: document.getElementById('overlay').style.display,
    adapter: text('adapter'),
  });
})()
`;

if (defaultEntry) {
  if (!await waitFor(`document.querySelector('#project-start')?.open &&
    document.querySelectorAll('#project-start .start-card img').length === 4 &&
    [...document.querySelectorAll('#project-start .start-card img')].every(img => img.naturalWidth > 0)`)) {
    throw new Error('expected the opening dialog with a fresh sphere and three example previews');
  }
  if (!args.has('sculpt-projects') && !args.has('shape-studio')) {
    for (const type of ['keyDown', 'keyUp']) {
      await send('Input.dispatchKeyEvent', { type, code: 'Escape', key: 'Escape', windowsVirtualKeyCode: 27 });
    }
    if (!await waitFor('!document.querySelector("#project-start").open')) throw new Error('opening dialog did not close');
  }
  await send('Fetch.disable');
}

if (args.has('live-dab-bench') || args.has('sculpt-projects') || args.has('example-thumbnail') || args.has('shape-studio')) {
  const projectsSmoke = args.has('live-dab-bench')
    ? (await import('./live_dab_smoke.mjs')).liveDabSmoke
    : args.has('shape-studio')
    ? (await import('./shape_studio_smoke.mjs')).shapeStudioSmoke
    : (await import('./sculpt_projects_smoke.mjs')).projectsSmoke;
  try {
    await projectsSmoke({ send, socket, waitFor, width, height, out, args, exceptions, consoleLines });
  } finally {
    await send('Page.close');
    socket.close();
  }
  process.exit(0);
}

const deadline = Date.now() + timeoutSeconds * 1000;
let state = null;
while (Date.now() < deadline) {
  const result = await send('Runtime.evaluate', {
    expression: probe,
    returnByValue: true,
  });
  if (result.result.value) {
    state = JSON.parse(result.result.value);
  }
  if (state?.error || state?.ready) {
    break;
  }
  await sleep(500);
}

if (!state) {
  console.error('no probe result');
  process.exit(1);
}
if (state.error) {
  console.error(JSON.stringify({ ...state, console: consoleLines, exceptions }, null, 2));
  process.exit(1);
}
if (!state.ready) {
  console.error(
    JSON.stringify(
      { timedOut: true, ...state, console: consoleLines, exceptions },
      null,
      2,
    ),
  );
  process.exit(1);
}

async function waitFor(expression, timeoutMs = 15000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const result = await send('Runtime.evaluate', {
      expression,
      returnByValue: true,
    });
    if (result.result.value === true) {
      return true;
    }
    await sleep(150);
  }
  return false;
}

async function pressKey(code, key) {
  await send('Input.dispatchKeyEvent', { type: 'keyDown', code, key });
  await send('Input.dispatchKeyEvent', { type: 'keyUp', code, key });
}

if (defaultEntry && (state.scene !== 'sculpt' || !state.sculpt)) {
  throw new Error(`expected Clay Sphere as the default scene, got ${state.scene}`);
}
const sculpt = state.sculpt;
// Parametric projects open in Model. The brush workload below exercises Sculpt.
if (sculpt) await send('Runtime.evaluate', {expression:
  'if(document.querySelector("#sculpt-ui[data-modeling]")) document.querySelector("#mode-sculpt").click()'});

if (sculpt && !await waitFor(`(() => {
  const tool = document.getElementById('${touch ? 'sculpt-m-add' : 'sculpt-add'}');
  return document.getElementById('start').hidden &&
    getComputedStyle(document.getElementById('overlay')).display === 'none' &&
    getComputedStyle(document.getElementById('viewer-ui')).display === 'none' &&
    tool.getAttribute('aria-pressed') === 'true' && tool.getBoundingClientRect().width > 0 &&
    window.__sdfPointerLocked === false && window.__sdfFrames > ${state.frames};
})()`)) {
  throw new Error('expected Sculpt to open with Add selected, without Start or pointer capture');
}

// A stationary view should progress from complete parent coverage to a
// populated L0, then retain it through a centre-ray zoom. With adaptive
// refinement a smooth scene may settle entirely on L1 and a zoom can add L0.
if (args.has('sculpt-refinement')) {
  if (!sculpt || query.get('perf') !== '1') throw Error('Use a sculpt URL with perf=1');
  const evaluate = async expression => {
    const result = await send('Runtime.evaluate', { expression, returnByValue: true });
    if (result.exceptionDetails) throw Error(result.exceptionDetails.text);
    return result.result.value;
  };
  const adaptive = Number(query.get('lod_error_px')) > 0;
  const settled = `(() => {
    const step = __sdfPerf.snapshot().findLast(s => s.kind === 'stream');
    return !!step && !step.cameraPending && !step.pending &&
      (${adaptive} ? step.geometricDeferred >= 0 : step.fineBricks > 0);
  })()`;
  if (!await waitFor(settled, 30000)) throw Error('Fine coverage did not settle');
  const samples = await evaluate('__sdfPerf.snapshot()');
  const steps = samples.filter(s => s.kind === 'stream');
  const build = samples.find(s => s.kind === 'build');
  const first = samples.find(s => s.kind === 'present-submit');
  const last = steps.at(-1);
  if (!build || !first || !last.atlasInUse) throw Error('Missing initial coverage');
  if (adaptive && !last.geometricDeferred) throw Error('Expected deferred fine regions');
  if (!adaptive || last.fineBricks || query.get('model') === 'microphone') {
    if (!steps.some(s => s.cameraPending && s.atlasInUse > 0 &&
        s.fineBricks < last.fineBricks) || last.end <= first.end || !last.regionPublications) {
      throw Error('Expected progressive refinement after the first frame');
    }
  }
  let resident = last.fineBricks;
  for (const deltaY of [650, -650]) {
    const start = await evaluate('performance.now()');
    await send('Input.dispatchMouseEvent', {
      type: 'mouseWheel', x: width / 2, y: height / 2, deltaX: 0, deltaY,
    });
    if (!await waitFor(`__sdfPerf.snapshot().some(s => s.kind === 'stream' && s.start > ${start}) && ${settled}`)) {
      throw Error('Zoom did not settle');
    }
    const history = await evaluate('__sdfPerf.snapshot()');
    for (const step of history) {
      if (step.kind === 'stream-error' || step.failed) throw Error('Stream error during refinement');
      if (step.kind !== 'stream' || step.start <= start) continue;
      if (step.fineBricks < resident || (!adaptive && step.fineBricks !== resident)) {
        throw Error('Unexpected change in fine residency during centre-ray zoom');
      }
      resident = step.fineBricks;
    }
  }
  console.log(JSON.stringify({ fineBricks: last.fineBricks, afterZoom: resident,
    geometricDeferred: last.geometricDeferred, firstSubmitMs: first.end - build.start,
    refinedMs: last.end - build.start, publications: last.regionPublications }));
}

if (args.has('sculpt-symmetry')) {
  const { symmetrySmoke } = await import('./sculpt_symmetry_smoke.mjs');
  try {
    await symmetrySmoke({ send, waitFor, state, width, height, out, args, exceptions, consoleLines });
  } finally {
    await send('Page.close');
    socket.close();
  }
  process.exit(0);
}

if (args.has('sculpt-deform')) {
  const { sculptSmoke } = await import('./sculpt_smoke.mjs');
  try {
    await sculptSmoke({ send, waitFor, state, width, height, out, args, exceptions, consoleLines });
  } finally {
    await send('Page.close');
    socket.close();
  }
  process.exit(0);
}

if (sculpt) {
  // Sculpt starts directly, so the world Start and navigation checks below
  // do not apply. The sculpt-specific flags exercise its brush gestures.
  const shot = await send('Page.captureScreenshot', { format: 'png', captureBeyondViewport: false });
  writeFileSync(out, Buffer.from(shot.data, 'base64'));
  const final = await send('Runtime.evaluate', { expression: probe, returnByValue: true });
  const summary = JSON.parse(final.result.value);
  const ok = !summary.error && exceptions.length === 0;
  console.log(JSON.stringify({ ok, out, console: consoleLines, exceptions, ...summary }, null, 2));
  await send('Page.close');
  socket.close();
  process.exit(ok ? 0 : 1);
}

if (!state.startVisible || !state.uiHidden || state.frames < 1) {
  throw new Error('expected a Start button over a rendered scene with the UI hidden');
}
if (!await waitFor(`window.__sdfFrames > ${state.frames} &&
    !document.getElementById('start').hidden &&
    window.__sdfCamera === ${JSON.stringify(state.camera)} && window.__sdfEdits === 0`)) {
  throw new Error('expected rendering to continue behind Start with the camera and edits paused');
}
if (state.scene === 'cake_world' && !query.has('autopilot') &&
    state.camera !== 'eye -10.00,5.65,34.00 target -8.00,5.50,10.00') {
  throw new Error(`expected the Cake World walking spawn, got ${state.camera}`);
}
if (state.scene === 'cake_world' && query.get('stream') !== '0' && !query.has('autopilot')) {
  const mode = touch ? 'flight' : 'walking';
  if (!state.status.includes(` · ${mode} · `) ||
      state.editMode !== '4' || state.brush !== '0.50 m' || state.smoothness !== '80%') {
    throw new Error(`unexpected default viewer settings: ${JSON.stringify(state)}`);
  }
}

// Model the browser's pointer-lock event in headless Chrome. Dispatch it only
// when the Start button actually calls requestPointerLock on the canvas.
await send('Runtime.evaluate', {
  expression: `(() => {
    const canvas = document.getElementById('view');
    canvas.requestPointerLock = () => {
      Object.defineProperty(document, 'pointerLockElement', { configurable: true, value: canvas });
      document.dispatchEvent(new Event('pointerlockchange'));
    };
    document.getElementById('start').click();
    delete canvas.requestPointerLock;
  })()`,
});
if (!await waitFor(`window.__sdfPointerLocked === ${!touch} &&
    getComputedStyle(document.getElementById('overlay')).display === 'none'`)) {
  throw new Error('clicking Start did not activate the viewer');
}
if (!touch) {
  await send('Runtime.evaluate', {
    expression: `delete document.pointerLockElement;
      document.dispatchEvent(new Event('pointerlockchange'));`,
  });
  if (!await waitFor('window.__sdfPointerLocked === false')) {
    throw new Error('the viewer did not register pointer release');
  }
}
await pressKey('KeyH', 'h');
if (!await waitFor("!document.getElementById('viewer-ui').hidden")) {
  throw new Error('H did not show the viewer UI');
}
await pressKey('KeyH', 'h');
if (!await waitFor("document.getElementById('viewer-ui').hidden")) {
  throw new Error('H did not hide the viewer UI');
}
if ((args.has('fly') || actorSampleMs || moveEdit || (cameraRoute && !lookRoute)) &&
    state.status.includes(' · walking · ')) {
  await pressKey('KeyC', 'c');
  if (!await waitFor("document.getElementById('hud-status').textContent.includes(' · flight · ')")) {
    throw new Error('C did not switch the viewer to flight');
  }
}
if (args.has('reset-camera') || actorSampleMs || moveEdit || cameraRoute) {
  await pressKey('KeyR', 'r');
}

// Let the first render compile its pipelines before scripting input; otherwise
// a long first frame can swallow the toggle and the clicks.
await sleep(1200);
if (touch) {
  const evaluate = async (expression) =>
    (await send('Runtime.evaluate', { expression, returnByValue: true })).result.value;
  const getCamera = () => evaluate('window.__sdfCamera');
  const pose = (camera) => camera.match(/-?\d+\.\d+/g).map(Number);
  const delta = (from, to) => to.map((value, i) => value - from[i]);
  const axis = (camera) => {
    const values = pose(camera);
    return delta(values.slice(0, 3), values.slice(3));
  };
  const expectMoved = async (before) => {
    if (!await waitFor(`window.__sdfCamera !== ${JSON.stringify(before)}`)) {
      throw new Error('the gesture did not move the camera');
    }
    // The HUD samples the camera every 200 ms and may catch part of a pinch.
    await sleep(250);
    return getCamera();
  };
  const x = Math.round(width / 2);
  const y = Math.round(height * 0.68);
  const dispatch = (type, ...xs) => send('Input.dispatchTouchEvent', {
    type,
    touchPoints: xs.map((pointX, id) => ({ x: pointX, y, id })),
  });
  const pinch = async (from, to) => {
    await dispatch('touchStart', x - from, x + from);
    await dispatch('touchMove', x - to, x + to);
    await dispatch('touchEnd');
  };

  const home = await getCamera();
  await pressKey('KeyC', 'c');
  await dispatch('touchStart', x);
  await sleep(450);
  await dispatch('touchEnd');
  if (await getCamera() !== home || await evaluate('window.__sdfEdits') !== 0 ||
      !await evaluate("document.getElementById('hud-status').textContent.includes(' · flight · ')")) {
    throw new Error('compact controls moved or edited during a stationary hold');
  }

  await dispatch('touchStart', x);
  await dispatch('touchMove', x + 45);
  await dispatch('touchEnd');
  const swiveled = await expectMoved(home);
  if (Math.hypot(...delta(pose(home).slice(0, 3), pose(swiveled).slice(0, 3))) > 0.02 ||
      Math.abs(Math.hypot(...axis(home)) - Math.hypot(...axis(swiveled))) > 0.04) {
    throw new Error('the swipe did not swivel in place');
  }

  await pinch(30, 60);
  const closer = await expectMoved(swiveled);
  const heading = axis(swiveled);
  const distance = Math.hypot(...heading);
  const step = delta(pose(swiveled).slice(0, 3), pose(closer).slice(0, 3));
  const stride = Math.hypot(...step);
  if (stride === 0 || Math.hypot(...delta(heading, axis(closer))) > 0.04 ||
      Math.hypot(...delta(step, heading.map((value) => value * stride / distance))) > 0.04) {
    throw new Error('the pinch did not translate the camera forward along its view axis');
  }

  const count = Math.ceil(distance / stride) + 1;
  for (let i = 1; i < count; i++) await pinch(30, 60);
  const beyond = await expectMoved(closer);
  const traveled = delta(pose(swiveled).slice(0, 3), pose(beyond).slice(0, 3));
  if (Math.hypot(...traveled) <= distance ||
      Math.hypot(...delta(step.map((value) => value * count), traveled)) > 0.02 * (count + 1)) {
    throw new Error('repeated pinches did not keep traveling at the same rate past the original target');
  }

  for (let i = 0; i < count; i++) await pinch(60, 30);
  const farther = await expectMoved(beyond);
  if (Math.hypot(...delta(pose(swiveled), pose(farther))) > 0.04 ||
      await evaluate('window.__sdfEdits') !== 0) {
    throw new Error('reverse pinches did not return the camera to its previous position');
  }

  await send('Input.dispatchMouseEvent', { type: 'mousePressed', x, y, button: 'right', buttons: 2 });
  await send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: x + 45, y, buttons: 2 });
  await send('Input.dispatchMouseEvent', { type: 'mouseReleased', x: x + 45, y, button: 'right' });
  const panned = await expectMoved(farther);
  if (Math.hypot(...delta(axis(farther), axis(panned))) > 0.04 ||
      await evaluate('window.__sdfEdits') !== 0) {
    throw new Error('right-drag did not pan without changing the view direction or zoom');
  }

  await pressKey('KeyR', 'r');
  if (!await waitFor(`window.__sdfCamera === ${JSON.stringify(home)}`)) {
    throw new Error('failed to reset the camera before testing tap actions');
  }
  await dispatch('touchStart', x);
  await dispatch('touchEnd');
  if (!await waitFor('window.__sdfEdits === 1')) {
    throw new Error('a brush tap did not stamp exactly once');
  }
  await evaluate("document.getElementById('tap-shoot').click()");
  await dispatch('touchStart', x);
  await dispatch('touchEnd');
  if (!await waitFor("document.getElementById('hud-status').textContent.includes('shot fired · 1 balls')") ||
      await evaluate('window.__sdfEdits') !== 1) {
    throw new Error('a shoot tap did not fire exactly one ball');
  }
}
let actorWindow;
if (actorSampleMs && !cameraRoute && !clicks.length) {
  const { result } = await send('Runtime.evaluate', {
    expression: `(async () => {
      window.__sdfPerf.clear();
      const start = performance.now();
      await new Promise(resolve => setTimeout(resolve, ${actorSampleMs}));
      return {start, stop: performance.now()};
    })()`,
    awaitPromise: true,
    returnByValue: true,
  });
  actorWindow = result.value;
  if (!actorWindow) throw new Error('actor measurement needs perf=1');
}
let cameraRouteTimes;
if (cameraRoute) {
  const { result, exceptionDetails } = await send('Runtime.evaluate', {
    expression: `(async route => {
      const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
      const key = (type, code) => window.dispatchEvent(new KeyboardEvent(type, {code}));
      const canvas = document.getElementById('view');
      if (route.startsWith('look-')) {
        Object.defineProperty(document, 'pointerLockElement', {configurable: true, value: canvas});
        document.dispatchEvent(new Event('pointerlockchange'));
        const move = (movementX, movementY = 0) =>
          document.dispatchEvent(new MouseEvent('mousemove', {movementX, movementY}));
        if (route === 'look-ground') {
          move(0, 120);
          await pause(250);
        }
        window.__sdfPerf.clear();
        const start = performance.now();
        const duration = 2400;
        const pixelsPerMillisecond = (2 * Math.PI) / (0.0032 * duration);
        let sent = 0;
        while (sent < Math.round(duration * pixelsPerMillisecond)) {
          await pause(8);
          const next = Math.round(Math.min(duration, performance.now() - start) * pixelsPerMillisecond);
          move(next - sent);
          sent = next;
        }
        // Let the frame loop consume the last accumulated mouse delta.
        await pause(75);
        const stop = performance.now();
        delete document.pointerLockElement;
        document.dispatchEvent(new Event('pointerlockchange'));
        return {start, stop, duration, sent};
      }
      window.__sdfPerf.clear();
      const start = performance.now();
      const cruise = route === 'cruise-stop';
      if (!cruise) key('keydown', 'ShiftLeft');
      key('keydown', 'KeyW');
      await pause(cruise ? 3200 : 1600);
      const change = performance.now();
      key('keyup', 'KeyW');
      if (route === 'sprint-turn') {
        Object.defineProperty(document, 'pointerLockElement', {configurable: true, value: canvas});
        document.dispatchEvent(new Event('pointerlockchange'));
        // Match OrbitCamera::look's 0.0032 radians per CSS pixel.
        document.dispatchEvent(new MouseEvent('mousemove', {movementX: Math.round(Math.PI / 0.0032)}));
        key('keydown', 'KeyW');
      } else if (route === 'sprint-return') {
        key('keydown', 'KeyS');
      }
      if (route === 'sprint-turn' || route === 'sprint-return') await pause(1600);
      const stop = performance.now();
      key('keyup', 'KeyW');
      key('keyup', 'KeyS');
      key('keyup', 'ShiftLeft');
      if (route === 'sprint-turn') {
        delete document.pointerLockElement;
        document.dispatchEvent(new Event('pointerlockchange'));
      }
      return {start, change, stop};
    })(${JSON.stringify(cameraRoute)})`,
    awaitPromise: true,
    returnByValue: true,
  });
  if (exceptionDetails || !result.value) {
    throw new Error('camera route did not complete; enable perf=1');
  }
  cameraRouteTimes = result.value;
}
if (edit) {
  await send('Runtime.evaluate', {
    expression: `(() => {
      const select = document.getElementById('edit-mode');
      select.value = '${editMode}';
      select.dispatchEvent(new Event('change', { bubbles: true }));
      return select.value;
    })()`,
    returnByValue: true,
  });
  await waitFor(`window.__sdfEditMode === ${editMode}`);
}
if (args.has('brush')) {
  const radius = Number(args.get('brush'));
  await send('Runtime.evaluate', {
    expression: `(() => {
      const range = document.getElementById('brush');
      range.value = '${radius}';
      range.dispatchEvent(new Event('input', { bubbles: true }));
    })()`,
  });
  await waitFor(`Number(document.getElementById('brush').value) === ${radius}`);
}
if (args.has('smoothness')) {
  const percent = Number(args.get('smoothness'));
  await send('Runtime.evaluate', {
    expression: `(() => {
      const range = document.getElementById('smoothness');
      range.value = '${percent}';
      range.dispatchEvent(new Event('input', { bubbles: true }));
    })()`,
  });
  await waitFor(`Number(document.getElementById('smoothness').value) === ${percent}`);
}
for (let i = 0; i < brushPresses; i++) {
  await send('Input.dispatchKeyEvent', {
    type: 'keyDown',
    code: 'BracketRight',
    key: ']',
    windowsVirtualKeyCode: 221,
    nativeVirtualKeyCode: 221,
  });
  await send('Input.dispatchKeyEvent', {
    type: 'keyUp',
    code: 'BracketRight',
    key: ']',
    windowsVirtualKeyCode: 221,
    nativeVirtualKeyCode: 221,
  });
  await sleep(180);
}
if (brushPresses > 0) {
  await waitFor("document.getElementById('hud-status').textContent.includes('brush radius')");
}
const strokeDurationsMs = [];
let editGesture;
for (const [x, y] of clicks) {
  if (timedStroke || moveEdit) {
    // Time the gesture in the page so a DevTools round trip for each pointer
    // move cannot extend the stroke when the renderer is busy.
    const { result, exceptionDetails } = await send('Runtime.evaluate', {
      expression: `(async (x, y, endX, endY, durationMs, motion) => {
        const canvas = document.getElementById('view');
        const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
        const key = (kind, code) => window.dispatchEvent(new KeyboardEvent(kind, {code}));
        const pointer = (kind, clientX, clientY, buttons) =>
          canvas.dispatchEvent(new PointerEvent(kind, {
            pointerId: 0x5df, pointerType: 'mouse', isPrimary: true, button: 0,
            clientX, clientY, buttons, bubbles: true, cancelable: true,
          }));
        const moveStart = performance.now();
        if (motion) {
          if (motion === 'sprint-strafe') key('keydown', 'ShiftLeft');
          key('keydown', 'KeyD');
          await pause(320);
        }
        const start = performance.now();
        pointer('pointerdown', x, y, 1);
        if (durationMs > 0) {
          let elapsed = performance.now() - start;
          while (elapsed < durationMs) {
            const progress = elapsed / durationMs;
            pointer('pointermove', x + (endX - x) * progress, y + (endY - y) * progress, 1);
            await pause(Math.min(16, durationMs - elapsed));
            elapsed = performance.now() - start;
          }
        }
        pointer('pointerup', endX, endY, 0);
        const end = performance.now();
        if (motion) {
          await pause(300);
          key('keyup', 'KeyD');
          key('keyup', 'ShiftLeft');
        }
        return {start, end, moveStart, moveEnd: performance.now()};
      })(...${JSON.stringify([x, y, ...(dragTo ?? [x, y]), holdMs, moveEdit ?? null])})`,
      awaitPromise: true,
      returnByValue: true,
    });
    if (exceptionDetails || !Number.isFinite(result.value?.end)) {
      throw new Error('timed stroke did not complete');
    }
    editGesture = result.value;
    strokeDurationsMs.push(editGesture.end - editGesture.start);
  } else {
    await send('Input.dispatchMouseEvent', {
      type: 'mousePressed', x, y, button: 'left', buttons: 1, clickCount: 1,
    });
    if (holdMs > 0) {
      await sleep(holdMs);
    }
    await send('Input.dispatchMouseEvent', {
      type: 'mouseReleased', x, y, button: 'left', buttons: 0, clickCount: 1,
    });
  }
  await sleep(600);
}
let edits = 0;
if (expectEdits >= 0) {
  for (let i = 0; i < 40 && edits < expectEdits; i++) {
    const result = await send('Runtime.evaluate', {
      expression: 'window.__sdfEdits || 0',
      returnByValue: true,
    });
    edits = Number(result.result.value ?? 0);
    if (edits >= expectEdits) break;
    await sleep(250);
  }
  if (edits < expectEdits) {
    console.error(
      JSON.stringify({ editMismatch: true, expected: expectEdits, actual: edits }, null, 2),
    );
    process.exit(1);
  }
}

if (args.has('perf-out') && expectEdits > 0) {
  const settled = await waitFor(`window.__sdfEdits >= ${expectEdits} &&
    window.__sdfPerf?.snapshot()
      .filter(sample => sample.kind === 'stamp-to-submit').length === window.__sdfEdits`);
  if (!settled) {
    const { result } = await send('Runtime.evaluate', {
      expression: 'window.__sdfPerf?.snapshot()',
      returnByValue: true,
    });
    writeFileSync(args.get('perf-out'), JSON.stringify(result.value ?? [], null, 2));
    throw new Error('timed out waiting for the authored stamps to reach canvas submission');
  }
  const { result } = await send('Runtime.evaluate', {
    expression: 'window.__sdfEdits',
    returnByValue: true,
  });
  edits = result.value;
}

// Let a few rendered frames settle before the capture.
await sleep(1500);
if (holdMs > 0 && clicks.length > 0 && expectEdits >= 0) {
  const result = await send('Runtime.evaluate', {
    expression: 'window.__sdfEdits || 0',
    returnByValue: true,
  });
  if (result.result.value !== edits) {
    throw new Error('the brush continued stamping after release');
  }
}

const shot = await send('Page.captureScreenshot', {
  format: 'png',
  captureBeyondViewport: false,
});
writeFileSync(out, Buffer.from(shot.data, 'base64'));

const canvasOut = args.get('canvas-out');
if (canvasOut) {
  const dataUrl = await send('Runtime.evaluate', {
    expression: "document.getElementById('view').toDataURL('image/png')",
    returnByValue: true,
  });
  const value = dataUrl.result.value ?? '';
  const comma = value.indexOf(',');
  if (comma > 0) {
    writeFileSync(canvasOut, Buffer.from(value.slice(comma + 1), 'base64'));
  } else {
    console.error('canvas toDataURL unavailable:', value.slice(0, 200));
  }
}

const final = await send('Runtime.evaluate', {
  expression: probe,
  returnByValue: true,
});
const summary = JSON.parse(final.result.value);
const perfOut = args.get('perf-out');
let streamingSummary;
let editSummary;
let actorSummary;
if (perfOut) {
  const { result } = await send('Runtime.evaluate', {
    expression: 'window.__sdfPerf?.snapshot()',
    returnByValue: true,
  });
  const samples = result.value;
  if (!Array.isArray(samples) || !samples.some((sample) => sample.kind === 'present-submit')) {
    throw new Error('no performance samples captured; add perf=1 to the viewer URL');
  }
  if (lookRoute && !samples.some((sample) => sample.kind === 'look')) {
    throw new Error('no mouse-look input reached a frame');
  }
  if (expectTurnQuality) {
    const { start, duration } = cameraRouteTimes;
    const renders = samples.filter((sample) => sample.kind === 'render-submit');
    const settled = renders.at(-1)?.traceHeight;
    if (!(settled > 540) || !renders.some((sample) =>
      sample.start >= start && sample.start < start + duration && sample.traceHeight === 540)) {
      throw new Error('expected fast mouse-look frames at 540p and full quality after turning');
    }
  }
  if (cameraRoute && !lookRoute && !samples.some((sample) => sample.kind === 'camera-coverage')) {
    throw new Error('no camera probes captured; add perf_camera_probe=1 to the viewer URL');
  }
  if (cameraRoute && !lookRoute) {
    streamingSummary = summarizeStreaming(samples, cameraRouteTimes);
  }
  if (clicks.length) editSummary = summarizeEdits(samples, editGesture);
  const actorRange = actorWindow ?? cameraRouteTimes ??
    (editGesture && {start: editGesture.moveStart, stop: editGesture.moveEnd});
  if (actorSampleMs && actorRange) {
    actorSummary = summarizeActors(samples, actorRange);
    const requested = Number(query.get('actors') ?? 0);
    if (requested > 0 && requested <= 16 &&
        (actorSummary.sampledActors !== requested || actorSummary.distinctPoses < 2)) {
      throw new Error('the requested actors did not submit animated poses');
    }
    if (actorWindow && !query.has('autopilot') &&
        (actorSummary.distinctRevisions !== 1 || actorSummary.bricksBaked ||
          actorSummary.atlasSlotRange > 0)) {
      throw new Error('fixed-camera actor animation changed baked world state');
    }
  }
  writeFileSync(perfOut, JSON.stringify(samples, null, 2));
  if (streamingSummary?.streamFailures || editSummary?.streamFailures) {
    throw new Error(`browser workload had a streaming failure; see ${perfOut}`);
  }
  if (clicks.length > 0 && expectEdits > 0) {
    const queued = samples.filter((sample) => sample.kind === 'edit-enqueue' && sample.accepted);
    const publishedStamps = samples.filter((sample) => sample.kind === 'stamp-to-submit');
    const submittedRevisions = new Set(samples.filter((sample) =>
      sample.kind === 'edit-to-submit').map((sample) => sample.revision));
    if (publishedStamps.length < expectEdits || !queued.every((edit) =>
      submittedRevisions.has(edit.revision))) {
      throw new Error(`expected accepted edits to reach a canvas submission; see ${perfOut}`);
    }
  }
}
let undoVerified = false;
if (args.has('undo-last')) {
  if (!perfOut || summary.edits < 1) {
    throw new Error('--undo-last needs --perf-out and at least one authored edit');
  }
  await pressKey('KeyZ', 'z');
  undoVerified = await waitFor(`window.__sdfEdits === ${summary.edits - 1} &&
    window.__sdfPerf.snapshot().some(sample =>
      sample.kind === 'undo-enqueue' && sample.accepted &&
      window.__sdfPerf.snapshot().some(frame => frame.kind === 'present-submit' &&
        frame.revision === sample.revision && frame.start >= sample.end))`);
  if (!undoVerified) {
    throw new Error('undo did not remove exactly one stamp and reach canvas submission');
  }
}
console.log(
  JSON.stringify(
    {
      ok: true,
      out,
      console: consoleLines,
      exceptions,
      ...(strokeDurationsMs.length ? { strokeDurationsMs } : {}),
      ...(cameraRouteTimes ? { cameraRouteTimes } : {}),
      ...(streamingSummary ? { streamingSummary } : {}),
      ...(editGesture ? { editGesture } : {}),
      ...(editSummary ? { editSummary } : {}),
      ...(actorSummary ? { actorSummary } : {}),
      ...(undoVerified ? { undoVerified } : {}),
      ...summary,
    },
    null,
    2,
  ),
);

await send('Page.close');
socket.close();
process.exit(0);
