#!/usr/bin/env node
// Measure live Grab preview cadence in a served viewer using Node 24 and a
// separate Chrome profile with --remote-debugging-port=9222. Examples:
//   node scripts/sculpt_preview_bench.mjs --port 9222 \
//     --url 'http://127.0.0.1:8080/?scene=example:sculpt_portrait&perf_gpu=1' \
//     --size 40 --pull-percent 75 --prior 6 --out /tmp/portrait.json
//   node scripts/sculpt_preview_bench.mjs --read /tmp/portrait.json
//
// One 270° arc, ramping to the requested fraction of the projected brush
// radius over its first fifth. Only count distinct previews actually submitted
// between first movement and release. Submission excludes GPU and display latency.
import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { parseArgs } from 'node:util';

const flags = [
  'read', 'out', 'url', 'scene', 'port', 'width', 'height', 'size', 'strength',
  'pull-percent', 'moves', 'move-ms', 'prior', 'press-ms', 'hover-ms', 'symmetry',
];
const { values: args } = parseArgs({
  options: {
    ...Object.fromEntries(flags.map(name => [name, { type: 'string' }])),
    'gpu-done': { type: 'boolean' },
    'wait-for-refinement': { type: 'boolean' },
    'expect-pregrab': { type: 'boolean' },
    help: { type: 'boolean', short: 'h' },
  },
});
if (args.help) {
  console.log(`Run with Node 24 and an open Chrome DevTools endpoint.
  --url URL          Viewer URL (default http://127.0.0.1:8080/, enables perf=1)
  --scene NAME       Override scene (default example:sculpt_snow_cone)
  --port N           Local Chrome debugging port (9222)
  --width W --height H  CSS viewport at device scale 1 (1280 × 720)
  --size N           Brush size slider, 5–80 (30)
  --strength N       Brush strength, 10–100 (100)
  --pull-percent N   Arc radius as percentage of brush radius (75)
  --moves N          Target number of moves (120)
  --move-ms N        Target time between moves (17 ms)
  --hover-ms N       Pause over the brush hit before pressing (default 0 ms)
  --expect-pregrab   Require one completed hover refill before the measured press
  --press-ms N       Pause between press and movement (100 ms)
  --gpu-done         Also measure GPU queue completion callbacks (adds overhead)
  --wait-for-refinement  Start after the initial fine windows finish streaming
  --prior N          Alternating 10 px Grabs before measurement (0)
  --symmetry AXES    Enabled reflection axes, e.g. X or XYZ (off)
  --out PATH         Save raw perf trace
  --read PATH        Summarize a saved trace without launching a test`);
  process.exit(0);
}

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const round = value => Number.isFinite(value) ? +value.toFixed(2) : null;
const gaps = times => times.slice(1).map((t, i) => t - times[i]);

function median(values) {
  const sorted = values.filter(Number.isFinite).sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return round(sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2);
}

function p95(values) {
  const sorted = values.filter(Number.isFinite).sort((a, b) => a - b);
  return round(sorted[Math.ceil(sorted.length * 0.95) - 1]);
}

function summarize(trace) {
  const { samples, times, status, scene, radius, url, r, prior, exceptions, longTasks } = trace;
  assert(samples.length < 4096, 'Performance ring buffer full. Reduce --moves or --move-ms.');
  const hover = trace.hoverSamples ?? [];
  const hoverStream = hover.findLast(s => s.kind === 'stream');
  const hoverRequests = hover.filter(s => s.kind === 'grab-hover');
  const hoverFineAdded = hoverStream && Number.isFinite(trace.beforeHover)
    ? hoverStream.fineBricks - trace.beforeHover : 0;
  const hoverPending = Boolean(hoverStream?.pending || hoverStream?.cameraPending);
  if (args['expect-pregrab']) {
    assert(hoverRequests.length === 1 && hoverRequests[0].regions > 0,
      'Expected one Grab hover request. Use adaptive refinement with --hover-ms 250.');
    assert(!hoverPending && hoverFineAdded > 0, 'Hover did not publish new fine bricks before press');
    assert(!hover.some(s => s.kind === 'edit-enqueue'), 'Hover authored a scene edit');
    assert(!samples.some(s => s.kind === 'grab-hover'), 'Unexpected hover request during or after Grab');
  }
  const errors = [...samples, ...hover].filter(s => s.kind === 'stream-error' || s.failed).length;
  const consoleErrors = trace.consoleLines.filter(line => /^error:|uncaptured error|validation error/i.test(line));
  assert(!status.error && !exceptions.length && !consoleErrors.length && !errors,
    JSON.stringify({ status, exceptions, consoleErrors, errors }));
  assert.equal(status.strokes, (prior ?? 0) + 1, 'Expected one new Grab stroke');
  const moves = times.filter(e => e[0] === 'pointermove');
  const start = moves[0]?.[1];
  const release = times.find(e => e[0] === 'pointerup');
  const end = release?.[1];
  assert(times[0]?.[0] === 'pointerdown' && start < end, 'Missing or invalid Grab gesture');
  const commit = samples.find(s => s.kind === 'edit-enqueue' && s.accepted && s.start >= release[2]);
  assert(commit && samples.some(s => s.kind === 'present-submit' && s.revision === commit.revision),
    'No submitted commit after release');
  // Traces saved before volume became the default only recorded the URL.
  const volume = (trace.previewMode ?? new URL(url).searchParams.get('sculpt_preview')) === 'volume';
  const liveEnqueues = samples.filter(s => s.kind === 'edit-enqueue' && s.start < release[2]);
  const commits = samples.filter(s => s.kind === 'edit-enqueue' && s.accepted && s.start >= release[2]);
  let refillFrames = 0;
  let handoffMs = null;
  if (volume) {
    const captures = samples.filter(s => s.kind === 'sculpt-volume-begin');
    assert(captures.length === 1 && captures[0].accepted,
      'Expected one captured volume for the measured Grab; adaptive fallback is not a volume measurement');
    if (captures[0].captureRegions !== undefined) {
      assert.equal(captures[0].captureRegions, 2 ** (trace.workload?.symmetry?.length ?? 0),
        'Expected a capture for each reflected brush');
    }
    assert.equal(liveEnqueues.length, 0, 'Volume preview must not enqueue live edits');
    assert.equal(commits.length, 1, 'Volume preview must enqueue exactly one accepted commit');
    assert(!samples.some(s => s.kind === 'sculpt-volume-preview' && s.accepted === 0),
      'Volume rejected a warp during the measured stroke');
    const afterRelease = samples.filter(s => s.kind === 'present-submit' && s.start >= commit.end);
    // Older traces had no refill marker and retired at publication.
    const handoff = afterRelease.findIndex(s => s.revision === commit.revision && !s.deformationRefill);
    assert(handoff >= 0 && afterRelease.slice(handoff).every(s => !s.previewId),
      'Volume must retire on the first frame with the committed fine cells');
    refillFrames = afterRelease.slice(0, handoff).filter(s => s.revision === commit.revision).length;
    handoffMs = round(afterRelease[handoff].end - release[1]);
    const lastWarp = samples.findLast(s => s.kind === 'sculpt-volume-preview' && s.accepted);
    assert(lastWarp?.warped && afterRelease.slice(0, handoff).every(s => s.previewId === lastWarp.previewId),
      'Final warp must stay visible through publication and fine refill');
  }
  const motion = samples.filter(s => s.start >= start && s.end < end);
  const of = kind => motion.filter(s => s.kind === kind);
  const presents = of('present-submit');
  const presentedFrames = new Set(presents.map(s => s.frame));
  const settled = samples.find(s => s.kind === 'stream' && s.start >= commit.end &&
    s.revision === commit.revision && !s.pending && !s.queuedRevisions && !s.cameraPending && !s.detailRemaining);
  // Match each actual frame to its preview update or adaptive revision, even
  // when backpressure skipped an intermediate update or publication.
  const accepted = new Set(of('edit-enqueue').filter(s => s.accepted).map(s => s.revision));
  const updates = new Map(of('sculpt-volume-preview').map(s => [s.previewId, s]));
  const firstVolumeSubmissions = [];
  const seen = new Set();
  const changedPresents = volume ? presents.filter(s => {
    const update = updates.get(s.previewId);
    if (!update || seen.has(s.previewId)) return false;
    seen.add(s.previewId);
    firstVolumeSubmissions.push({ update, present: s });
    return true;
  }) : presents.filter(s => accepted.delete(s.revision));
  const changes = changedPresents.map(s => s.end);
  assert(changes.length, 'No changed preview submitted during movement');
  const done = new Map(trace.gpuDone);
  if (trace.gpuDone) {
    assert(changes.every(t => done.has(t)), 'Missing GPU completion for a changed frame');
  }
  const intervals = gaps(changes);
  const hz = n => round(n * 1000 / (end - start));
  const tasks = longTasks?.filter(t => t.start < end && t.start + t.duration > start);
  const delivered = moves.map(([, timestamp, handler]) => handler - timestamp);
  const submitted = of('edit-to-submit').filter(s => s.revision === s.submittedRevision);
  const updateLatencies = firstVolumeSubmissions.map(({ update, present }) => present.end - update.start);
  const inputLatencies = firstVolumeSubmissions
    .filter(({ update }) => update.inputStart >= 0 && update.inputStart <= update.start)
    .map(({ update, present }) => present.end - update.inputStart);
  return {
    scene, radius, radiusPx: r, url, symmetry: trace.workload?.symmetry || "off", previewMode: volume ? 'volume' : 'adaptive',
    hoverMs: trace.workload?.hoverMs ?? 0,
    hoverRegions: hoverRequests.reduce((n, s) => n + s.regions, 0), hoverFineAdded, hoverPending,
    motionMs: round(end - start), strokes: status.strokes,
    moves: moves.length, inputDeliveryP95Ms: p95(delivered), inputDeliveryMedianMs: median(delivered),
    changes: changes.length, updatesHz: hz(changes.length), submittedFramesHz: hz(presents.length),
    gapMedianMs: median(intervals), gapP95Ms: p95(intervals), maxGapMs: round(Math.max(...intervals)),
    timeToFirstMs: round(changes[0] - start), lastToReleaseMs: round(end - changes.at(-1)),
    timeToFirstGpuDoneMs: round(done.get(changes[0]) - start),
    submitToGpuDoneP95Ms: p95(changes.map(t => done.get(t) - t)),
    pressToFirstMs: round(changes[0] - times[0][1]),
    medianPreviewToSubmitMs: median(updateLatencies), previewToSubmitP95Ms: p95(updateLatencies),
    medianMoveToSubmitMs: median(inputLatencies), moveToSubmitP95Ms: p95(inputLatencies),
    liveEnqueues: liveEnqueues.length, commits: commits.length, refillFrames, handoffMs,
    captureRegions: samples.find(s => s.kind === 'sculpt-volume-begin')?.captureRegions ?? null,
    persistentMiB: round(samples.find(s => s.kind === 'sculpt-volume-begin')?.persistentBytes / 1048576),
    gpuTraceP95Ms: p95(samples.filter(s => s.kind === 'gpu-trace' && presentedFrames.has(s.frame)).map(s => s.gpuMs)),
    settledAfterReleaseMs: round(settled?.end - release[1]),
    commitToSubmitMs: round(samples.find(s => s.kind === 'present-submit' && s.revision === commit.revision).end - release[1]),
    medianEnqueueMs: median(of('edit-enqueue').map(s => s.ms)),
    medianAdmissionToPublishMs: median(submitted.map(s => s.admissionToPublishMs).filter(v => v >= 0)),
    medianPublishToSubmitMs: median(submitted.map(s => s.publishToSubmitMs).filter(v => v >= 0)),
    planningDeadlineHits: of('stream').filter(s => s.planDeadlineReached).length,
    workerSubmissions: of('edit-worker-submit').length,
    backpressure: of('frame-backpressure').length,
    frameCallbackP95Ms: p95(of('frame').map(s => s.ms)),
    frameGapP95Ms: p95(gaps(presents.map(s => s.end))),
    longTasks: tasks?.length ?? null,
    longestTaskMs: tasks ? round(Math.max(0, ...tasks.map(t => t.duration))) : null,
  };
}

if (args.read) {
  console.log(JSON.stringify(summarize(JSON.parse(readFileSync(args.read, 'utf8')))));
  process.exit(0);
}

function number(name, fallback, min, max = Number.MAX_SAFE_INTEGER) {
  const n = Number(args[name] ?? fallback);
  assert(Number.isSafeInteger(n) && n >= min && n <= max, `Invalid --${name}: ${args[name]}`);
  return n;
}

const port = number('port', 9222, 1, 65535);
const width = number('width', 1280, 1);
const height = number('height', 720, 1);
const size = number('size', 30, 5, 80);
const strength = number('strength', 100, 10, 100);
const pullPercent = number('pull-percent', 75, 1);
const moveCount = number('moves', 120, 2);
const moveMs = number('move-ms', 17, 1);
const prior = number('prior', 0, 0);
const pressMs = number('press-ms', 100, 0);
const hoverMs = number('hover-ms', 0, 0);
const symmetry = (args.symmetry ?? '').toUpperCase();
assert(/^[XYZ]*$/.test(symmetry) && new Set(symmetry).size === symmetry.length, 'Invalid symmetry axes');
const url = new URL(args.url ?? 'http://127.0.0.1:8080/');
url.searchParams.set('perf', '1');
if (args.scene || (!url.searchParams.has('scene') && !url.searchParams.has('model'))) {
  url.searchParams.set('scene', args.scene ?? 'example:sculpt_snow_cone');
}

async function connect() {
  const response = await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: 'PUT' });
  assert(response.ok, `Chrome DevTools returned ${response.status}`);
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
  socket.addEventListener('close', () => {
    for (const { reject } of pending.values()) reject(new Error('DevTools connection closed'));
    pending.clear();
  });
  socket.addEventListener('message', event => {
    const message = JSON.parse(event.data);
    if (pending.has(message.id)) {
      const { resolve, reject } = pending.get(message.id);
      pending.delete(message.id);
      if (message.error) reject(new Error(message.error.message));
      else resolve(message.result);
    } else if (message.method === 'Runtime.consoleAPICalled') {
      const text = message.params.args.map(arg => arg.value ?? arg.description ?? '').join(' ');
      consoleLines.push(`${message.params.type}: ${text}`);
    } else if (message.method === 'Runtime.exceptionThrown') {
      const detail = message.params.exceptionDetails;
      exceptions.push(detail.exception?.description ?? detail.text);
    }
  });
  const send = (method, params = {}) => new Promise((resolve, reject) => {
    const id = nextId++;
    pending.set(id, { resolve, reject });
    socket.send(JSON.stringify({ id, method, params }));
  });
  return { socket, send, consoleLines, exceptions };
}

const { socket, send, consoleLines, exceptions } = await connect();
async function evaluate(expression) {
  const { result, exceptionDetails } = await send('Runtime.evaluate', {
    expression, returnByValue: true, awaitPromise: true,
  });
  if (exceptionDetails) throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.text);
  return result.value;
}

async function waitFor(expression, timeout, description) {
  const deadline = Date.now() + timeout;
  do {
    if (await evaluate(expression)) return;
    if (exceptions.length) throw new Error(exceptions.join('\n'));
    await sleep(50);
  } while (Date.now() < deadline);
  throw new Error(`Timed out waiting for ${description}: ${consoleLines.slice(-4).join(' | ')}`);
}

const mouse = (type, x, y, held = false) => send('Input.dispatchMouseEvent', {
  type, x, y, button: type === 'mouseMoved' && !held ? 'none' : 'left',
  buttons: held ? 1 : 0, clickCount: type === 'mouseMoved' ? 0 : 1,
});

// The HUD stroke count includes an active drag. Require a revision enqueued
// after the release handler so a submitted preview cannot satisfy this check.
const strokeSubmitted = count => `window.__sdfStrokes === ${count} && (() => {
  const samples = window.__sdfPerf.snapshot();
  const last = samples.find(s => s.kind === 'edit-enqueue' && s.accepted && s.start >= window.grabRelease);
  return last && samples.some(s => s.kind === 'present-submit' && s.revision === last.revision);
})()`;

try {
  await send('Page.enable');
  await send('Runtime.enable');
  await send('Emulation.setDeviceMetricsOverride', {
    width, height, deviceScaleFactor: 1, mobile: false,
  });
  if (args['gpu-done']) {
    // Sample the queue synchronously at the viewer's present-submit marker.
    // Awaiting it in the frame loop would serialize the workload. The callback
    // includes JS scheduling delay and is not a display timestamp.
    await send('Page.addScriptToEvaluateOnNewDocument', { source: `
      (() => {
        let queue;
        const submit = GPUQueue.prototype.submit;
        GPUQueue.prototype.submit = function(...args) {
          queue = this;
          return submit.apply(this, args);
        };
        const measure = performance.measure.bind(performance);
        window.gpuDone = [];
        performance.measure = function(...args) {
          if (args[0] === 'sdf.present-submit' && queue) {
            const end = args[1].end;
            queue.onSubmittedWorkDone().then(() => window.gpuDone.push([end, performance.now()]));
          }
          return measure(...args);
        };
      })();
    ` });
  }
  const navigation = await send('Page.navigate', { url: url.href });
  assert(!navigation.errorText, navigation.errorText);
  await waitFor('window.__sdfReady === true', 120000, 'viewer startup');
  await evaluate('if (!document.getElementById("start").hidden) document.getElementById("start").click()');
  await waitFor('!document.getElementById("sculpt-ui").hidden && window.__sdfFrames > 2',
    30000, 'sculpt workspace');
  await sleep(900);
  if (args['wait-for-refinement']) {
    await waitFor(`(() => {
      const step = __sdfPerf.snapshot().findLast(s => s.kind === 'stream');
      return !step?.cameraPending && !step?.pending && !step?.queuedRevisions;
    })()`, 30000, 'initial fine-region refill');
  }
  await evaluate('document.getElementById("sculpt-grab").click()');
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
      await evaluate('document.getElementById("sculpt-symmetry").click()');
    }
    await waitFor('document.getElementById("sculpt-symmetry").getAttribute("aria-pressed") === "true"', 2000, 'symmetry enabled');
  }
  for (const [id, value] of [['size', size], ['strength', strength]]) {
    await evaluate(`(() => {
      const e = document.getElementById('sculpt-${id}');
      e.value = '${value}';
      e.dispatchEvent(new Event('input', { bubbles: true }));
      e.dispatchEvent(new Event('change', { bubbles: true }));
    })()`);
  }
  await sleep(250);
  assert(await evaluate('document.getElementById("sculpt-grab").getAttribute("aria-pressed") === "true"'),
    'Grab did not activate');
  await evaluate(`document.addEventListener('pointerup', () => {
    window.grabRelease = performance.now();
  }, { capture: true })`);
  const x = width / 2, y = height / 2;
  for (let n = 0; n < prior; n++) {
    await mouse('mouseMoved', x, y);
    await mouse('mousePressed', x, y, true);
    const dx = n % 2 === 0 ? 10 : -10;
    await mouse('mouseMoved', x + dx, y, true);
    await mouse('mouseReleased', x + dx, y);
    await waitFor(strokeSubmitted(n + 1), 8000, `prior Grab ${n + 1}`);
    await sleep(600);
  }

  const beforeHover = hoverMs ? await evaluate(`(() => {
    const fine = __sdfPerf.snapshot().findLast(s => s.kind === 'stream')?.fineBricks;
    __sdfPerf.clear();
    return fine;
  })()`) : null;
  await mouse('mouseMoved', x, y);
  if (hoverMs) await sleep(hoverMs);
  const hoverSamples = hoverMs ? await evaluate('__sdfPerf.snapshot()') : [];
  await evaluate(`(() => {
    window.__sdfPerf.clear();
    window.times = [];
    for (const kind of ['pointerdown', 'pointermove', 'pointerup']) {
      document.addEventListener(kind, e => {
        times.push([kind, e.timeStamp, performance.now(), e.clientX, e.clientY]);
      }, { capture: true });
    }
    window.longTasks = null;
    if (PerformanceObserver.supportedEntryTypes.includes('longtask')) {
      window.longTasks = [];
      window.taskObserver = new PerformanceObserver(list => {
        for (const t of list.getEntries()) longTasks.push({ start: t.startTime, duration: t.duration });
      });
      taskObserver.observe({ type: 'longtask' });
    }
  })()`);
  let r;
  if (pressMs === 0) {
    await waitFor("parseFloat(document.getElementById('brush-cursor').style.width) > 0", 2000, 'hover radius');
    r = await evaluate("parseFloat(document.getElementById('brush-cursor').style.width) / 2");
  }
  await mouse('mousePressed', x, y, true);
  if (pressMs > 0) {
    await sleep(pressMs);
    r = await evaluate("parseFloat(document.getElementById('brush-cursor').style.width) / 2");
  }
  assert(r > 0, 'Missing brush radius');
  const start = performance.now();
  let px, py;
  for (let i = 1; i <= moveCount; i++) {
    await sleep(Math.max(0, start + i * moveMs - performance.now()));
    const t = i / moveCount;
    const theta = 1.5 * Math.PI * t;
    const rr = pullPercent / 100 * r * Math.min(1, t * 5);
    px = x + rr * Math.cos(theta);
    py = y + rr * Math.sin(theta);
    await mouse('mouseMoved', px, py, true);
  }
  await mouse('mouseReleased', px, py);
  await sleep(950);
  await waitFor(strokeSubmitted(prior + 1), 8000, 'committed Grab');
  await waitFor(`(() => {
    const samples = window.__sdfPerf.snapshot();
    const commit = samples.find(s => s.kind === 'edit-enqueue' && s.accepted && s.start >= window.grabRelease);
    const stream = samples.filter(s => s.kind === 'stream').at(-1);
    return commit && stream?.revision === commit.revision && !stream.pending &&
      !stream.queuedRevisions && !stream.cameraPending && !stream.detailRemaining &&
      samples.some(s => s.kind === 'present-submit' && s.revision === commit.revision && !s.previewId);
  })()`, 20000, 'committed fine-region refill');
  const data = await evaluate(`({
    times, longTasks, gpuDone: window.gpuDone, samples: window.__sdfPerf.snapshot(),
    status: {
      strokes: window.__sdfStrokes, edits: window.__sdfEdits, error: window.__sdfError ?? null,
      status: document.getElementById('hud-status')?.innerText,
    },
    radius: document.getElementById('sculpt-m-size-label').textContent, scene: window.__sdfScene,
  })`);
  if (args['gpu-done']) assert(Array.isArray(data.gpuDone), 'GPU completion probe did not start');
  const trace = {
    ...data, url: url.href, exceptions, consoleLines, r, prior, beforeHover, hoverSamples,
    previewMode: url.searchParams.get('sculpt_preview') === 'adaptive' ? 'adaptive' : 'volume',
    workload: { width, height, size, strength, pullPercent, moveCount, moveMs, pressMs, hoverMs, symmetry },
  };
  if (args.out) writeFileSync(args.out, JSON.stringify(trace));
  console.log(JSON.stringify(summarize(trace)));
} finally {
  try { await send('Page.close'); } catch { /* Tab already closed. */ }
  socket.close();
}
