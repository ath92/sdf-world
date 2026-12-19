#!/usr/bin/env node
// Headless-browser Grab deformation benchmark.
//
// Loads a sculpt scene with many primitives in a real browser (Chrome via
// DevTools protocol), then programmatically performs a sequence of Grab
// drag operations — the same pointer gestures a user would make — and
// measures the full deformation pipeline: input → enqueue → stream planning →
// corpus repack → GPU bake → publish → submit.
//
// Usage:
//   scripts/build_web.sh --serve          # terminal 1: build + serve on :8080
//   chrome --remote-debugging-port=9222   # terminal 2: Chrome with CDP
//   node scripts/sculpt_grab_bench.mjs \
//     --url 'http://127.0.0.1:8080/?scene=example:sculpt_snow_cone&perf=1&perf_gpu=1' \
//     --grabs 6 --size 30 --out /tmp/grab_bench.json
//
// Options:
//   --url       Viewer URL (must include perf=1; perf_gpu=1 adds GPU timings)
//   --grabs     Number of grab drags to perform (default 6)
//   --size      Brush size slider value 1-100 (default 30)
//   --strength  Deformation strength 0-100 (default 100)
//   --drag-px   Drag distance in pixels per grab (default 60)
//   --moves     Pointer moves per drag (default 8)
//   --move-ms   Delay between pointer moves in ms (default 30)
//   --scene     Shorthand: override ?scene= in the URL
//   --out       Write full perf samples + summary to this JSON path
//   --out-image Save a screenshot prefix (one PNG per grab)
//   --port      CDP port (default 9222)
//   --width     Viewport width  (default 1280)
//   --height    Viewport height (default 720)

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
const baseUrl = args.get('url') ?? 'http://127.0.0.1:8080/';
const width = Number(args.get('width') ?? 1280);
const height = Number(args.get('height') ?? 720);
const grabCount = Number(args.get('grabs') ?? 6);
const brushSize = Number(args.get('size') ?? 30);
const strength = Number(args.get('strength') ?? 100);
const dragPx = Number(args.get('drag-px') ?? 60);
const moveCount = Number(args.get('moves') ?? 8);
const moveMs = Number(args.get('move-ms') ?? 30);
const outPath = args.get('out');
const imagePrefix = args.get('out-image');

function buildUrl() {
  const url = new URL(baseUrl);
  url.searchParams.set('perf', '1');
  if (args.has('scene')) url.searchParams.set('scene', args.get('scene'));
  if (!url.searchParams.has('scene')) {
    url.searchParams.set('scene', 'example:sculpt_snow_cone');
  }
  return url.href;
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const finite = (values) => values.filter(Number.isFinite).sort((a, b) => a - b);
const median = (values) => {
  const s = finite(values);
  if (!s.length) return null;
  const mid = s.length >> 1;
  return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
};
const p95 = (values) => {
  const s = finite(values);
  if (!s.length) return null;
  return s[Math.ceil(s.length * 0.95) - 1];
};
const round = (v, d = 2) =>
  v === null || v === undefined ? null : +Number(v).toFixed(d);

async function connect() {
  const response = await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, {
    method: 'PUT',
  });
  if (!response.ok) throw new Error(`DevTools target: ${response.status}`);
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

const url = buildUrl();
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

const waitFor = async (expression, timeout = 30000) => {
  const end = Date.now() + timeout;
  while (Date.now() < end) {
    if (await evaluate(expression)) return true;
    await sleep(50);
  }
  return false;
};

const button = (id) => evaluate(`document.getElementById('sculpt-${id}').click()`);
const setSlider = (id, value) =>
  evaluate(`(() => {
    const e = document.getElementById('sculpt-${id}');
    e.value = '${value}';
    e.dispatchEvent(new Event('input', { bubbles: true }));
    e.dispatchEvent(new Event('change', { bubbles: true }));
  })()`);

const idleExpr = `(() => {
  const s = window.__sdfPerf.snapshot();
  const stream = s.filter(x => x.kind === 'stream').at(-1);
  return !!stream && stream.queuedRevisions === 0 && stream.pending === 0;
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
    width, height, deviceScaleFactor: 1, mobile: false,
  });
  await send('Page.navigate', { url });

  if (!(await waitFor('window.__sdfReady === true', 120000))) {
    throw new Error('viewer did not become ready');
  }
  if (await evaluate('!document.getElementById("start").hidden')) {
    await evaluate('document.getElementById("start").click()');
  }
  if (!(await waitFor('!document.getElementById("sculpt-ui").hidden && window.__sdfFrames > 2'))) {
    throw new Error('sculpt workspace did not open');
  }

  // Let the initial scene fully stream in before measuring.
  await waitFor(idleExpr, 60000);
  await sleep(500);

  const sceneName = await evaluate('window.__sdfScene ?? "unknown"');
  const initialEdits = await evaluate('window.__sdfEdits');
  console.error(`scene: ${sceneName}, initial edits: ${initialEdits}`);

  // Select the Grab tool and configure the brush.
  await button('grab');
  assert(await waitFor(
    "document.getElementById('sculpt-grab').getAttribute('aria-pressed') === 'true'",
  ), 'grab tool did not activate');
  await setSlider('size', brushSize);
  await setSlider('strength', strength);
  await sleep(150);

  const brushRadius = await evaluate(
    "document.getElementById('sculpt-size-value')?.textContent ?? '?'",
  );
  console.error(`brush: ${brushRadius}, strength: ${strength}%`);

  // Install a long-task observer to catch main-thread jank during gestures.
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

  const grabs = [];
  const cx = Math.round(width / 2);
  const cy = Math.round(height / 2);

  for (let g = 0; g < grabCount; g++) {
    // Alternate drag direction and offset the start point so each grab
    // hits a different part of the model.
    const dir = g % 2 === 0 ? 1 : -1;
    const offsetX = ((g % 3) - 1) * 80;
    const offsetY = ((Math.floor(g / 3) % 3) - 1) * 60;
    const startX = cx + offsetX;
    const startY = cy + offsetY;
    const endX = startX + dir * dragPx;
    const endY = startY + dir * Math.round(dragPx * 0.3);

    await evaluate('window.__sdfPerf.clear(); window.__benchLongTasks = []');

    // Drive the entire gesture inside the page so DevTools round-trip
    // latency doesn't distort inter-move timing.
    const gesture = await evaluate(`(async (x0, y0, x1, y1, moves, moveMs) => {
      const canvas = document.getElementById('view');
      const pause = ms => new Promise(r => setTimeout(r, ms));
      const pointer = (kind, clientX, clientY, buttons) =>
        canvas.dispatchEvent(new PointerEvent(kind, {
          pointerId: 0x5df, pointerType: 'mouse', isPrimary: true,
          button: 0, clientX, clientY, buttons, bubbles: true, cancelable: true,
        }));
      const releaseAt = performance.now();
      window.__lastGrabRelease = releaseAt;
      pointer('pointerdown', x0, y0, 1);
      const downAt = performance.now();
      for (let i = 1; i <= moves; i++) {
        const t = i / moves;
        pointer('pointermove', x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, 1);
        await pause(moveMs);
      }
      pointer('pointerup', x1, y1, 0);
      const upAt = performance.now();
      return { downAt, upAt, releaseAt, moves };
    })(${startX}, ${startY}, ${endX}, ${endY}, ${moveCount}, ${moveMs})`);

    const expectedStrokes = initialEdits + g + 1;
    const settled = await waitFor(
      `window.__sdfStrokes === ${expectedStrokes} &&
       window.__sdfPerf.snapshot().some(s => s.kind === 'edit-to-submit') &&
       ${idleExpr}`,
      30000,
    );
    if (!settled) {
      throw new Error(`grab ${g + 1} did not settle: ${JSON.stringify(await evaluate(status))}`);
    }
    await sleep(100);

    const samples = await evaluate('window.__sdfPerf.snapshot()');
    const longTasks = await evaluate('window.__benchLongTasks');

    // Extract per-grab metrics from the perf samples.
    const editSubmits = samples.filter((s) => s.kind === 'edit-to-submit');
    const enqueues = samples.filter((s) => s.kind === 'edit-enqueue' && s.accepted);
    const streams = samples.filter((s) => s.kind === 'stream');
    const editStreams = streams.filter((s) => s.activeEdit >= 0 || s.publishedEdit);
    const frames = samples.filter((s) => s.kind === 'frame');
    const gpuBakes = samples.filter((s) => s.kind === 'gpu-stream-bake');
    const presents = samples.filter((s) => s.kind === 'present-submit');

    const frameGaps = frames.slice(1).map((s, i) => s.start - frames[i].start);
    const presentGaps = presents.slice(1).map((s, i) => s.start - presents[i].start);

    const totalBaked = editStreams.reduce((sum, s) => sum + (s.baked ?? 0), 0);
    const totalPlanMs = streams.reduce((sum, s) => sum + (s.planMs ?? 0), 0);
    const totalCorpusMs = streams.reduce((sum, s) => sum + (s.corpusMs ?? 0), 0);
    const totalBakeSubmitMs = streams.reduce((sum, s) => sum + (s.bakeSubmitMs ?? 0), 0);
    const totalPublishMs = streams.reduce((sum, s) => sum + (s.publishMs ?? 0), 0);
    const maxPending = Math.max(0, ...streams.map((s) => s.pending ?? 0));
    const maxQueued = Math.max(0, ...streams.map((s) => s.queuedRevisions ?? 0));
    const totalUploadBytes = streams.reduce((sum, s) => sum + (s.publishedUploadBytes ?? 0), 0);

    grabs.push({
      index: g + 1,
      startX, startY, endX, endY,
      gestureMs: round(gesture.upAt - gesture.downAt),
      previewsQueued: enqueues.length,
      editToSubmitMs: editSubmits.map((s) => round(s.ms)),
      queueToAdmissionMs: editSubmits.map((s) => round(s.queueToAdmissionMs)),
      admissionToPublishMs: editSubmits.map((s) => round(s.admissionToPublishMs)),
      publishToSubmitMs: editSubmits.map((s) => round(s.publishToSubmitMs)),
      releaseToSubmitMs: editSubmits.length
        ? round(Math.max(...editSubmits.map((s) => s.end)) - gesture.releaseAt)
        : null,
      streamSteps: streams.length,
      editStreamSteps: editStreams.length,
      bricksBaked: totalBaked,
      planMs: round(totalPlanMs),
      corpusMs: round(totalCorpusMs),
      bakeSubmitMs: round(totalBakeSubmitMs),
      publishMs: round(totalPublishMs),
      maxPending,
      maxQueued,
      uploadBytes: totalUploadBytes,
      gpuBakeCount: gpuBakes.length,
      gpuBakeMsP50: round(median(gpuBakes.map((s) => s.gpuMs))),
      gpuBakeMsP95: round(p95(gpuBakes.map((s) => s.gpuMs))),
      gpuBakeMsMax: round(Math.max(0, ...gpuBakes.map((s) => s.gpuMs ?? 0))),
      frameCount: frames.length,
      frameGapP50: round(median(frameGaps)),
      frameGapP95: round(p95(frameGaps)),
      frameGapMax: round(Math.max(0, ...frameGaps)),
      presentGapP95: round(p95(presentGaps)),
      longTasks: longTasks.length,
      longTaskMsMax: round(Math.max(0, ...longTasks.map((t) => t.duration))),
      longTaskMsTotal: round(longTasks.reduce((sum, t) => sum + t.duration, 0)),
    });

    console.error(
      `grab ${g + 1}/${grabCount}: ` +
      `${enqueues.length} previews, ${totalBaked} bricks baked, ` +
      `plan ${round(totalPlanMs)}ms, corpus ${round(totalCorpusMs)}ms, ` +
      `release→submit ${grabs[g].releaseToSubmitMs}ms, ` +
      `frame gap p95 ${grabs[g].frameGapP95}ms`,
    );

    if (imagePrefix) {
      const { data } = await send('Page.captureScreenshot', { format: 'png' });
      writeFileSync(
        imagePrefix.replace(/(\.png)?$/i, `-grab${g + 1}.png`),
        Buffer.from(data, 'base64'),
      );
    }
  }

  // Summary across all grabs.
  const summary = {
    scene: sceneName,
    url,
    grabCount,
    brushSize,
    brushRadius,
    strength,
    dragPx,
    moveCount,
    moveMs,
    viewport: { width, height },
    totals: {
      previewsQueued: grabs.reduce((s, g) => s + g.previewsQueued, 0),
      bricksBaked: grabs.reduce((s, g) => s + g.bricksBaked, 0),
      uploadBytes: grabs.reduce((s, g) => s + g.uploadBytes, 0),
      longTasks: grabs.reduce((s, g) => s + g.longTasks, 0),
    },
    medians: {
      releaseToSubmitMs: round(median(grabs.map((g) => g.releaseToSubmitMs))),
      planMs: round(median(grabs.map((g) => g.planMs))),
      corpusMs: round(median(grabs.map((g) => g.corpusMs))),
      bakeSubmitMs: round(median(grabs.map((g) => g.bakeSubmitMs))),
      publishMs: round(median(grabs.map((g) => g.publishMs))),
      bricksBakedPerGrab: round(median(grabs.map((g) => g.bricksBaked))),
      frameGapP95: round(median(grabs.map((g) => g.frameGapP95))),
      gpuBakeMsP50: round(median(grabs.map((g) => g.gpuBakeMsP50))),
      gpuBakeMsP95: round(median(grabs.map((g) => g.gpuBakeMsP95))),
    },
    maxes: {
      releaseToSubmitMs: round(Math.max(...grabs.map((g) => g.releaseToSubmitMs ?? 0))),
      frameGapMax: round(Math.max(...grabs.map((g) => g.frameGapMax ?? 0))),
      longTaskMsMax: round(Math.max(...grabs.map((g) => g.longTaskMsMax ?? 0))),
      maxPending: Math.max(...grabs.map((g) => g.maxPending)),
      maxQueued: Math.max(...grabs.map((g) => g.maxQueued)),
    },
  };

  const finalStatus = await evaluate(status);
  if (finalStatus.error) throw new Error(`viewer error: ${finalStatus.error}`);
  const relevantErrors = consoleLines.filter((line) =>
    /validation error|uncaptured error|GPUDevice|^error:/i.test(line),
  );
  if (relevantErrors.length) {
    throw new Error(`browser errors: ${relevantErrors.join(' | ')}`);
  }
  if (exceptions.length) {
    throw new Error(`exceptions: ${exceptions.join(' | ')}`);
  }

  const report = { summary, grabs, finalStatus, exceptions, consoleErrors: relevantErrors };
  if (outPath) writeFileSync(outPath, JSON.stringify(report, null, 2));
  console.log(JSON.stringify(report, null, 2));
} finally {
  try { await send('Page.close'); } catch { /* already gone */ }
  socket.close();
}

function assert(condition, message) {
  if (!condition) throw new Error(`assertion failed: ${message}`);
}
