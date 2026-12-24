import { writeFileSync } from 'node:fs';
import assert from 'node:assert/strict';

export async function shapeStudioSmoke({ send, waitFor, width, height, out, args, exceptions, consoleLines }) {
  const evaluate = async expression => {
    const { result, exceptionDetails } = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    if (exceptionDetails) throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.text);
    return result.value;
  };
  const wait = async expression => {
    if (!await waitFor(expression, 45000)) {
      throw new Error(JSON.stringify({ expression, exceptions, consoleLines: consoleLines.slice(-8),
        state: await evaluate('[location.href,document.querySelector("#shape-status")?.textContent, document.querySelector("#prompt-text")?.textContent,window.__sdfError]') }));
    }
  };
  const capture = async suffix => {
    const { data } = await send('Page.captureScreenshot', { format: 'png' });
    writeFileSync(out.replace(/\.png$/, '') + suffix + '.png', Buffer.from(data, 'base64'));
  };
  const click = selector => evaluate('document.querySelector(' + JSON.stringify(selector) + ').click()');
  const example = args.get('shape-studio');
  assert(['elephant', 'rover', 'microphone', 'blends'].includes(example));
  const project = 'new URL(location.href).searchParams.get("project")';
  await wait('!!window.sdfShapes && (document.querySelector("#project-start").open || window.__sdfReady)');
  if (!await evaluate('document.querySelector("#shape-studio").open')) {
    await click(await evaluate('document.querySelector("#project-start").open') ?
      '#project-start [data-project="shapes"]' : '#project-menu [data-project="shapes"]');
    await evaluate(`(() => {const e=document.getElementById('shape-example'); e.value='${example}'; e.dispatchEvent(new Event('change'));})()`);
  }
  assert.equal(await evaluate('document.querySelector("#shape-example").value'), example);
  await wait('!document.querySelector("#shape-create").disabled && document.querySelector("#shape-studio").open');
  await capture('-studio');
  assert(await evaluate('document.querySelector("#shape-studio").scrollWidth <= document.querySelector("#shape-studio").clientWidth'));
  const fit = await evaluate(`(async () => {
    const api = window.sdfShapes;
    const target = {version:1, parts:[{id:'ball',shape:'sphere',radius:2}]};
    const probe = await api.probe(target, 'front', 0.5, 0.5);
    if(probe.contributions[0][0] !== 'ball' || Math.abs(probe.position[2]-2) > 0.001) throw Error('Surface probe failed');
    const layout = await api.layout(target);
    if(layout.values[layout.names.indexOf('ball.radius')] !== 2) throw Error('Layout mismatch');
    const seed = await api.patch(target, {'ball.radius':1});
    const pixels = await api.render(target, {mode:'mask',size:48,span:6});
    const hit = Uint8Array.from({length:48*48}, (_,i) => +(pixels[4*i] > 127));
    const result = await api.fit(seed, {masks:[{view:'front',size:48,hit}], span:6, variables:[{path:'ball.radius',min:0.5,max:2.5}]});
    return [result.before, result.after, ...await api.sample(result.model,[[0,0,0],[2,0,0]])];
  })()`);
  assert(fit[0] < 0.3 && fit[1] === 1 && fit[2] === -2 && fit[3] === 0);
  await click('#shape-create');
  await wait(`!!${project} && !document.querySelector('dialog[open]') && window.__sdfFrames > 5`);
  const original = await evaluate(project);
  const source = await evaluate('sdfShapes.current()');
  assert(example === 'blends' ? source.parts.length === 3 : source.parts.length > 5);
  await new Promise(resolve => setTimeout(resolve, 750));
  await capture('');
  assert(await evaluate('!!document.querySelector("#sculpt-ui[data-modeling]")'));
  if (args.has('brush-drag-bench')) {
    assert(example === 'elephant' && !args.has('touch') && await evaluate('!!window.__sdfPerf'),
      'Use --brush-drag-bench with desktop elephant and perf=1');
    await wait('!document.querySelector("#sculpt-lod-stats").innerText.includes("refining")');
    const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
    const mouse = (type, x, y) => send('Input.dispatchMouseEvent', {
      type, x, y, button:'left', buttons:type === 'mouseReleased' ? 0 : 1, clickCount:1,
    });
    const results = [];
    // Cross the old 128-dab boundary, then measure the same history
    // again after a cheek Grab. A Grab counts as an edit, not a sphere dab.
    const rows = 10;
    for (let row = 0; row <= rows + 1; row++) {
      const grabbed = row > rows;
      if (grabbed) {
        const before = await evaluate('__sdfStrokes');
        assert(before > 128, 'Expected a long brush history before Grab');
        await click('#mode-sculpt');
        await click('#sculpt-grab');
        await pause(250);
        await mouse('mousePressed', width/2 - 46, height/2 - 26);
        await mouse('mouseMoved', width/2 - 22, height/2 - 19);
        await mouse('mouseReleased', width/2 - 22, height/2 - 19);
        await wait(`__sdfStrokes === ${before + 1}`);
      } else if (row) {
        await click('#mode-sculpt');
        await click(row % 2 ? '#sculpt-add' : '#sculpt-subtract');
        await pause(250);
        const x = width/2, y = height/2 - 38 + (row - 1) % 5 * 12;
        const sign = row % 2 ? 1 : -1;
        await mouse('mousePressed', x - 62*sign, y);
        for (let i=1; i<=60; i++) {
          await mouse('mouseMoved', x + sign*(2*i-62), y);
          await pause(16);
        }
        await mouse('mouseReleased', x + 58*sign, y);
        await pause(500);
        if ([2,4,8,9].includes(row)) continue;
      }
      await evaluate('__sdfPerf.clear()');
      if (!row) {
        await click('#part-path');
        await click('[data-part="head"]');
        await click('#part-path');
      } else {
        await click('#mode-model');
      }
      await wait('__sdfPerf.snapshot().some(s => s.kind === "selection-bake" && s.ready)');
      const [x,y] = await evaluate(`(() => {
        const r = document.querySelector('[data-handle="0"] circle:last-child').getBoundingClientRect();
        return [r.x+r.width/2,r.y+r.height/2];
      })()`);
      await mouse('mousePressed', x, y);
      const start = performance.now();
      for (let i=1; i<=112 && performance.now()-start < 2500; i++) {
        await mouse('mouseMoved', x + Math.sin(i/23)*28, y);
        await pause(16);
      }
      await pause(475);
      const result = await evaluate(`(() => {
        const events = __sdfPerf.snapshot();
        const poses = events.filter(s => s.kind === 'model-preview');
        const frames = new Set(poses.map(s => s.frame));
        const times = events.filter(s => s.kind === 'present-submit' && frames.has(s.frame)).map(s => s.end);
        const plan = events.find(s => s.kind === 'selection-plan' && s.accepted);
        return { dabs:__sdfStrokes - ${Number(grabbed)}, grabbed:${grabbed},
          preparationMs:Math.round(plan.ms), bytes:plan.bytes,
          cached:poses.filter(s => s.cached).length, samples:poses.length,
          updatesPerSecond:Math.round(10000*(times.length-1)/(times.at(-1)-times[0]))/10,
          traceHeights:[...new Set(events.filter(s => s.traceHeight).map(s => s.traceHeight))] };
      })()`);
      results.push(result);
      await send('Input.dispatchKeyEvent', {type:'keyDown', key:'Escape', code:'Escape'});
      await mouse('mouseReleased', x, y);
      assert.deepEqual(await evaluate('sdfShapes.current()'), source);
      assert(result.samples > 0 && result.cached === result.samples, JSON.stringify(result));
    }
    console.log(JSON.stringify({example, width, height, results}));
    assert(results.at(-1).grabbed && results.at(-1).dabs === results.at(-2).dabs);
    assert(!exceptions.length);
    return;
  }
  const cachedDrag = async (stamp, label, commit = false) => {
    await wait(`__sdfPerf.snapshot().some(s => s.kind === 'selection-bake' && s.ready && s.start >= ${stamp})`);
    const [x,y] = await evaluate(`(() => {
      const r = document.querySelector('[data-handle="1"] circle:last-child').getBoundingClientRect();
      return [r.x+r.width/2,r.y+r.height/2];
    })()`);
    const mouse = (type, dy) => send('Input.dispatchMouseEvent', {
      type, x, y:y+dy, button:'left', buttons:type === 'mouseReleased' ? 0 : 1, clickCount:1,
    });
    const start = await evaluate('performance.now()');
    await mouse('mousePressed', 0);
    // Cross the starting position so the old footprint is exposed on both sides.
    for (const dy of [-35, 18]) {
      const moved = await evaluate('performance.now()');
      await mouse('mouseMoved', dy);
      await wait(`__sdfPerf.snapshot().some(s => s.kind === 'model-preview' && s.cached && s.start >= ${moved})`);
    }
    assert(!await evaluate(`__sdfPerf.snapshot().some(s => s.kind === 'selection-bake' && s.start >= ${start})`));
    assert.deepEqual(await evaluate('sdfShapes.current()'), source);
    await capture('-live-' + label);
    if (!commit) await send('Input.dispatchKeyEvent', {type:'keyDown', key:'Escape', code:'Escape'});
    await mouse('mouseReleased', 18);
    if (commit) return;
    assert.deepEqual(await evaluate('sdfShapes.current()'), source);
  };
  if (['blends','elephant'].includes(example) && !args.has('touch') && await evaluate('!!window.__sdfPerf')) {
    if (example === 'elephant') {
      // Orbit during startup refill, then return to the original view for the gizmo checks.
      const orbit = (type, dx) => send('Input.dispatchMouseEvent', {
        type, x:width * 0.28 + dx, y:height / 2, button:'left', buttons:type === 'mouseReleased' ? 0 : 1, clickCount:1,
      });
      const start = await evaluate('performance.now()');
      await orbit('mousePressed', 0);
      for (let i = 1; i <= 36; i++) {
        await orbit('mouseMoved', 4 * Math.min(i, 36 - i));
        await new Promise(resolve => setTimeout(resolve, 16));
      }
      await orbit('mouseReleased', 0);
      const end = await evaluate('performance.now()');
      const moving = await evaluate(`(() => {
        const events = __sdfPerf.snapshot().filter(s => s.start >= ${start});
        const renders = events.filter(s => s.kind === 'render-submit' && s.navigating);
        // A bake before the first camera sample can share its frame number.
        const bakes = events.filter(s => s.kind === 'stream' && s.baked &&
          s.start >= renders[0]?.start && s.start <= renders.at(-1)?.end);
        return [renders.length, bakes.length];
      })()`);
      assert(moving[0] > 1, 'Expected camera updates during navigation');
      assert.equal(moving[1], 0, 'Model bakes competed with navigation');
      await wait(`__sdfPerf.snapshot().some(s => s.kind === 'stream' && s.start >= ${end})`);
      await wait(`__sdfPerf.snapshot().some(s => s.kind === 'render-submit' && !s.navigating && s.start >= ${end})`);
    }
    const paths = example === 'elephant' ? [
      ['foreleg'], ['hind_foot','hind_toe_middle'], ['head','ear','ear_cup'], ['head','trunk'], ['head'],
    ] : [
      ['smooth_union','join'], ['smooth_cut','scoop'], ['smooth_intersection','trim'],
    ];
    for (const path of paths) {
      const part = path.at(-1);
      await click('#part-path');
      for (const group of path.slice(0,-1)) await click(`[data-part="${group}"]`);
      const stamp = await evaluate('performance.now()');
      await click(`[data-part="${part}"]`);
      await click('#part-path');
      await cachedDrag(stamp, part);
    }
  }
  if (example === 'rover' && !args.has('touch') && await evaluate('!!window.__sdfPerf')) {
    const center = selector => evaluate(`(() => {
      const r = document.querySelector('${selector}').getBoundingClientRect();
      return [r.x+r.width/2, r.y+r.height/2];
    })()`);
    const mouse = (type, x, y) => send('Input.dispatchMouseEvent', {
      type, x, y, button:'left', buttons:type === 'mouseReleased' ? 0 : 1, clickCount:1,
    });
    await click('#part-path');
    await click('[data-part="eyes"]');
    await click('#part-path');
    const mirror = '.part-linked circle:last-child';
    const primary = '.part-guide > circle:last-child';
    const [left, y] = await center(mirror);
    const [right] = await center(primary);
    assert(left < right);
    await mouse('mousePressed', left, y);
    await mouse('mouseReleased', left, y);
    assert.match(await evaluate('document.querySelector("#part-path").textContent'), /Eyes/);
    assert(Math.abs((await center(primary))[0] - left) < 1);
    await wait(`__sdfPerf.snapshot().some(s => s.kind === 'selection-bake' && s.ready)`);
    const [x, h] = await center('[data-handle="0"] circle:last-child');
    assert(x < left);
    const stamp = await evaluate('performance.now()');
    await mouse('mousePressed', x, h);
    await mouse('mouseMoved', x - 16, h);
    await wait(`__sdfPerf.snapshot().some(s => s.kind === 'model-preview' && s.cached && s.start >= ${stamp})`);
    assert((await center(primary))[0] < left - 10);
    assert((await center(mirror))[0] > right + 10);
    await capture('-linked-eyes');
    await mouse('mouseReleased', x - 16, h);
    await wait('window.__sdfStrokes === 1');
    assert(await evaluate('sdfShapes.current().parts.find(p => p.id === "eyes").center[0] > 0'));
    await click('#sculpt-undo');
    await wait('window.__sdfStrokes === 0');
    assert.deepEqual(await evaluate('sdfShapes.current()'), source);
  }
  if (example === 'microphone') {
    // Exercise the real Wasm preview and history without spending Codex usage.
    await click('#part-path');
    await click('[data-part="gain_control"]');
    if (await evaluate('document.querySelector("#part-tree").hidden')) await click('#part-path');
    await click('[data-part="dial"]');
    assert.match(await evaluate('document.querySelector("#agent-target").textContent'), /Dial/);
    if (!args.has('touch') && await evaluate('!!window.__sdfPerf')) {
      if (!await evaluate('document.querySelector("#part-tree").hidden')) await click('#part-path');
      for (const [part, cancel] of [
        ['perforated_grille', true], ['front_and_back_even', true], ['metal_screen_trim', true],
        ['wrap_left_0_even', true], ['thumb_dish', false], ['gain_control', false],
        ['dial', true], ['dial', false],
      ]) {
        await click('#part-path');
        const selectedAt = await evaluate('performance.now()');
        await click(`[data-part="${part}"]`);
        await click('#part-path');
        const knob = part === 'gain_control';
        const repeatable = knob || part === 'thumb_dish';
        if (part === 'wrap_left_0_even') {
          assert.equal(await evaluate('document.querySelectorAll(".part-linked").length'), 1);
        }
        const handle = `[data-handle="${knob ? 1 : 0}"] circle:last-child`;
        // Start the grille drag immediately and hold still while it warms.
        // The knob should already be prepared when we move it up to the grille.
        if (repeatable) await wait(`__sdfPerf.snapshot().some(s => s.kind === 'selection-bake' && s.ready && s.start >= ${selectedAt})`);
        const [x,y] = await evaluate(`(() => {
          const r = document.querySelector('${handle}').getBoundingClientRect();
          return [r.x + r.width/2, r.y + r.height/2];
        })()`);
        const pointer = (type, moved) => send('Input.dispatchMouseEvent', {
          type, x:x + (moved && !knob ? 32 : 0), y:y - (moved && knob ? height * 0.22 : 0),
          button:'left', buttons:type === 'mouseReleased' ? 0 : 1, clickCount:1,
        });
        const start = await evaluate('performance.now()');
        await pointer('mousePressed', false);
        await pointer('mouseMoved', true);
        const sample = `__sdfPerf.snapshot().find(s => s.kind === 'model-preview' && s.start >= ${start} && s.cached === 1)`;
        await wait(`!!${sample}`);
        assert.equal((await evaluate(sample)).gridSide, 0);
        if (repeatable) assert(!await evaluate(`__sdfPerf.snapshot().some(s => s.kind === 'selection-bake' && s.start >= ${start})`));
        await capture(knob ? '-live-knob' : part === 'perforated_grille' ? '-live-grille' : '-live-' + part);
        assert.deepEqual(await evaluate('sdfShapes.current()'), source);
        if (cancel) await send('Input.dispatchKeyEvent', {type:'keyDown', key:'Escape', code:'Escape'});
        await pointer('mouseReleased', true);
        if (!cancel) {
          await wait('window.__sdfStrokes === 1');
          assert.notDeepEqual(await evaluate('sdfShapes.current()'), source);
          if (repeatable) {
            const released = await evaluate('sdfShapes.current()');
            // Repeat before the world catches up and after the cache swap.
            // Require the very first pointer sample to use the local bricks.
            const repeat = async () => {
              const [x,y] = await evaluate(`(() => {
                const r = document.querySelector('[data-handle="0"] circle:last-child').getBoundingClientRect();
                return [r.x + r.width/2, r.y + r.height/2];
              })()`);
              const stamp = await evaluate('performance.now()');
              const mouse = (type, dx) => send('Input.dispatchMouseEvent', {
                type, x:x+dx, y, button:'left', buttons:type === 'mouseReleased' ? 0 : 1, clickCount:1,
              });
              await mouse('mousePressed', 0);
              await mouse('mouseMoved', 27);
              const first = `__sdfPerf.snapshot().find(s => s.kind === 'model-preview' && s.start >= ${stamp})`;
              await wait(`!!${first}`);
              assert.equal((await evaluate(first)).cached, 1);
              await send('Input.dispatchKeyEvent', {type:'keyDown', key:'Escape', code:'Escape'});
              await mouse('mouseReleased', 27);
              assert.deepEqual(await evaluate('sdfShapes.current()'), released);
            };
            await repeat();
            await wait(`__sdfPerf.snapshot().some(s => s.kind === 'stream' && s.publishedEdit && s.start >= ${start})`);
            if (knob) {
              assert(await evaluate(`__sdfPerf.snapshot().some(s => s.kind === 'selection-handoff' && s.accepted && s.reused > 0 && s.start >= ${start})`));
            } else {
              // Rigid cutter moves can keep all three fields, even after publication.
              assert(!await evaluate(`__sdfPerf.snapshot().some(s => s.kind === 'selection-bake' && s.start >= ${start})`));
            }
            await repeat();
          }
          const undo = await evaluate('performance.now()');
          await click('#sculpt-undo');
          await wait('window.__sdfStrokes === 0');
          if (repeatable) await wait(`__sdfPerf.snapshot().some(s => s.kind === 'stream' && s.publishedEdit && s.start >= ${undo})`);
        }
        assert.deepEqual(await evaluate('sdfShapes.current()'), source);
      }
    }
    await evaluate(`(() => {
      const original = window.fetch;
      window.fetch = async (url, options) => {
        if (url !== '/api/propose') return original(url, options);
        const context = JSON.parse(options.body);
        if (context.selection !== 'dial') throw Error('Wrong selection');
        return Response.json({message:'Wider dial', edits:[
          {action:'set', id:'dial', value:JSON.stringify({radius:0.73})}
        ]});
      };
    })()`);
    const ask = async () => {
      await evaluate(`document.querySelector('#agent-input').value='Widen this';
        document.querySelector('#agent-form').requestSubmit()`);
      await wait('!document.querySelector("#agent-preview").hidden');
    };
    const radius = 'sdfShapes.current().parts.find(p=>p.id==="gain_control").parts.find(p=>p.id==="dial").radius';
    await ask();
    assert.equal(await evaluate(radius), 0.73);
    await click('[data-tool="Scale"]');
    await evaluate(`(() => {
      const field = document.querySelector('#part-values input');
      field.value = '1.1';
      field.dispatchEvent(new Event('change'));
    })()`);
    assert(Math.abs(await evaluate(radius) - 0.803) < 1e-8);
    await click('#agent-discard');
    assert.deepEqual(await evaluate('sdfShapes.current()'), source);
    await ask();
    await click('#agent-apply');
    await wait('window.__sdfStrokes === 1');
    const history = args.has('touch') ? '#sculpt-m-' : '#sculpt-';
    await click(history + 'undo');
    await wait('window.__sdfStrokes === 0');
    assert.deepEqual(await evaluate('sdfShapes.current()'), source);
    await click(history + 'redo');
    await wait('window.__sdfStrokes === 1');
    assert.equal(await evaluate(radius), 0.73);
    await click(history + 'undo');
    await wait('window.__sdfStrokes === 0');
  }
  await click('#mode-sculpt');
  assert(await evaluate('document.querySelector("#agent-input").getBoundingClientRect().width > 0'));
  const x = Math.round(width / 2), y = Math.round(height / 2);
  const stroke = async (tool, dx, drag = 0) => {
    await click((args.has('touch') ? '#sculpt-m-' : '#sculpt-') + tool);
    await new Promise(resolve => setTimeout(resolve, 100));
    if (args.has('touch')) {
      const finger = (type, x) => send('Input.dispatchTouchEvent', {type,touchPoints:type==='touchEnd'?[]:[{x,y,id:1}]});
      await finger('touchStart', x+dx);
      if (drag) await finger('touchMove', x+dx+drag);
      await finger('touchEnd', x+dx+drag);
    } else {
      const mouse = (type, x) => send('Input.dispatchMouseEvent', {type,x,y,button:'left',buttons:type==='mouseReleased'?0:1,clickCount:1});
      await mouse('mousePressed',x+dx);
      if (drag) await mouse('mouseMoved',x+dx+drag);
      await mouse('mouseReleased',x+dx+drag);
    }
  };
  await stroke('add',0);
  await wait('window.__sdfStrokes === 1');
  await stroke('subtract',-10);
  await wait('window.__sdfStrokes === 2');
  if (example === 'elephant' && !args.has('touch') && await evaluate('!!window.__sdfPerf')) {
    // Switching back reselects Head. Both dabs must survive a transform, and
    // undoing a brush edit must invalidate a plan even if the JSON is identical.
    const reselect = await evaluate('performance.now()');
    await click('#mode-model');
    await cachedDrag(reselect, 'head-with-dabs', true);
    await wait('window.__sdfStrokes === 3');
    assert.notDeepEqual(await evaluate('sdfShapes.current()'), source);
    // Change selection while only coarse bricks have published. The
    // displayed pose belongs to the revision, even after Foreleg is ready.
    const committed = `__sdfPerf.snapshot().some(s => s.start >= ${reselect} &&
      s.kind === 'stream' && s.publishedEdit && s.deferredEditCells > 0)`;
    await wait(committed);
    const selectPart = async id => {
      await click('#part-path');
      const start = await evaluate('performance.now()');
      await click(`[data-part="${id}"]`);
      await click('#part-path');
      await wait(`__sdfPerf.snapshot().some(s => s.kind === 'selection-bake' && s.ready && s.start >= ${start})`);
    };
    await selectPart('foreleg');
    const changed = await evaluate('performance.now()');
    await wait(`__sdfPerf.snapshot().some(s => s.traceHeight && s.start >= ${changed})`);
    const frame = await evaluate('__sdfPerf.snapshot().filter(s => s.traceHeight).at(-1)');
    assert(!frame.basePending && frame.refining && frame.activePose, JSON.stringify(frame));
    await selectPart('head');
    await click('#sculpt-undo');
    await wait('window.__sdfStrokes === 2');
    assert.deepEqual(await evaluate('sdfShapes.current()'), source);
    const undo = await evaluate('performance.now()');
    await click('#sculpt-undo');
    await wait('window.__sdfStrokes === 1');
    await cachedDrag(undo, 'head-with-add');
    const redo = await evaluate('performance.now()');
    await click('#sculpt-redo');
    await wait('window.__sdfStrokes === 2');
    await cachedDrag(redo, 'head-with-redone-cut');
    await click('#mode-sculpt');
  }
  await stroke('grab',0,12);
  await wait('window.__sdfStrokes === 3');
  if (example === 'elephant' && !args.has('touch') && await evaluate('!!window.__sdfPerf')) {
    // Switch before fine refill finishes. The previous Grab must not retire
    // the new pose, including when we select a part away from the stroke.
    const afterGrab = await evaluate('performance.now()');
    await click('#mode-model');
    await cachedDrag(afterGrab, 'head-after-grab');
    await click('#part-path');
    const switched = await evaluate('performance.now()');
    await click('[data-part="foreleg"]');
    await click('#part-path');
    await cachedDrag(switched, 'foreleg-after-grab');
    await click('#mode-sculpt');
  }
  await wait('!!new URL(location.href).searchParams.get("project")');
  await new Promise(resolve => setTimeout(resolve, 900));
  await evaluate(`(async () => {
    const { BrowserProjects, projectFile, readProject } = await import(new URL('./pkg/project_store.js', document.baseURI));
    const store = new BrowserProjects();
    for(let i=0;i<100;i++){
      const saved = await store.load(${project});
      if(saved.revision >= 2){
        const copy = await readProject(projectFile(saved));
        const { unpackModel } = await import(new URL('./pkg/project_store.js', document.baseURI));
        const words = await unpackModel(copy);
        const prefix = 2 + Math.ceil(words[1]/4);
        if (words[prefix+2] < words[prefix+1]+2 || words[prefix+4+4*words[prefix+3]] !== 2) {
          await new Promise(resolve=>setTimeout(resolve,150));
          continue;
        }
        const dt = new DataTransfer();
        dt.items.add(new File([projectFile(copy)], 'test.sdfworld'));
        const picker = document.getElementById('project-import');
        picker.files = dt.files;
        picker.dispatchEvent(new Event('change'));
        return true;
      }
      await new Promise(resolve=>setTimeout(resolve,150));
    }
    throw Error('Autosave timeout');
  })()`);
  await wait(`!!${project} && ${project} !== '${original}' && !document.querySelector('dialog[open]')`);
  assert.deepEqual(await evaluate('sdfShapes.current()'), source);
  const copy = await evaluate(project);
  await evaluate(`(async () => {
    const p = sdfShapes.current();
    const [path,value] = (await sdfShapes.parameters(p))[0];
    return sdfShapes.create(await sdfShapes.patch(p, {[path]:value+0.01}), {retain:true, name:'Studio variant'});
  })()`);
  assert.notEqual(await evaluate(project), copy);
  const updated = await evaluate('sdfShapes.current()');
  assert.notDeepEqual(updated, source);
  await evaluate('window.beforeShapeReload = true');
  await send('Page.reload');
  await wait('!window.beforeShapeReload && !!window.sdfShapes?.current() && window.__sdfFrames > 3');
  assert.deepEqual(await evaluate('sdfShapes.current()'), updated);
  await capture('-reload');
  if (example === 'rover') {
    // Test import, numeric edits, mask overlay and fitting through the UI.
    await click('#project-menu [data-project="shapes"]');
    await wait('document.querySelector("#shape-studio").open && !document.querySelector("#shape-create").disabled');
    await evaluate(`(() => {
      const e = document.querySelector('#shape-file');
      const files = new DataTransfer();
      files.items.add(new File([JSON.stringify({version:1,parts:[{id:'ball',shape:'sphere',radius:2}]})],'sphere.json'));
      e.files = files.files;
      e.dispatchEvent(new Event('change'));
    })()`);
    await wait('document.querySelector("#shape-name").value==="sphere" && !document.querySelector("#shape-patch").disabled');
    await evaluate(`document.querySelector('#shape-param').value='ball.radius';document.querySelector('#shape-value').value=1`);
    await click('#shape-patch');
    await wait('document.querySelector("#shape-value").value==="1" && JSON.parse(document.querySelector("#shape-source").value).parts[0].radius === 1 && !document.querySelector("#shape-create").disabled');
    await evaluate(`(async () => {
      const target = {version:1,parts:[{id:'ball',shape:'sphere',radius:2}]};
      const pixels = await sdfShapes.render(target, {mode:'mask',size:96,span:12});
      const canvas = document.createElement('canvas');
      canvas.width = canvas.height = 96;
      canvas.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(pixels.buffer),96),0,0);
      const file = await new Promise(resolve => canvas.toBlob(resolve));
      const dt = new DataTransfer();
      dt.items.add(new File([file],'mask.png',{type:'image/png'}));
      document.querySelector('#shape-fit-panel').open = true;
      const image = document.querySelector('#shape-image');
      image.files = dt.files;
      image.dispatchEvent(new Event('change'));
    })()`);
    await wait('!document.querySelector("#shape-fit").disabled');
    await capture('-fit');
    await click('#shape-fit');
    await wait('document.querySelector("#shape-status").textContent.includes("100.0%")');
    assert.equal(await evaluate('JSON.parse(document.querySelector("#shape-source").value).parts[0].radius'), 2);
  }
  assert.deepEqual(exceptions, []);
  console.log(JSON.stringify({example, roots:source.parts.length, fit, saved:true, imported:true, branched:true, reloaded:true,
    warnings:consoleLines.filter(l => /error|warn/i.test(l)).slice(-8)}));
}
