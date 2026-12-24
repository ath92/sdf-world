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
  assert(['elephant', 'rover', 'microphone'].includes(example));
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
  assert(source.parts.length > 5);
  await new Promise(resolve => setTimeout(resolve, 750));
  await capture('');
  assert(await evaluate('!!document.querySelector("#sculpt-ui[data-modeling]")'));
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
        const adaptive = part === 'wrap_left_0_even'; // Mirrored cutter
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
        const sample = `__sdfPerf.snapshot().find(s => s.kind === 'model-preview' && s.start >= ${start} && s.cached === ${Number(!adaptive)})`;
        await wait(`!!${sample}`);
        const { gridSide, budget } = await evaluate(sample);
        if (adaptive) {
          assert(gridSide >= 36 && gridSide <= 96 && budget > 0);
        } else {
          assert.equal(gridSide, 0);
          if (repeatable) assert(!await evaluate(`__sdfPerf.snapshot().some(s => s.kind === 'selection-bake' && s.start >= ${start})`));
          await capture(knob ? '-live-knob' : part === 'perforated_grille' ? '-live-grille' : '-live-' + part);
        }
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
  await stroke('grab',0,12);
  await wait('window.__sdfStrokes === 3');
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
