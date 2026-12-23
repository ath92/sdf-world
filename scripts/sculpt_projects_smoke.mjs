import { writeFileSync } from 'node:fs';
import assert from 'node:assert/strict';

export async function projectsSmoke({ send, socket, waitFor, width, height, out, args, exceptions, consoleLines }) {
  const evaluate = async expression => {
    const { result, exceptionDetails } = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    if (exceptionDetails) throw new Error(exceptionDetails.exception?.description ?? exceptionDetails.text);
    return result.value;
  };
  const wait = async expression => {
    if (!await waitFor(expression, 20000)) {
      throw new Error(JSON.stringify({ expression, exceptions, consoleLines: consoleLines.slice(-6),
        state: await evaluate('[location.href,document.querySelector(".project-save-error")?.textContent, document.querySelector("#prompt-text")?.textContent, window.__sdfEdits]') }));
    }
  };
  const capture = async (suffix, options = {}) => {
    const { data } = await send('Page.captureScreenshot', { format: 'png', ...options });
    writeFileSync(out.replace(/\.png$/, '') + suffix, Buffer.from(data, 'base64'));
  };
  const click = selector => evaluate('document.querySelector(' + JSON.stringify(selector) + ').click()');
  const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
  const prefix = args.has('touch') ? '#sculpt-m-' : '#sculpt-';
  await wait('!!document.querySelector(".project-trigger")?.onclick && (document.querySelector("#project-start").open || window.__sdfFrames > 3)');
  if (args.has('example-thumbnail')) {
    await evaluate('document.getElementById("sculpt-ui").hidden = true');
    await pause(250);
    await capture('.webp', { format: 'webp', quality: 94, clip: { x: 0, y: 0, width, height, scale: 0.5 } });
    return;
  }
  const id = 'new URL(location.href).searchParams.get("project")';
  const opened = `!!${id} && !document.querySelector("dialog[open]") && !!document.querySelector(".project-trigger").onclick`;
  const home = await evaluate('location.href');
  const params = new URL(home).searchParams;
  const defaultEntry = !params.has('scene') && !params.get('project');
  const start = 'document.querySelector("#project-start")';
  const returnHome = async () => {
    await send('Page.navigate', { url: home });
    await wait(`${start}?.open && !!document.querySelector('#start-recent .recent-card') && !window.__sdfScene`);
  };
  assert.equal(await evaluate(start + '.open'), defaultEntry);
  if (defaultEntry) {
    const count = await evaluate(`(async () => {
      const { BrowserProjects } = await import(new URL('./pkg/project_store.js', document.baseURI).href);
      return (await new BrowserProjects().list()).length;
    })()`);
    await wait(`document.querySelectorAll('#start-recent button').length === ${Math.min(3, count)}`);
    await wait('window.__sdfStarts === 1');
    assert.equal(await evaluate('!!(window.__sdfReady || window.__sdfScene || window.__sdfFrames)'), false);
    assert.equal(await evaluate('document.querySelector("#start-saved").hidden'), !count);
    await capture('-start.png');
    await click('#project-start [data-project="new"]');
    await wait(opened + ' && document.querySelector(".project-trigger").textContent === "Untitled sculpture"');
    await returnHome();
    await click('#start-examples [data-scene="sculpt_rover"]');
    await wait(opened + ' && document.querySelector(".project-trigger").textContent === "Pip the Rover"');
    assert.equal(await evaluate('window.__sdfScene'), 'sculpt_rover');
    assert.equal(consoleLines.filter(line => line.includes('INFO: built ')).length, 2,
      'expected one build for New sculpture and one for the Rover');
    const rover = await evaluate(id);
    await returnHome();
    await click('#start-recent button');
    await wait(opened);
    assert.equal(await evaluate(id), rover);
  }
  await click(prefix + 'scene');
  await capture('-menu.png');
  await click('#project-menu [data-project="gallery"]');
  await wait('document.querySelector("#project-gallery").open');
  await click('[data-project="examples"]');
  await wait('document.querySelectorAll(".examples img").length === 4 && [...document.querySelectorAll(".examples img")].every(i => i.naturalWidth > 0)');
  await capture('-examples.png');
  const squareCorners = `Array.from(document.querySelectorAll(".project-card img")).every(img => {
    const s = getComputedStyle(img);
    return s.borderBottomLeftRadius === '0px' && s.borderBottomRightRadius === '0px' && parseInt(s.borderTopLeftRadius) > 0;
  })`;
  assert(await evaluate(squareCorners));
  assert.equal(await evaluate('Array.from(document.querySelectorAll(".project-card img")).filter(i => i.naturalWidth).length'), 4);
  const action = async name => {
    await click(prefix + 'scene');
    await click('#project-menu [data-project="' + name + '"]');
  };
  // Verify new copies use the same scene defaults as the Examples cards.
  for (const [index, color] of [[2, '#f6d9bb'], [3, '#c7d2e5'], [1, '#c5d9cf']]) {
    await click('#project-cards article:nth-child(' + (index + 1) + ') .project-card');
    await wait(opened);
    assert.equal(await evaluate('document.getElementById("background-color").value'), color);
    await action('gallery');
    await wait('document.querySelector("#project-gallery").open');
    await click('[data-project="examples"]');
    await wait('document.querySelectorAll(".examples .project-card").length === 4');
  }
  await click('[data-project="new"].primary');
  await wait(opened + ' && document.querySelector(".project-trigger").textContent === "Untitled sculpture"');
  const original = await evaluate(id);
  await click(prefix + 'fold-more');
  await pause(250);
  await capture('-more.png');
  await evaluate(`window.saveBadgeShown = false;
    const observer = new MutationObserver(() => {
      if ([...document.querySelectorAll('.sculpt-scene')].some(el => /Saving|Saved in this browser/.test(el.textContent))) {
        window.saveBadgeShown = true;
      }
    });
    document.querySelectorAll('.sculpt-scene').forEach(el => observer.observe(el, { childList: true, subtree: true }));`);
  await click('[aria-label="Apricot"]');
  const stored = `(async () => {
    const { BrowserProjects } = await import(new URL('./pkg/project_store.js', document.baseURI).href);
    const store = window.testStore ??= new BrowserProjects();
    const item = await store.load(${id});
    return [item.background, item.data.size, item.thumbnail?.size, item.name, item.revision];
  })()`;
  const waitStored = async check => {
    const deadline = Date.now() + 20000;
    let item;
    do {
      item = await evaluate(stored);
      if (check(item)) return item;
      await pause(150);
    } while (Date.now() < deadline);
    throw new Error('Timed out waiting for autosave, last stored values ' + JSON.stringify(item));
  };
  const baseline = await waitStored(item => item[0] === 0xf6d9bb);
  assert.equal(await evaluate('window.saveBadgeShown'), false, 'autosave should be silent');
  assert(baseline[2] > 1000, 'expected a rendered thumbnail');
  await click(prefix + 'fold-more');
  await click(prefix + 'symmetry');
  await evaluate(`(() => {
    const select = document.querySelector('${prefix}material');
    select.value = '3';
    select.dispatchEvent(new Event('change'));
  })()`);
  const stroke = async (tool, dx, drag = 0) => {
    await click(prefix + tool);
    await pause(90);
    const x = Math.floor(width / 2) + dx, y = Math.floor(height / 2);
    if (args.has('touch')) {
      const touch = (type, x) => send('Input.dispatchTouchEvent', { type, touchPoints: type === 'touchEnd' ? [] : [{ x, y, id: 1 }] });
      await touch('touchStart', x);
      if (drag) await touch('touchMove', x + drag);
      await touch('touchEnd', x + drag);
    } else {
      const mouse = (type, x) => send('Input.dispatchMouseEvent', { type, x, y, button: 'left', buttons: type === 'mouseReleased' ? 0 : 1, clickCount: 1 });
      await mouse('mousePressed', x);
      if (drag) await mouse('mouseMoved', x + drag);
      await mouse('mouseReleased', x + drag);
    }
  };
  await stroke('add', 30);
  await wait('window.__sdfStrokes === 1');
  await stroke('subtract', 0);
  await wait('window.__sdfStrokes === 2');
  await stroke('grab', 30, 20);
  await wait('window.__sdfStrokes === 3');
  await waitStored(item => item[4] > baseline[4] && item[1] > baseline[1]);
  await action('rename');
  await wait('document.getElementById("project-prompt").open');
  await evaluate('document.getElementById("project-name").value = "Mirror study"');
  await click('#prompt-ok');
  await waitStored(item => item[3] === 'Mirror study');
  await wait(opened + ' && document.querySelector(".project-trigger").textContent === "Mirror study"');
  const exported = async () => {
    // Capture the actual download without putting test files in Downloads.
    await evaluate(`window.fileBytes = null;
      HTMLAnchorElement.prototype.click = async function() {
        const bytes = await (await fetch(this.href)).arrayBuffer();
        window.fileBytes = Array.from(new Uint8Array(bytes));
      };`);
    await action('export');
    await wait('!!window.fileBytes');
    return evaluate('window.fileBytes');
  };
  const expected = await exported();
  assert.equal(String.fromCharCode(...expected.slice(0, 8)), 'SDFWORLD');
  const centerPatch = async () => {
    await evaluate('document.querySelectorAll("#brush-cursor, #symmetry-overlay").forEach(el => el.style.visibility = "hidden")');
    await pause(250);
    return (await send('Page.captureScreenshot', { format: 'png', clip: {
      x: Math.floor(width / 2) - 70, y: Math.floor(height / 2) - 40, width: 140, height: 80, scale: 1,
    } })).data;
  };
  const rendered = await centerPatch();
  // Simulate Pages retiring a cached release while a saved project reopens.
  const stale = args.has('stale-release');
  let requests = 0;
  const intercept = event => {
    const { method, params } = JSON.parse(event.data);
    if (method !== 'Fetch.requestPaused') return;
    const { requestId } = params;
    if (++requests === 1) send('Fetch.fulfillRequest', { requestId, responseCode: 404 });
    else send('Fetch.continueRequest', { requestId });
  };
  if (stale) {
    socket.addEventListener('message', intercept);
    // The main page alone requests this module. Workers also fetch Wasm.
    await send('Fetch.enable', { patterns: [{ urlPattern: '*/pkg/projects.js*' }] });
  }
  await send('Page.reload', { ignoreCache: true });
  await pause(400);
  await wait(opened + ' && document.querySelector(".project-trigger").textContent === "Mirror study"');
  assert.equal(await evaluate(id), original);
  if (stale) {
    await send('Fetch.disable');
    socket.removeEventListener('message', intercept);
    assert.equal(requests, 2, 'expected a single retry after the missing project module');
    assert.equal(await evaluate('new URL(location.href).searchParams.has("_sdf_refresh")'), false);
  }
  assert.equal(await evaluate('document.querySelector("#js-error-log")?.textContent ?? ""'), '');
  const reopened = await centerPatch();
  if (rendered !== reopened) {
    writeFileSync(out + '.before.png', Buffer.from(rendered, 'base64'));
    writeFileSync(out + '.after.png', Buffer.from(reopened, 'base64'));
  }
  assert.equal(reopened === rendered, true, 'rendered dabs and Grab must survive reloading');
  assert.equal(await evaluate('document.getElementById("sculpt-symmetry").getAttribute("aria-pressed")'), 'true');
  assert.deepEqual(await exported(), expected, 'reload preserves the complete document');
  await action('duplicate');
  await wait(opened + ' && ' + id + ' !== ' + JSON.stringify(original));
  const copy = await evaluate(id);
  assert.equal((await evaluate(stored))[3], 'Mirror study copy');
  await evaluate(`(() => {
    const input = document.getElementById('background-color');
    input.value = '#c4aa91';
    input.dispatchEvent(new Event('input'));
  })()`);
  await waitStored(item => item[0] === 0xc4aa91);
  await click('#background-reset');
  await waitStored(item => item[0] === null);
  const upload = bytes => evaluate(`(() => {
    const files = new DataTransfer();
    files.items.add(new File([new Uint8Array(${JSON.stringify(bytes)})], 'study.sdfworld'));
    const input = document.getElementById('project-import');
    input.files = files.files;
    input.dispatchEvent(new Event('change'));
  })()`);
  await upload(expected.slice(0, -4));
  await wait('document.getElementById("project-prompt").open');
  assert.equal(await evaluate(id), copy, 'invalid input must leave the project intact');
  await click('#prompt-ok');
  await pause(80);
  await upload(expected);
  await wait(opened + ' && ' + id + ' !== ' + JSON.stringify(copy));
  assert.deepEqual(await exported(), expected, 'export/import round trip');
  assert.notEqual(await evaluate(id), original);
  await stroke('add', -45);
  await wait('window.__sdfStrokes === 1');
  await waitStored(item => item[4] > 1);
  await action('gallery');
  await wait('document.querySelector("#project-gallery").open');
  await pause(250);
  await capture('-gallery.png');
  assert(await evaluate(squareCorners));
  await click('.card-more');
  await click('.card-menu button:last-child');
  await wait('document.getElementById("project-prompt").open');
  await click('#prompt-ok');
  await wait('!new URL(location.href).searchParams.has("project")');
  await pause(250);
  await click('.project-card');
  await wait(opened);
  assert.equal(await evaluate(id), copy);
  if (defaultEntry) {
    await returnHome();
    await wait('document.querySelectorAll("#start-recent button").length === 3 && [...document.querySelectorAll("#project-start img")].every(i => i.naturalWidth)');
    assert(await evaluate(`${start}.scrollWidth === ${start}.clientWidth`), 'opening dialog should fit the viewport');
    await capture('-returning.png');
    // Intercept the native picker, then supply the previously exported project.
    await send('Page.setInterceptFileChooserDialog', { enabled: true });
    let picker;
    const onMessage = event => {
      const { method, params } = JSON.parse(event.data);
      if (method === 'Page.fileChooserOpened') picker = params;
    };
    socket.addEventListener('message', onMessage);
    const point = await evaluate(`(() => {
      const rect = document.querySelector('#project-start [data-project="import"]').getBoundingClientRect();
      return { x: rect.x + rect.width / 2, y: rect.y + rect.height / 2 };
    })()`);
    for (const type of ['mousePressed', 'mouseReleased']) {
      await send('Input.dispatchMouseEvent', { type, ...point, button: 'left', clickCount: 1 });
    }
    await send('Page.setInterceptFileChooserDialog', { enabled: false });
    socket.removeEventListener('message', onMessage);
    assert.equal(picker?.mode, 'selectSingle', 'Open file should launch the file picker');
    await upload(expected);
    await wait(opened);
    assert.deepEqual(await exported(), expected, 'opening dialog should import the exported model');
    await returnHome();
    await click('#project-start [data-project="gallery"]');
    await wait(`!${start}.open && document.querySelector('#project-gallery').open && document.querySelectorAll('#project-cards article').length > 3`);
    assert.equal(await evaluate('!!window.__sdfScene'), false);
    await click('#project-gallery [data-project="close"]');
    await wait('window.__sdfReady && window.__sdfScene === "sculpt"');
    assert.equal(await evaluate(id), null, 'dismissal should leave the sphere unsaved');
  }
  assert.deepEqual(exceptions, []);
  assert(!consoleLines.some(line => /^(error:)|validation error|uncaptured error/i.test(line)), consoleLines.join('\n'));
  console.log('Project gallery, edits, reload, duplicate, delete, export and import OK', { touch: args.has('touch'), bytes: expected.length });
}
