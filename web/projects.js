import { installModelEditor } from './model_editor.js';
import { BrowserProjects, packModel, unpackModel, projectFile, readProject } from './project_store.js';
import exampleThumbnails from './example_thumbnails.js';
import { installShapeStudio, shapeExample } from './shape_studio.js';

const examples = {
  sculpt: 'Clay Sphere',
  sculpt_portrait: 'Terracotta Portrait',
  sculpt_rover: 'Pip the Rover',
  sculpt_snow_cone: 'Snow Cone Cottage',
};
const colors = { Mint: '#c5d9cf', Apricot: '#f6d9bb', Periwinkle: '#c7d2e5', Rose: '#ebc7c7', Sand: '#e6dbc5', Slate: '#535a62' };
const paths = {
  shapes: 'M12 2 3 7v10l9 5 9-5V7z M3 7l9 5 9-5 M12 12v10',
  gallery: 'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
  new: 'M12 3v18 M3 12h18',
  rename: 'M3 21l5-1L21 7 17 3 4 16z M14 6l4 4',
  duplicate: 'M9 9h12v12H9z M15 6V3H3v12h3',
  import: 'M12 15V3m-5 5 5-5 5 5 M3 14v6h18v-6',
  folder: 'M2 6a2 2 0 0 1 2-2h6l3 3h7a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2z',
  next: 'M9 5l7 7-7 7',
  export: 'M12 3v12m-5-5 5 5 5-5 M3 16v5h18v-5',
  delete: 'M3 6h18M9 6V3h6v3M6 6l1 15h10l1-15M10 10v7m4-7v7',
};
const $ = id => document.getElementById(id);
const ui = $('sculpt-ui');
const menu = $('project-menu');
const start = $('project-start');
const gallery = $('project-gallery');
const cards = $('project-cards');
const promptDialog = $('project-prompt');
const triggers = [...ui.querySelectorAll('.project-trigger')];
const delay = ms => new Promise(resolve => setTimeout(resolve, ms));

function icon(name) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('aria-hidden', 'true');
  const path = document.createElementNS(svg.namespaceURI, 'path');
  path.setAttribute('d', paths[name]);
  svg.append(path);
  return svg;
}

function promptUser(title, message, ok, name) {
  const input = $('project-name');
  $('prompt-title').textContent = title;
  $('prompt-text').textContent = message;
  $('prompt-text').hidden = !message;
  $('prompt-ok').textContent = ok;
  $('prompt-ok').disabled = false;
  $('prompt-cancel').hidden = !name && ok === 'OK';
  $('prompt-cancel').onclick = () => promptDialog.close('cancel');
  input.hidden = name === undefined;
  input.value = name ?? '';
  input.oninput = () => { $('prompt-ok').disabled = !input.value.trim(); };
  promptDialog.returnValue = '';
  promptDialog.showModal();
  if (!input.hidden) { input.focus(); input.select(); }
  else if (ok === 'Delete') $('prompt-cancel').focus();
  return new Promise(resolve => {
    promptDialog.onclose = () => resolve(promptDialog.returnValue === 'ok' && (input.hidden || input.value.trim()));
  });
}

function thumbnail(workspace) {
  return new Promise(resolve => {
    const timeout = setTimeout(() => resolve(null), 1500);
    workspace.thumbnail(source => {
      const canvas = document.createElement('canvas');
      canvas.width = 480;
      canvas.height = 348;
      // Preserve the full width of a phone composition. Extend its studio
      // backdrop into the side margins instead of cropping the sculpture.
      const height = canvas.height;
      const width = Math.max(1, Math.round(source.width * height / source.height));
      const x = Math.floor((canvas.width - width) / 2);
      try {
        const ctx = canvas.getContext('2d');
        if (x > 0) {
          ctx.drawImage(source, 0, 0, 1, source.height, 0, 0, x, height);
          ctx.drawImage(source, source.width - 1, 0, 1, source.height, x + width, 0, canvas.width - x - width, height);
        }
        ctx.drawImage(source, x, 0, width, height);
        canvas.toBlob(blob => { clearTimeout(timeout); resolve(blob); }, 'image/webp', 0.9);
      } catch { clearTimeout(timeout); resolve(null); }
    });
  });
}

function download(doc) {
  const url = URL.createObjectURL(projectFile(doc));
  const link = document.createElement('a');
  link.href = url;
  link.download = doc.name.replace(/[^\p{L}\p{N} ._-]/gu, '_') + '.sdfworld';
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}

function relativeTime(time) {
  const elapsed = Math.max(0, Date.now() - time);
  for (const [unit, ms] of [['day', 86400000], ['hour', 3600000], ['minute', 60000]]) {
    if (elapsed >= ms) return new Intl.RelativeTimeFormat(undefined, { numeric: 'auto' }).format(-Math.floor(elapsed / ms), unit);
  }
  return 'Just now';
}

function closeMenu() {
  menu.hidden = true;
  for (const button of triggers) button.setAttribute('aria-expanded', 'false');
}

function closeCardMenu() {
  cards.querySelector('.card-menu')?.remove();
  cards.querySelector('[aria-expanded="true"]')?.setAttribute('aria-expanded', 'false');
}

function syncBackground(workspace) {
  const color = workspace.background();
  $('background-color').value = '#' + (color ?? 0xbad2c7).toString(16).padStart(6, '0');
  for (const swatch of ui.querySelectorAll('[data-background]')) {
    swatch.setAttribute('aria-pressed', String(color === Number(swatch.dataset.background)));
  }
}

function fresh(scene, name = examples[scene]) {
  return { id: crypto.randomUUID(), revision: 0, scene, name };
}

export async function installProjects(prepared, store = new BrowserProjects()) {
  // Only publish a workspace to autosave after the first successful build.
  let workspace;
  let current;
  let saved;
  let observed;
  let changedAt = 0;
  let saving;
  let model;
  let failed = false;
  let busy = false;
  const dirty = () => workspace && saved !== workspace.changes();

  function saveError(error) {
    for (const label of ui.querySelectorAll('.project-save-error')) {
      label.textContent = error ? 'Unsaved · Export a copy' : '';
      label.title = error ? error.message ?? String(error) : '';
    }
  }

  function identify(reopened = false) {
    editor.open(workspace, current.id, reopened);
    saveError();
    for (const button of triggers) {
      button.textContent = current.name;
      button.title = current.name + ' · Project menu';
    }
    syncBackground(workspace);
    const url = new URL(location.href);
    url.searchParams.delete('studio');
    url.searchParams.delete('model');
    if (current.revision) {
      url.searchParams.set('project', current.id);
      url.searchParams.set('scene', current.scene);
    } else {
      if (url.searchParams.has('project')) url.searchParams.set('scene', current.scene);
      url.searchParams.delete('project');
    }
    if (url.href !== location.href) history.replaceState(null, '', url);
  }

  async function settled() {
    if (!workspace) return;
    const until = performance.now() + 15000;
    while (!workspace.ready()) {
      if (performance.now() > until) throw new Error('Waiting for the current edit. Please try again.');
      await delay(32);
    }
  }

  async function snapshot() {
    // Camera, name and background changes can reuse the same immutable bytes.
    const version = workspace.model_changes();
    if (model?.version !== version) {
      model = { version, payload: packModel(workspace.snapshot()) };
    }
    const meta = { ...current, background: workspace.background(), view: Array.from(workspace.view()) };
    delete meta.encoding;
    return { ...meta, ...await model.payload };
  }

  async function save() {
    try {
      await settled();
      const version = workspace.changes();
      const [doc, image] = await Promise.all([snapshot(), document.hidden ? null : thumbnail(workspace)]);
      doc.thumbnail = image ?? doc.thumbnail;
      current = await store.save(doc);
      saved = version;
      failed = false;
      observed = version;
      identify();
    } catch (error) {
      failed = true;
      saveError(error);
      throw error;
    }
  }

  // Serialize writes. Edits arriving during a transaction stay dirty and
  // are included before any action can leave the current document.
  async function flush() {
    while (dirty() || saving) {
      saving ??= save().finally(() => { saving = null; });
      await saving;
    }
  }

  async function openDefault() {
    const viewer = await prepared;
    viewer.open_default();
    workspace = viewer;
    current = fresh(workspace.scene());
    saved = observed = workspace.changes();
    if (Object.hasOwn(examples, current.scene)) identify();
  }

  async function open(item, copy = false) {
    if (!Object.hasOwn(examples, item.scene)) throw new Error('Unknown starting model.');
    const data = await unpackModel(item);
    await settled();
    await flush();
    if (!workspace) {
      // Reveal the loading indicator if the choice beats the Wasm download.
      start.close();
      gallery.close();
    }
    const viewer = await prepared;
    viewer.open(item.scene, data, new Float64Array(item.view ?? []), item.background);
    workspace = viewer;
    model = item.data ? {
      version: workspace.model_changes(), payload: { data: item.data, encoding: item.encoding },
    } : undefined;
    current = copy ? fresh(item.scene, item.name) : { ...item };
    delete current.data;
    observed = workspace.changes();
    saved = current.revision ? observed : -1;
    failed = false;
    start.close();
    gallery.close();
    identify(true);
    await flush();
  }

  function clearImages(container) {
    for (const image of container.querySelectorAll('img[src^="blob:"]')) URL.revokeObjectURL(image.src);
    container.replaceChildren();
  }

  function projectButton(item, layout = 'gallery') {
    const recent = Boolean(item.id);
    const button = document.createElement('button');
    const image = new Image();
    image.alt = '';
    image.src = item.thumbnail ? URL.createObjectURL(item.thumbnail) : exampleThumbnails[item.scene];
    const name = document.createElement('strong');
    name.textContent = item.name;
    if (layout === 'example') {
      button.className = 'start-card';
      button.dataset.scene = item.scene;
      const preview = document.createElement('span');
      preview.className = 'start-preview';
      preview.append(image);
      button.append(preview, name);
    } else {
      button.className = layout === 'recent' ? 'recent-card' : 'project-card';
      const note = document.createElement('span');
      note.textContent = recent ? relativeTime(item.updated) : 'Open a copy';
      button.append(image, name, note);
    }
    button.onclick = () => run(async () => {
      if (recent && item.id === current?.id) gallery.close();
      else await open(recent ? await store.load(item.id) : fresh(item.scene));
    });
    return button;
  }

  async function showStart() {
    const button = start.querySelector('[data-project="new"]');
    button.querySelector('img').src = exampleThumbnails.new;
    $('start-examples').replaceChildren();
    $('start-saved').hidden = true;
    for (const [scene, name] of Object.entries(examples)) {
      if (scene === 'sculpt') continue;
      $('start-examples').append(projectButton({ scene, name }, 'example'));
    }
    start.showModal();

    // Keep the starter choices usable even if browser storage is slow or unavailable.
    let items;
    try { items = await store.list(); }
    catch (error) { console.warn('Could not list recent sculptures', error); return; }
    if (!start.open || !items.length) return;
    for (const item of items.slice(0, 3)) {
      $('start-recent').append(projectButton(item, 'recent'));
    }
    $('start-saved').hidden = false;
  }

  async function showGallery(tab = 'recent') {
    const recent = tab === 'recent';
    if (recent) {
      await settled();
      await flush();
    }
    const items = recent ? await store.list() : Object.entries(examples).map(([scene, name]) => ({ scene, name }));
    clearImages(cards);
    cards.classList.toggle('examples', !recent);
    for (const button of gallery.querySelectorAll('.gallery-tabs button')) {
      button.setAttribute('aria-pressed', String(button.dataset.project === tab));
    }
    if (!items.length) {
      const empty = document.createElement('p');
      empty.className = 'gallery-empty';
      empty.textContent = 'Your sculptures will appear here after your first edit. Start with a new sculpture or choose an example.';
      cards.append(empty);
    }
    for (const item of items) {
      const card = document.createElement('article');
      card.append(projectButton(item));
      if (recent) {
        const more = document.createElement('button');
        more.className = 'card-more';
        more.setAttribute('aria-label', 'Actions for ' + item.name);
        more.setAttribute('aria-expanded', 'false');
        more.textContent = '•••';
        more.onclick = () => {
          const expanded = more.getAttribute('aria-expanded') === 'true';
          closeCardMenu();
          if (expanded) return;
          const panel = document.createElement('div');
          panel.className = 'card-menu';
          for (const action of ['rename', 'duplicate', 'export', 'delete']) {
            const b = document.createElement('button');
            b.append(icon(action), action[0].toUpperCase() + action.slice(1));
            b.onclick = () => run(() => manage(action, item));
            panel.append(b);
          }
          more.setAttribute('aria-expanded', 'true');
          card.append(panel);
          panel.firstChild.focus();
        };
        card.append(more);
      }
      cards.append(card);
    }
    start.close();
    if (!gallery.open) gallery.showModal();
    gallery.scrollTop = 0;
  }

  async function manage(action, item) {
    closeCardMenu();
    const active = !item || item.id === current?.id;
    if (action === 'export' && active) {
      await settled();
      download(await snapshot()); // Export still works when storage is full or blocked.
      return;
    }
    if (action === 'duplicate' && active && failed) {
      // Recover from a stale revision without overwriting the other tab.
      current = fresh(current.scene, current.name.slice(0, 75) + ' copy');
      saved = -1;
      await flush();
      return;
    }
    await settled();
    await flush();
    const source = active ? current : item;
    if (action === 'delete') {
      if (!await promptUser('Delete sculpture?', '“' + source.name + '” will be removed from this browser.', 'Delete')) return;
      await store.delete(source);
      if (active) {
        workspace.open('sculpt', new Uint32Array(), new Float64Array());
        model = undefined;
        current = fresh('sculpt');
        saved = observed = workspace.changes();
        identify();
      }
    } else if (action === 'rename') {
      const name = await promptUser('Rename sculpture', '', 'Rename', source.name);
      if (!name || name === source.name) return;
      if (active) {
        current.name = name;
        saved = -1;
        identify();
        await flush();
      } else {
        const doc = await store.load(source.id);
        await store.save({ ...doc, name });
      }
    } else {
      const doc = source.revision ? await store.load(source.id) : await snapshot();
      if (action === 'export') return download(doc);
      doc.name = doc.name.slice(0, 75) + ' copy';
      return open(doc, true);
    }
    if (gallery.open) await showGallery();
  }

  async function run(action) {
    if (busy) return;
    busy = true;
    closeMenu();
    try { await action(); }
    catch (error) {
      // Bootstrap failures are handled by the page's retry/error overlay.
      if (window.__sdfError) return;
      await promptUser('Project error', error.message ?? String(error), 'OK');
      if (!workspace && !start.open && !gallery.open) showStart();
    } finally { busy = false; }
  }

  async function createShape({ source, name, retain = false, view }) {
    const viewer = await prepared;
    await settled();
    await flush();
    const data = viewer.shape_document(source, retain);
    const item = fresh('sculpt', name.trim().slice(0, 80) || 'New shape');
    item.view = retain ? Array.from(viewer.view()) : view;
    if (retain) item.background = viewer.background();
    await open({ ...item, ...await packModel(data) });
    return current.id;
  }

  const version = new URL(import.meta.url).search;
  const studio = installShapeStudio({
    version,
    current: () => ({ name: current?.name, source: workspace?.shape_source() }),
    async create(source, name, retain) {
      if (busy) throw new Error('Please wait for the current project operation.');
      busy = true;
      try {
        return await createShape({ source, name, retain });
      } finally { busy = false; }
    },
  });
  const editor = installModelEditor({ version, busy: () => busy, settled });
  const actions = {
    shapes: () => studio.show(),
    gallery: () => showGallery(), recent: () => showGallery(), examples: () => showGallery('examples'),
    new: () => open(fresh('sculpt', 'Untitled sculpture')),
    close: () => {
      (start.open ? start : gallery).close();
      if (!workspace) return openDefault();
    },
    import: () => $('project-import').click(),
  };
  for (const button of ui.querySelectorAll('[data-project]')) {
    const action = button.dataset.project;
    const glyph = button.dataset.icon ?? action;
    if (paths[glyph]) (button.querySelector('strong') ?? button).prepend(icon(glyph));
    button.onclick = () => run(actions[action] ?? (() => manage(action)));
  }
  $('project-import').onchange = event => {
    const file = event.target.files[0];
    event.target.value = '';
    if (file) run(async () => {
      if (/\.json$/i.test(file.name)) await studio.load(file);
      else await open(await readProject(file), true);
    });
  };
  start.onclose = () => clearImages($('start-recent'));
  gallery.onclose = () => clearImages(cards);
  for (const dialog of [start, gallery]) {
    dialog.oncancel = event => {
      event.preventDefault();
      run(actions.close);
    };
    dialog.onclick = event => {
      if (event.target !== dialog) return;
      const rect = dialog.getBoundingClientRect();
      if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) run(actions.close);
    };
  }
  for (const dialog of [start, gallery, promptDialog]) dialog.onkeydown = event => {
    event.stopPropagation();
    if (event.key === 'Escape' && cards.querySelector('.card-menu')) {
      event.preventDefault();
      closeCardMenu();
    }
  };
  for (const button of triggers) button.onclick = event => {
    if (!menu.hidden) return closeMenu();
    const fold = [...ui.querySelectorAll('[aria-expanded="true"]')].find(b => b.getClientRects().length);
    fold?.click();
    button.setAttribute('aria-expanded', 'true');
    menu.hidden = false;
    menu.style.top = button.getBoundingClientRect().bottom + 8 + 'px';
    if (!event.detail) menu.querySelector('button').focus({ preventScroll: true });
  };
  document.addEventListener('pointerdown', event => {
    if (!event.target.closest('.project-trigger, #project-menu')) closeMenu();
    if (!event.target.closest('.card-more, .card-menu')) closeCardMenu();
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && !menu.hidden) {
      triggers.find(b => b.getClientRects().length)?.focus();
      closeMenu();
    }
  });

  for (const [name, hex] of Object.entries(colors)) {
    const swatch = document.createElement('button');
    swatch.title = name;
    swatch.setAttribute('aria-label', name);
    swatch.style.setProperty('--swatch', hex);
    swatch.dataset.background = parseInt(hex.slice(1), 16);
    swatch.onclick = () => background(Number(swatch.dataset.background));
    ui.querySelector('.custom-background').before(swatch);
  }
  function background(color) {
    workspace.set_background(color);
    syncBackground(workspace);
  }
  $('background-color').oninput = event => background(parseInt(event.target.value.slice(1), 16));
  $('background-reset').onclick = () => background();

  const params = new URL(location.href).searchParams;
  const id = params.get('project');
  if (id) run(async () => open(await store.load(id)));
  else if (params.has('model')) run(() => createShape(shapeExample(params.get('model'))));
  else if (params.has('scene')) await openDefault();
  else {
    showStart();
    if (params.has('studio')) studio.show(params.get('studio'));
  }
  setInterval(() => {
    if (!workspace || busy) return;
    const scene = workspace.scene();
    if (!Object.hasOwn(examples, scene)) return;
    if (scene !== current.scene) {
      model = undefined;
      current = fresh(scene);
      saved = observed = workspace.changes();
      identify();
    }
    if (observed !== workspace.changes()) {
      observed = workspace.changes();
      changedAt = performance.now();
      failed = false;
    }
    if (dirty() && !saving && !failed && workspace.ready() && performance.now() - changedAt >= 500) {
      flush().catch(error => console.warn('Autosave failed', error));
    }
  }, 150);
  document.addEventListener('visibilitychange', () => {
    if (document.hidden && dirty() && workspace.ready()) flush().catch(() => {});
  });
  window.addEventListener('beforeunload', event => {
    if (dirty()) { event.preventDefault(); event.returnValue = true; }
  });
}
