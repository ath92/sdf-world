import examples from './shape_examples.js';

const $ = id => document.getElementById('shape-' + id);
const json = model => typeof model === 'string' ? model : JSON.stringify(model);
const views = { front: 'Front', side: 'Right', top: 'Top', 'three-quarter': 'Three-quarter' };
const titles = { blends: 'Smooth Booleans', elephant: 'Baby elephant', rover: 'Rover study', microphone: 'RØDE microphone' };
export function shapeExample(id) {
  if (!Object.hasOwn(examples, id)) throw new Error('Unknown shape example.');
  // Match the reference side of the microphone. Other models use automatic framing.
  const view = id === 'microphone'
    ? [0, -0.5, 0, -0.55, 0.32, 18.8, 0.82, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1]
    : undefined;
  return { source: json(examples[id]), name: titles[id] || id, view };
}
function format(model) {
  const text = JSON.stringify(model, null, 2).replace(/\[\s*[-.0-9e+,\s]+\]/gi, a => a.replace(/\s/g, ''));
  return text.length > 256 * 1024 ? json(model) : text;
}
const percent = score => (score * 100).toFixed(1) + '%';

// Requests have independent promises. Closing the studio can cancel expensive
// renders by terminating its worker without stopping programmatic clients.
export function geometry(version) {
  let worker, sequence = 0;
  const pending = new Map();
  function cancel(reason = 'Cancelled') {
    worker?.terminate();
    worker = undefined;
    for (const { reject } of pending.values()) reject(new Error(reason));
    pending.clear();
  }
  function call(op, ...args) {
    if (!worker) {
      worker = new Worker(new URL('./shape_worker.js' + version, import.meta.url), { type: 'module' });
      worker.onerror = event => cancel(event.message || 'Could not load geometry worker');
      worker.onmessage = ({ data: { id, error, value } }) => {
        const job = pending.get(id);
        pending.delete(id);
        if (error) job.reject(new Error(error));
        else job.resolve(value);
      };
    }
    const id = ++sequence;
    return new Promise((resolve, reject) => {
      pending.set(id, { resolve, reject });
      worker.postMessage({ id, op, args });
    });
  }
  return {
    cancel,
    partBricks: (model, id, spacing) => call('shape_part_bricks', json(model), id, spacing),
    partWarps: (model, id, spacing) => call('shape_part_warps', json(model), id, spacing),
    selection: (model, id, spacing, reuse = 0) => model instanceof Uint32Array
      ? call('shape_project_selection', model, id, spacing, reuse)
      : call('shape_selection', json(model), id, spacing, reuse),
    layout: async model => JSON.parse(await call('shape_layout', json(model))),
    probe: async (model, view, x, y, span = 12) => JSON.parse(await call('shape_probe', json(model), view, x, y, span)),
    parameters: async model => JSON.parse(await call('shape_parameters', json(model))),
    patch: async (model, changes) => JSON.parse(await call('shape_patch', json(model), JSON.stringify(Object.entries(changes)))),
    sample: (model, points) => call('shape_sample', json(model), new Float64Array(points.flat())),
    render: (model, { view = 'front', mode = 'clay', size = 192, span = 12, part = '' } = {}) =>
      call('shape_preview', json(model), view, mode, size, span, part),
    fit: async (model, { masks, variables, span = 12, rounds = 6 }) => {
      const data = masks.map(({ view, size, hit }) => [view, size, Array.from(hit)]);
      return JSON.parse(await call('shape_fit', json(model), JSON.stringify(data), JSON.stringify(variables), span, rounds));
    },
  };
}

function overlay(pixels, mask) {
  let both = 0, union = 0;
  mask.forEach((v, i) => {
    const model = pixels[4 * i] > 127;
    if (model || v) union++;
    if (model && v) both++;
    const rgb = model ? (v ? [103,111,125] : [235,132,34]) : (v ? [0,179,214] : [246,247,249]);
    pixels.set(rgb, 4 * i);
  });
  return percent(both / union);
}

export function installShapeStudio({ current, create, version }) {
  const dialog = $('studio'), source = $('source'), mode = $('mode'), example = $('example');
  const param = $('param'), part = $('part'), status = $('status'), name = $('name');
  const api = geometry(version);
  const frames = new Map();
  let parameters, mask, generation = 0;
  const setStatus = (text, error = false) => {
    status.textContent = text;
    status.classList.toggle('error', error);
  };
  const error = e => setStatus(e.message ?? String(e), true);
  const task = fn => () => Promise.resolve().then(fn).catch(error);
  const branch = (model, { name = 'New shape', retain = false } = {}) => create(json(model), name, retain);
  window.sdfShapes = Object.freeze({
    ...geometry(version), create: branch,
    current: () => JSON.parse(current().source ?? 'null'),
    example: id => structuredClone(examples[id]),
  });
  for (const [view, title] of Object.entries(views)) {
    const frame = document.createElement('figure');
    const canvas = document.createElement('canvas'), label = document.createElement('figcaption');
    canvas.setAttribute('aria-label', title + ' preview');
    canvas.title = 'Pick a surface to inspect its position and select a root part';
    canvas.onclick = async event => {
      if ($('create').disabled || part.value || mode.value === 'section') return;
      const rect = canvas.getBoundingClientRect();
      const token = generation;
      try {
        const hit = await api.probe(source.value, view, (event.clientX - rect.x) / rect.width,
          (event.clientY - rect.y) / rect.height, span());
        if (token !== generation) return;
        if (!hit) return setStatus('No surface at this point.');
        const id = hit.contributions[0][0];
        param.value = id + '.center.0';
        showValue();
        setStatus(id + '  ·  XYZ  ' + hit.position.map(x => x.toFixed(3)).join(', ') +
          '  ·  Normal  ' + hit.normal.map(x => x.toFixed(2)).join(', '));
      } catch (e) { if (token === generation) error(e); }
    };
    label.textContent = title;
    frame.append(canvas, label);
    $('views').append(frame);
    $('angle').add(new Option(title, view));
    frames.set(view, { canvas, label });
  }

  function invalidate() {
    generation++;
    api.cancel();
    $('views').classList.add('stale');
    $('create').disabled = $('patch').disabled = $('fit').disabled = true;
  }
  const span = () => $('span').valueAsNumber;
  const showValue = () => { $('value').value = parameters.get(param.value); };
  function choosePart() {
    const selected = param.value;
    param.replaceChildren();
    for (const path of parameters.keys()) {
      if (!part.value || path.startsWith(part.value + '.')) param.add(new Option(path, path));
    }
    if (Array.from(param.options).some(o => o.value === selected)) param.value = selected;
    showValue();
  }
  async function preview(result = '') {
    const token = ++generation;
    if ($('views').classList.contains('rendering')) api.cancel();
    $('views').classList.add('rendering');
    $('create').disabled = $('patch').disabled = $('fit').disabled = true;
    setStatus('Checking geometry…');
    try {
      const model = source.value;
      const pairs = await api.parameters(model);
      if (token !== generation) return;
      parameters = new Map(pairs);
      const ids = new Set(pairs.map(([path]) => path.split('.')[0]));
      const selected = part.value;
      part.replaceChildren(new Option('All parts', ''));
      for (const id of ids) part.add(new Option(id, id));
      if (ids.has(selected)) part.value = selected;
      choosePart();
      $('info').textContent = ids.size + (ids.size === 1 ? ' part' : ' parts') + ' · ' + pairs.length + ' parameters';
      if (!(span() >= 0.1 && span() <= 48)) throw new Error('Use a span from 0.1 to 48.');
      $('views').classList.remove('stale');
      for (const { canvas } of frames.values()) canvas.style.opacity = '0.25';
      for (const [view, { canvas, label }] of frames) {
        const compare = mask?.view === view && !part.value;
        const size = compare ? mask.size : (pairs.length > 500 ? 176 : 320);
        setStatus('Rendering ' + views[view].toLowerCase() + '…');
        const image = await api.render(model, { view, mode: compare ? 'mask' : mode.value, size, span: span(), part: part.value });
        if (token !== generation) return;
        label.textContent = views[view] + (compare ? ' · ' + overlay(image, mask.hit) : '');
        canvas.width = canvas.height = size;
        canvas.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(image.buffer), size), 0, 0);
        canvas.style.opacity = '1';
      }
      $('create').disabled = $('patch').disabled = false;
      $('fit').disabled = !mask || !!part.value;
      setStatus(result || 'Preview excludes brush edits. Pick a surface to inspect it. Create saves a new project.');
    } catch (e) {
      if (token === generation) error(e);
    } finally {
      if (token === generation) $('views').classList.remove('rendering');
    }
  }
  function resetMask() {
    mask = undefined;
    $('clear').hidden = true;
  }
  function setModel(text, title, retain) {
    resetMask();
    $('retain').checked = retain;
    $('retain-label').hidden = !retain;
    part.value = '';
    name.value = title.slice(0, 80);
    source.value = text;
    $('span').value = example.value === 'elephant' ? 9 : 12;
    return preview();
  }
  function selectExample() {
    const item = current();
    if (example.value === 'current') return setModel(format(JSON.parse(item.source)), item.name + ' copy', true);
    return setModel(format(examples[example.value]), titles[example.value] || example.value, false);
  }
  function show(file, preset) {
    if (!dialog.open) dialog.showModal();
    example.replaceChildren();
    if (file) example.add(new Option('Imported model', 'file'));
    if (current().source) example.add(new Option('Current model', 'current'));
    for (const id of Object.keys(examples).sort().reverse()) example.add(new Option(titles[id] || id, id));
    if (file) {
      example.options[0].disabled = true;
      return setModel(file.text, file.name, false);
    }
    if (Object.hasOwn(examples, preset)) example.value = preset;
    return selectExample();
  }
  async function load(file) {
    if (!file) return;
    if (file.size > 256 * 1024) throw new Error('Model JSON exceeds 256 KiB');
    return show({ text: await file.text(), name: file.name.replace(/\.json$/i, '') });
  }
  dialog.onkeydown = e => e.stopPropagation();
  dialog.onclose = invalidate;
  $('close').onclick = () => dialog.close();
  $('load').onclick = () => $('file').click();
  $('file').onchange = task(async () => {
    const file = $('file').files[0];
    $('file').value = '';
    await load(file);
  });
  $('save').onclick = task(async () => {
    const text = source.value;
    await api.parameters(text);
    const link = document.createElement('a');
    link.download = (name.value || 'model') + '.json';
    link.href = URL.createObjectURL(new Blob([text], { type: 'application/json' }));
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 30000);
  });
  param.onchange = showValue;
  source.oninput = () => { invalidate(); setStatus('Preview your changes before creating a sculpture.'); };
  example.onchange = task(selectExample);
  mode.onchange = part.onchange = $('span').onchange = $('preview').onclick = task(() => preview());
  $('patch').onclick = task(async () => {
    const value = $('value').valueAsNumber;
    if (!Number.isFinite(value)) throw new Error('Enter a number.');
    const token = generation;
    const updated = await api.patch(source.value, { [param.value]: value });
    if (generation !== token) return;
    source.value = format(updated);
    await preview();
  });
  $('angle').onchange = $('clear').onclick = task(() => { resetMask(); return preview(); });
  $('mask').onclick = () => $('image').click();
  $('image').onchange = task(async () => {
    const file = $('image').files[0];
    $('image').value = '';
    if (!file) return;
    const bitmap = await createImageBitmap(file);
    const size = 96, canvas = document.createElement('canvas');
    canvas.width = canvas.height = size;
    const ctx = canvas.getContext('2d');
    try {
      if (bitmap.width !== bitmap.height) throw new Error('Choose a square silhouette image.');
      ctx.drawImage(bitmap, 0, 0, size, size);
    } finally { bitmap.close(); }
    const rgba = ctx.getImageData(0, 0, size, size).data;
    const hit = Uint8Array.from({ length: size * size }, (_, i) => +(rgba[4*i] * rgba[4*i+3] >= 128 * 255));
    if (!hit.includes(1) || !hit.includes(0)) throw new Error('Mask needs a light shape and a dark background.');
    mask = { view: $('angle').value, size, hit };
    $('clear').hidden = false;
    part.value = '';
    await preview();
  });
  $('fit').onclick = task(async () => {
    const value = parameters.get(param.value), delta = $('range').valueAsNumber;
    if (!(delta > 0)) throw new Error('Enter a positive search range.');
    const token = ++generation;
    $('fit').disabled = $('patch').disabled = $('create').disabled = true;
    setStatus('Fitting ' + param.value + ' to ' + views[mask.view].toLowerCase() + ' silhouette…');
    try {
      const fit = await api.fit(source.value, { masks: [mask], span: span(),
        variables: [{ path: param.value, min: value - delta, max: value + delta }] });
      if (token !== generation) return;
      source.value = format(fit.model);
      await preview('Silhouette overlap  ' + percent(fit.before) + ' → ' + percent(fit.after));
    } catch (e) {
      if (token === generation) {
        $('fit').disabled = $('patch').disabled = $('create').disabled = false;
        error(e);
      }
    }
  });
  $('create').onclick = task(async () => {
    $('create').disabled = true;
    setStatus('Building sculpture…');
    try {
      await branch(source.value, { name: name.value, retain: $('retain').checked });
      dialog.close();
    } finally { $('create').disabled = false; }
  });
  return { show: preset => { show(null, preset).catch(error); }, load };
}
