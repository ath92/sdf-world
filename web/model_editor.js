import { pathTo, proposedModel, scalePart } from './model_parts.js';
import { installGizmo } from './model_gizmo.js';
import { geometry } from './shape_studio.js';

const $ = id => document.getElementById(id);
const title = id => id.replaceAll('_', ' ').replace(/^./, c => c.toUpperCase());
const press = (button, value) => button.setAttribute('aria-pressed', String(value));
const axes = ['X', 'Y', 'Z'];

export function installModelEditor({version, busy, settled}) {
  const ui = $('sculpt-ui'), editor = $('model-editor'), canvas = $('view');
  const tree = $('part-tree'), crumb = $('part-path'), target = $('agent-target');
  const thread = $('agent-thread'), log = $('agent-log'), input = $('agent-input');
  const preview = $('agent-preview'), image = preview.querySelector('canvas');
  const gizmo = installGizmo($('part-gizmo'), transform, (i, value, timestamp) => {
    if (!busy() && revision === workspace.model_changes() && Number.isFinite(value)) {
      if (!workspace.preview_selection(selected, tool, i, value, timestamp)) {
        workspace.preview_transform(transformedSource(i, value), timestamp);
      }
    }
  });
  const expanded = new Set();
  const messages = [];
  let workspace, project, revision, model, selected, modeling, pressPoint, serialized, sculptId;
  let tool = 'Move', axis = 2, instance = 0, proposal, pending, toast;
  const source = () => JSON.parse(workspace.shape_source() ?? 'null');
  const planner = geometry(version);
  // Keep the worker independent of selection planning. Allow the last
  // completed prefix to serve new input while a longer run is processing.
  const partPlanner = geometry(version);
  const brickPlanner = geometry(version);
  let brickJob;
  async function prepareBricks() {
    const id = modeling ? selected : sculptId;
    const part = id && pathTo(model,id).at(-1);
    if (!part || (modeling && !part.sculpt?.length)) return;
    // Ignore only this part's own placement and brush layer. A changed
    // descendant, including a sculpt on a child, is a different solid.
    const key = JSON.stringify({...part,center:null,rotate:null,mirror:null,sculpt:null});
    if (brickJob?.key === key) return;
    if (brickJob?.planning) brickPlanner.cancel();
    const job = brickJob = {key, planning:true};
    const source = serialized;
    try {
      const words = await brickPlanner.partBricks(source,id,workspace.part_spacing());
      if (brickJob === job && words.length)
        workspace.install_part_bricks(id,source,words);
    } catch (error) {
      if (brickJob === job) console.warn('Part brick cache unavailable',error);
    } finally { job.planning = false; }
  }
  let warpJob, warpRequest;
  function prepareWarps() {
    const id = sculptId;
    const edits = id && pathTo(model,id).at(-1)?.sculpt;
    if (!edits || edits.length < 2) return;
    const tail = edits.at(-1).action;
    if (!tail.grab && !tail.pinch && edits.length > 2 && warpRequest?.id === id) return;
    if (warpRequest?.source === serialized && warpRequest.id === id) return;
    const job = warpRequest = {source:serialized,id,project};
    if (warpJob) return;
    async function run(next) {
      warpJob = next;
      try {
        const words = await partPlanner.partWarps(next.source,next.id,workspace.part_spacing());
        if (warpJob === next && next.project === project && sculptId === next.id)
          workspace.install_part_warps(next.id,next.source,words);
      } catch (error) {
        if (warpJob === next) console.warn('Part deformation cache unavailable',error);
      } finally {
        if (warpJob === next) {
          warpJob = undefined;
          if (warpRequest && warpRequest !== next) run(warpRequest);
        }
      }
    }
    run(job);
  }
  let preparation;
  function prepareSelection() {
    const id = modeling && selected;
    if (id && preparation?.id === id && preparation.source === serialized &&
        preparation.revision === revision && preparation.project === project) return;
    const same = id && preparation?.id === id && preparation.project === project;
    // Multiple releases may refer to a single in-flight publication. Let its
    // worker finish even as the user edits the next pose of the same part.
    if (same && preparation.following) return;
    if (preparation?.planning) planner.cancel();
    preparation = undefined;
    if (!same) workspace.clear_selection_cache();
    if (!id) return;
    const job = preparation = { id, project };
    async function prepare() {
      if (preparation !== job) return;
      const spacing = workspace.selection_spacing();
      if (!spacing) {
        job.following = true;
        const request = workspace.selection_handoff(id);
        if (request) {
          const next = JSON.parse(request);
          const start = performance.now();
          job.planning = true;
          try {
            const plan = await planner.selection(workspace.selection_document(id, true), id, next.spacing, next.reuse);
            if (preparation === job) workspace.stage_selection(id, next.number, plan, start);
          } catch (error) {
            if (preparation !== job) return;
            workspace.stage_selection(id, next.number, new Uint32Array(), start);
            console.warn('Selection refresh failed', error);
          } finally {
            job.planning = false;
          }
        }
        return setTimeout(prepare, 32);
      }
      Object.assign(job, {following:false, source:serialized, revision});
      if (spacing < 0 || workspace.selection_ready(id)) return;
      job.planning = true;
      try {
        const start = performance.now();
        const plan = await planner.selection(workspace.selection_document(id, false), id, spacing);
        if (preparation === job && plan.length) {
          workspace.prepare_selection(id, job.revision, plan, start);
        }
      } catch (error) {
        if (preparation === job) console.warn('Using sampled transform preview', error);
      } finally {
        job.planning = false;
      }
    }
    prepare();
  }

  function hint(text, sticky = false) {
    clearTimeout(toast);
    $('model-hint').textContent = text;
    $('model-hint').hidden = !text;
    if (!sticky) toast = setTimeout(() => $('model-hint').hidden = true, 3300);
  }
  function showTree(open) {
    tree.hidden = !open;
    crumb.setAttribute('aria-expanded', String(open));
    if (open) {
      thread.hidden = true;
      drawTree();
      tree.querySelector('[aria-pressed=true]')?.scrollIntoView({block:'nearest'});
    }
  }
  function chooseSculpt(id) {
    try { workspace.sculpt_target(id ?? ''); }
    catch (error) { hint(String(error)); return; }
    sculptId = id;
    showTree(false);
    select(id || selected);
    const linked = pathTo(model,id).some(p => p.mirror);
    hint(!id ? 'World strokes stay in place when parts move.' :
      linked ? 'Sculpt either copy. Linked copies update together.' :
      'Strokes will move with ' + title(id) + '.');
  }
  function drawTree() {
    tree.replaceChildren();
    tree.setAttribute('aria-label', modeling ? 'Model parts' : 'Sculpt target');
    if (!modeling) {
      const label = document.createElement('strong');
      label.textContent = 'Sculpt on';
      tree.append(label);
      for (const id of [null, ...(selected ? [selected] : [])]) {
        const button = document.createElement('button');
        button.type = 'button';
        button.dataset.sculptTarget = id ?? 'world';
        button.textContent = id ? title(id) + ' · Selected' : 'World';
        button.onclick = () => chooseSculpt(id);
        press(button, id ? sculptId === id : !sculptId);
        tree.append(button);
      }
      const note = document.createElement('p');
      note.textContent = 'World strokes stay in place. Part strokes move with the part and its linked copies.';
      tree.append(note);
    }
    function draw(parts, depth) {
      for (const part of parts) {
        const row = document.createElement('div');
        row.style.paddingLeft = depth*16 + 'px';
        const toggle = document.createElement('button');
        const open = expanded.has(part.id);
        toggle.textContent = part.parts ? (open ? '⌄' : '›') : (part.op === 'cut' ? '−' : '·');
        toggle.disabled = !part.parts;
        toggle.setAttribute('aria-label', (open ? 'Collapse ' : 'Expand ') + title(part.id));
        toggle.onclick = () => {
          if (open) expanded.delete(part.id); else expanded.add(part.id);
          drawTree();
        };
        const item = document.createElement('button');
        item.dataset.part = part.id;
        item.textContent = title(part.id);
        item.title = part.id + ' · ' + part.op + ' ' + part.shape;
        if (part.sculpt?.length) {
          const badge = document.createElement('span');
          badge.className = 'me-layer';
          badge.textContent = part.sculpt.length;
          badge.title = part.sculpt.length + (part.sculpt.length === 1 ? ' local edit' : ' local edits');
          item.append(badge);
        }
        press(item, (modeling ? selected : sculptId) === part.id);
        item.onclick = () => {
          if (part.parts) expanded.add(part.id);
          if (!modeling) return chooseSculpt(part.id);
          select(part.id);
          if (innerWidth < 720) showTree(false);
        };
        row.append(toggle, item);
        tree.append(row);
        if (part.parts && open) draw(part.parts, depth+1);
      }
    }
    draw(model?.parts ?? [], 0);
  }
  function select(id, copy = id === selected ? instance : 0) {
    instance = copy;
    // History can update the model between the periodic UI sync and a click.
    if (revision !== workspace.model_changes()) return sync(id);
    const path = pathTo(model, id), part = path.at(-1);
    selected = part?.id;
    prepareSelection();
    // Keep an older matching surface under the next gesture. The
    // displacement worker remains a fallback during atlas warm-up.
    const surfaceId = modeling ? selected : sculptId;
    if (!workspace.request_part_surface(surfaceId ?? '')) prepareWarps();
    prepareBricks();
    for (const parent of path.slice(0,-1)) expanded.add(parent.id);
    const label = modeling ? (part ? path.map(p => title(p.id)).join('  ›  ') : 'Parts')
      : 'Target · ' + (sculptId ? title(sculptId) : 'World');
    crumb.querySelector('span').textContent = label;
    crumb.title = modeling ? 'Browse model parts' : 'Choose where to sculpt';
    crumb.setAttribute('aria-label', label);
    crumb.classList.toggle('me-local', Boolean(!modeling && sculptId));
    target.hidden = !part;
    target.textContent = part ? title(part.id) + ' ×' : '';
    target.title = part ? title(part.id) + ' · Clear selection' : '';
    if (!tree.hidden) drawTree();
    $('part-tools').hidden = !modeling || !part;
    if (part) hint('');
    if (!modeling || !part) return gizmo(null);
    const values = $('part-values');
    values.replaceChildren();
    for (const button of editor.querySelectorAll('[data-tool]')) press(button, tool === button.dataset.tool);
    const vector = tool === 'Move' ? part.center : tool === 'Rotate' ? part.rotate : [1];
    vector.forEach((value,i) => {
      const field = document.createElement('label');
      const name = tool === 'Scale' ? 'Factor' : axes[i];
      if (tool === 'Rotate') {
        const choose = document.createElement('button');
        choose.textContent = name;
        choose.title = 'Rotate around '+name;
        press(choose, axis === i);
        choose.onclick = () => { axis = i; select(selected); };
        field.append(choose);
      } else field.textContent = name;
      const number = document.createElement('input');
      number.type = 'number';
      number.setAttribute('aria-label', tool + ' ' + name);
      number.value = +value.toFixed(5);
      number.step = tool === 'Rotate' ? '1' : '0.01';
      number.onkeydown = e => {
        if (e.key === 'Escape') number.value = value;
        if (e.key === 'Enter' || e.key === 'Escape') number.blur();
      };
      number.onchange = () => transform(i, number.valueAsNumber);
      field.append(number);
      values.append(field);
    });
    const copies = JSON.parse(workspace.part_handles(selected));
    if (!copies[instance]) instance = 0;
    gizmo({workspace, path, copies, instance, tool, axis});
  }
  function transformedSource(i,value) {
    const next = structuredClone(model);
    const part = pathTo(next, selected).at(-1);
    if (!part || busy() || !Number.isFinite(value)) throw Error('Enter a valid value.');
    if (tool === 'Scale') scalePart(part,value);
    else part[tool === 'Move' ? 'center' : 'rotate'][i] = value;
    return JSON.stringify(next);
  }
  function transform(i,value) {
    if (serialized !== workspace.shape_source()) {
      sync();
      return hint('The model changed. Try the transform again.');
    }
    try {
      workspace.edit_shape(transformedSource(i,value), Boolean(proposal), selected, tool === 'Scale' ? value : 1);
      sync();
    } catch (error) {
      select(selected);
      hint(String(error));
    }
  }
  function sync(id = selected) {
    revision = workspace.model_changes();
    serialized = workspace.shape_source();
    model = JSON.parse(serialized ?? 'null');
    if (sculptId && !pathTo(model,sculptId).length) sculptId = null;
    select(id);
  }
  function mode(value) {
    if (proposal && !value) { thread.hidden = false; return hint('Apply or discard the preview first.'); }
    modeling = value;
    workspace.model_mode(value);
    ui.toggleAttribute('data-modeling',value);
    press($('mode-model'),value);
    press($('mode-sculpt'),!value);
    crumb.parentElement.hidden = !model;
    showTree(false);
    select(selected);
    hint(value && !selected ? (model ? 'Click a part to edit  ·  Drag to orbit' : 'Describe a new model in chat to start a separate project.') : '', !model);
    input.placeholder = model ? 'Ask for a change…' : 'Describe a new model…';
  }
  $('mode-model').onclick = () => mode(true);
  $('mode-sculpt').onclick = () => mode(false);
  $('sculpt-this-part').onclick = () => {
    if (!selected || proposal) return;
    mode(false);
    chooseSculpt(selected);
  };
  target.onclick = () => select();
  crumb.onclick = () => showTree(tree.hidden);
  for (const button of editor.querySelectorAll('[data-tool]')) {
    button.onclick = () => { tool = button.dataset.tool; select(selected); };
  }
  canvas.addEventListener('pointerdown', e => {
    showTree(false);
    if (!proposal && !pending) thread.hidden = true;
    pressPoint = modeling && e.button === 0 && e.isPrimary && !e.shiftKey ? e : null;
  });
  canvas.addEventListener('pointerup', e => {
    if (!pressPoint || !modeling || !model || e.pointerId !== pressPoint.pointerId) return;
    if (Math.hypot(e.clientX-pressPoint.clientX, e.clientY-pressPoint.clientY) < 5) {
      const rect = canvas.getBoundingClientRect();
      const hit = workspace.pick_part(e.clientX-rect.left, e.clientY-rect.top);
      if (hit) select(...JSON.parse(hit));
      else select();
    }
    pressPoint = null;
  });
  editor.addEventListener('keydown', e => {
    if (e.target.matches('input')) {
      e.stopPropagation();
      if (e.key === 'Escape') e.target.blur();
    }
  });
  window.addEventListener('keydown', e => {
    if (e.key !== 'Escape' || !workspace || document.querySelector('dialog[open]')) return;
    if (!tree.hidden) showTree(false);
    else if (!thread.hidden) thread.hidden = true;
    else select();
  });

  function say(who,text) {
    const line = document.createElement('p');
    line.className = who;
    line.textContent = text;
    log.append(line);
    thread.hidden = false;
    log.scrollTop = log.scrollHeight;
    return line;
  }
  function chatState() {
    preview.hidden = !proposal;
    $('agent-send').disabled = !!pending;
    $('agent-apply').disabled = $('agent-discard').disabled = !!pending;
    input.placeholder = proposal ? 'Refine preview…' : model ? 'Ask for a change…' : 'Describe a new model…';
    $('chat-toggle').classList.toggle('has-update', !!proposal || !!pending);
  }
  $('chat-toggle').onclick = () => {
    if (!log.children.length) say('note','Select a part or describe a change. Codex receives the model, selection and recent chat when you send.');
    else thread.hidden = !thread.hidden;
  };
  $('chat-collapse').onclick = () => thread.hidden = true;
  input.onfocus = () => {
    showTree(false);
    if (log.children.length) thread.hidden = false;
  };
  $('agent-form').onsubmit = async e => {
    e.preventDefault();
    const request = input.value.trim();
    if (!request || pending || busy()) return;
    showTree(false);
    const token = pending = new AbortController();
    const selection = selected ?? null, original = workspace.shape_source();
    const context = {model:source() ?? proposal, selection, request, preview:!!proposal, history:messages.slice(-6)};
    say('user', (selected ? title(selected) + ' · ' : '') + request);
    const waiting = say('note','Thinking…');
    input.value = '';
    input.blur();
    chatState();
    try {
      if (!['127.0.0.1', 'localhost'].includes(location.hostname)) throw Error('Start scripts/agent_editor.py and open the local editor to chat.');
      const response = await fetch('/api/propose', {method:'POST', headers:{'Content-Type':'application/json'},
        body:JSON.stringify(context), signal:token.signal});
      if (!response.headers.get('content-type')?.includes('application/json')) throw Error('Chat needs the local editor. Run python3 scripts/agent_editor.py.');
      const {message,edits,error} = await response.json();
      if (!response.ok) throw Error(error || 'Codex is unavailable.');
      if (pending !== token) return;
      waiting.remove();
      say('agent',message);
      messages.push({request, selection, message});
      if (!edits.length) return;
      const next = proposedModel(context.model, edits);
      await settled();
      if (pending !== token) return;
      if (busy() || workspace.shape_source() !== original) throw Error('The model changed. Send again to update the proposal.');
      if (original) {
        mode(true);
        workspace.edit_shape(JSON.stringify(next),true);
        proposal = next;
        sync();
        if (!selected && edits[0].id) select(edits[0].id);
      } else {
        const pixels = await window.sdfShapes.render(next,{size:image.width,view:'three-quarter'});
        if (pending !== token) return;
        image.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(pixels.buffer), image.width),0,0);
        proposal = next;
      }
      image.hidden = !!original;
      $('agent-apply').textContent = original ? 'Apply' : 'Create project';
      say('note',original ? 'Preview · Adjust with the handles before applying.' : 'Opens as a new project. Your sculpture stays saved.');
    } catch (error) {
      if (pending !== token) return;
      waiting.remove();
      say('note',error.message ?? String(error));
      input.value = request;
    } finally {
      if (pending === token) { pending = null; chatState(); }
    }
  };
  async function finish(apply) {
    if (!proposal || pending || busy()) return;
    try {
      if (model) workspace.finish_preview(apply);
      else if (apply) return await window.sdfShapes.create(proposal,{name:'Codex model'});
      proposal = null;
      sync();
      messages.at(-1).outcome = apply ? 'Applied' : 'Discarded';
      say('note',messages.at(-1).outcome);
      chatState();
      thread.hidden = true;
      hint(apply ? 'Applied  ·  Undo with Z' : 'Preview discarded');
    } catch (error) { say('note', String(error)); }
  }
  $('agent-apply').onclick = () => finish(true);
  $('agent-discard').onclick = () => finish(false);

  setInterval(() => {
    if (workspace && !busy() && revision !== workspace.model_changes()) {
      // Brush undo/redo changes the worker snapshot even when the part
      // tree and the numeric input currently being edited stay identical.
      revision = workspace.model_changes();
      if (workspace.shape_source() !== serialized) sync();
      else if (modeling && selected) prepareSelection();
    }
    const notice = workspace?.take_sculpt_notice();
    if (notice) hint(notice);
  },120);

  return {open(viewer, id, reopened) {
    if (project === id && !reopened) return;
    warpJob = warpRequest = undefined;
    partPlanner.cancel();
    brickJob = undefined;
    brickPlanner.cancel();
    workspace = viewer;
    project = id;
    pending?.abort();
    pending = proposal = selected = pressPoint = sculptId = null;
    input.value = '';
    log.replaceChildren();
    messages.length = 0;
    expanded.clear();
    thread.hidden = true;
    editor.hidden = false;
    sync();
    mode(Boolean(model) && new URL(location.href).searchParams.get('mode') !== 'sculpt');
    chatState();
  }};
}
