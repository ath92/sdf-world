const axes = ['X', 'Y', 'Z'];
const dot = (a, b) => a.reduce((sum, n, i) => sum + n * b[i], 0);
const clamp = (x, min, max) => Math.min(max, Math.max(min, x));

// Project with the same basis as Workspace.pick_part. Only redraw when the
// presented camera or edit changes. Keep handles usable on tiny features.
export function installGizmo(svg, commit, preview) {
  let state, frame, lastCamera, drag, handles, updateCopies;
  const label = svg.nextElementSibling;
  function update(next) {
    cancelAnimationFrame(frame);
    if (drag) state.workspace.cancel_transform();
    lastCamera = drag = null;
    label.hidden = true;
    svg.replaceChildren();
    state = next;
    if (state) draw();
  }
  function draw() {
    frame = requestAnimationFrame(draw);
    if (drag?.dirty) {
      drag.dirty = false;
      preview(drag.i, drag.value, drag.timestamp);
    }
    const { workspace, copies, instance, path, tool, axis } = state;
    const active = copies[instance];
    const c = workspace.model_camera();
    const key = [innerWidth, innerHeight, ...c].join();
    if (key === lastCamera) return;
    lastCamera = key;
    const right = c.slice(3, 6), up = c.slice(6, 9), forward = c.slice(9, 12);
    const center = active.center.map((n,i) => n - c[i]);
    const depth = dot(center, forward);
    if (depth <= 0) return svg.replaceChildren();
    const unit = c[12] / depth;
    const x = innerWidth/2 + dot(center,right)*unit, y = innerHeight/2 - dot(center,up)*unit;
    const radius = clamp(active.size * unit/2 + 10, 44, 160);
    let shapes = '';
    handles = [];
    function handle(i, dx, dy, end) {
      handles.push({i, dx, dy, x, y, unit, radius});
      shapes += `<g data-handle="${i}" role="button" aria-label="${tool} ${axes[i]}">
        ${end}<circle cx="${dx}" cy="${dy}" r="19" fill="transparent" stroke="none"/></g>`;
    }
    if (tool === 'Move') {
      shapes = `<circle r="${radius}" class="part-halo"/>`;
      for (let i=0; i<3; i++) {
        const v = active.axes[i];
        const vx = dot(v, right) - dot(center,right)*dot(v,forward)/depth;
        const vy = -dot(v, up) + dot(center,up)*dot(v,forward)/depth;
        const length = Math.hypot(vx,vy);
        if (length < .08) continue;
        // Nested parts can project two parent axes onto the same line.
        // Stagger the handles along that line without rotating the drag axis.
        let reach = 65;
        while (handles.some(h => Math.hypot(h.dx-reach*vx/length,h.dy-reach*vy/length) < 39)) reach += 40;
        const dx = reach*vx/length, dy = reach*vy/length;
        const start = reach === 65 ? '0 0' : `${(reach-21)*vx/length} ${(reach-21)*vy/length}`;
        handle(i, dx, dy, `<path d="M${start} L${dx} ${dy}"/><circle cx="${dx}" cy="${dy}" r="12"/>
          <text x="${dx}" y="${dy+4}">${axes[i]}</text>`);
        handles.at(-1).unit *= length;
      }
    } else if (tool === 'Rotate') {
      const r = Math.max(54,radius), angle = (active.reflected ? -1 : 1)*path.at(-1).rotate[axis]*Math.PI/180 - Math.PI/4;
      const dx = r*Math.cos(angle), dy = r*Math.sin(angle);
      handle(axis,dx,dy,`<circle r="${r}" fill="none"/><circle r="${r}" fill="none" stroke="transparent" stroke-width="26"/>
        <path d="M0 0L${dx} ${dy}"/><circle cx="${dx}" cy="${dy}" r="10"/>`);
    } else {
      const r = radius*.76;
      shapes = `<rect x="${-r}" y="${-r}" width="${2*r}" height="${2*r}" rx="7" class="part-halo"/>`;
      handle(0,r,-r,`<path d="M0 0 L${r} ${-r}"/><rect x="${r-9}" y="${-r-9}" width="18" height="18" rx="4"/>`);
    }
    // A linked copy is a visual guide only. Do not steal pointer events
    // from the active axes when the two projections overlap.
    const linked = copies.filter(copy => copy !== active);
    svg.innerHTML = linked.map(() => `<g class="part-linked" aria-hidden="true">
      <circle class="part-halo"/><circle r="4"/></g>`).join('') + `<g transform="translate(${x} ${y})"><g class="part-guide">${shapes}<circle r="6"/></g></g>`;
    const markers = svg.querySelectorAll('.part-linked');
    updateCopies = (axis = 0, offset = 0, factor = 1) => {
      markers.forEach((g, i) => {
        const copy = linked[i];
        const p = copy.center.map((v,j) => v-c[j]+copy.axes[axis][j]*offset);
        const z = dot(p, forward);
        g.style.display = z > 0 ? '' : 'none';
        if (z <= 0) return;
        const u = c[12]/z;
        g.setAttribute('transform', `translate(${innerWidth/2+dot(p,right)*u} ${innerHeight/2-dot(p,up)*u})`);
        g.firstElementChild.setAttribute('r', clamp(copy.size*u/2+10,44,160)*factor);
      });
    };
    updateCopies();
  }
  svg.onpointerdown = e => {
    const target = e.target.closest('[data-handle]');
    if (!target || drag || e.button !== 0) return;
    const handle = handles.find(h => h.i === Number(target.dataset.handle));
    drag = {...handle, pointer:e.pointerId, startX:e.clientX, startY:e.clientY};
    svg.setPointerCapture(e.pointerId);
    e.preventDefault();
  };
  svg.onpointermove = e => {
    if (!drag || drag.pointer !== e.pointerId) return;
    const {x,y,dx,dy,i,startX,startY,unit} = drag;
    const {tool,path} = state;
    const along = ((e.clientX-startX)*dx + (e.clientY-startY)*dy) / Math.hypot(dx,dy);
    let transform, suffix = '';
    if (tool === 'Move') {
      drag.value = path.at(-1).center[i] + along/unit;
      updateCopies(i, along/unit);
      const length = Math.hypot(dx,dy);
      transform = `translate(${along*dx/length} ${along*dy/length})`;
    } else if (tool === 'Scale') {
      drag.value = Math.max(.01, 1 + along/Math.hypot(dx,dy));
      updateCopies(i, 0, drag.value);
      transform = 'scale(' + drag.value + ')';
      suffix = '×';
    } else {
      const a = Math.atan2(e.clientY-y, e.clientX-x) - Math.atan2(startY-y,startX-x);
      const degrees = Math.atan2(Math.sin(a),Math.cos(a))*180/Math.PI;
      drag.value = path.at(-1).rotate[i] + (state.copies[state.instance].reflected ? -degrees : degrees);
      transform = 'rotate(' + degrees + ')';
      suffix = '°';
    }
    svg.querySelector('.part-guide')?.setAttribute('transform', transform);
    drag.timestamp = e.timeStamp;
    drag.dirty = true;
    label.hidden = false;
    label.style.left = clamp(e.clientX+18, 8, innerWidth-100)+'px';
    label.style.top = Math.max(8, e.clientY-45)+'px';
    label.textContent = (tool === 'Scale' ? '' : axes[i]+' ') + Number(drag.value.toFixed(3)) + suffix;
  };
  svg.onpointerup = e => {
    if (drag?.pointer !== e.pointerId) return;
    svg.onpointermove(e);
    const {i, value, startX, startY} = drag;
    update(state);
    if (Number.isFinite(value) && Math.hypot(e.clientX-startX,e.clientY-startY)>2) commit(i,value);
  };
  function cancel() {
    if (drag) update(state);
  }
  svg.onlostpointercapture = svg.onpointercancel = cancel;
  window.addEventListener('blur', cancel);
  window.addEventListener('keydown', e => {
    if (drag && e.key === 'Escape') {
      e.stopPropagation();
      cancel();
    }
  }, true);
  return update;
}
