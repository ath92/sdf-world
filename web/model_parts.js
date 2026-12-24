// Pure operations shared by manual controls and structured Codex proposals.
// Authoring ids are stable across reordering. No code or DOM comes from the agent.
export function pathTo(model, id) {
  if (!id) return [];
  for (const part of model?.parts ?? []) {
    if (part.id === id) return [part];
    const children = pathTo(part, id);
    if (children.length) return [part, ...children];
  }
  return [];
}

export function scalePart(part, factor, child = false) {
  if (!Number.isFinite(factor) || factor <= 0) throw Error('Scale must be positive.');
  const scaled = vector => vector.map(n => n * factor);
  if (child && part.center) part.center = scaled(part.center);
  for (const key of ['radius', 'half_height', 'round', 'major', 'minor', 'blend']) {
    if (key in part) part[key] *= factor;
  }
  for (const key of ['a', 'b', 'half', 'radii']) if (part[key]) part[key] = scaled(part[key]);
  if (part.points) part.points = part.points.map(scaled);
  if (part.grid) part.grid.pitch = scaled(part.grid.pitch);
  for (const nested of part.parts ?? []) scalePart(nested, factor, true);
}

export function proposedModel(source, edits) {
  const next = structuredClone(source ?? {version: 1, parts: []});
  if (!Array.isArray(edits) || edits.length > 256) throw Error('Invalid edit list.');
  for (const {action, id, value} of edits) {
    const path = pathTo(next, id);
    const target = id === '' && action === 'append' ? next : path.at(-1);
    if (!target) throw Error('Unknown part ' + id);
    const data = JSON.parse(value);
    if (action === 'append' && target.parts) target.parts.push(data);
    else if (action === 'remove') {
      const parent = path.at(-2) ?? next;
      parent.parts.splice(parent.parts.indexOf(target), 1);
    } else if (action === 'scale') scalePart(target, data);
    else if (action === 'set' && data && typeof data === 'object' && !Array.isArray(data)) {
      for (const [key, val] of Object.entries(data)) {
        if (!['center','rotate','blend','mirror','op','grid','radius','half_height','round',
              'major','minor','half','radii','a','b','points'].includes(key)) {
          throw Error('Unsupported change to ' + key);
        }
        target[key] = val;
      }
    } else throw Error('Invalid operation on ' + id);
  }
  // Rust validates depth, unique ids, shape fields and world limits before display.
  return next;
}

export function parentAxis(path, index) {
  const v = [0, 0, 0];
  v[index] = 1;
  for (const parent of path.slice(0, -1).reverse()) {
    parent.rotate.forEach((angle, axis) => {
      const c = Math.cos(angle * Math.PI / 180), s = Math.sin(angle * Math.PI / 180);
      const a = (axis + 1) % 3, b = (axis + 2) % 3;
      [v[a], v[b]] = [c * v[a] - s * v[b], s * v[a] + c * v[b]];
    });
  }
  return v;
}
