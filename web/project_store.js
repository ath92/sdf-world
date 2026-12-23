// Documents and thumbnails share a transaction, but listing the library
// never reads any model bytes. A remote store can implement this same API.
export class BrowserProjects {
  async connection() {
    if (!this.pending) {
      this.pending = new Promise((resolve, reject) => {
        const request = indexedDB.open('sdf-world-projects', 1);
        request.onupgradeneeded = () => {
          request.result.createObjectStore('library', { keyPath: 'id' });
          request.result.createObjectStore('models');
        };
        request.onsuccess = () => {
          const db = request.result;
          db.onversionchange = () => { db.close(); this.pending = null; };
          resolve(db);
        };
        request.onerror = () => reject(request.error);
      }).catch(error => { this.pending = null; throw error; });
    }
    return this.pending;
  }

  async list() {
    const db = await this.connection();
    const items = await read(db.transaction('library').objectStore('library').getAll());
    return items.sort((a, b) => b.updated - a.updated);
  }

  async load(id) {
    const db = await this.connection();
    const tx = db.transaction(['library', 'models']);
    const [item, data] = await Promise.all([
      read(tx.objectStore('library').get(id)), read(tx.objectStore('models').get(id)),
    ]);
    if (!item || !data) throw new Error('This sculpture is no longer available.');
    return { ...item, data };
  }

  async save({ data, ...item }) {
    const next = { ...item, revision: item.revision + 1, updated: Date.now() };
    await this.write(item, (library, models) => {
      library.put(next);
      models.put(data, item.id);
    });
    return next;
  }

  delete(item) {
    return this.write(item, (library, models) => {
      library.delete(item.id);
      models.delete(item.id);
    });
  }

  async write(item, update) {
    const db = await this.connection();
    return new Promise((resolve, reject) => {
      const tx = db.transaction(['library', 'models'], 'readwrite');
      const library = tx.objectStore('library');
      const current = library.get(item.id);
      current.onsuccess = () => {
        if ((current.result?.revision ?? 0) !== item.revision) {
          reject(new Error('This project changed in another tab. Export a copy to keep your edits.'));
          tx.abort();
          return;
        }
        update(library, tx.objectStore('models'));
      };
      tx.oncomplete = () => resolve();
      tx.onabort = () => reject(tx.error ?? new Error('The project could not be saved.'));
    });
  }
}

function read(request) {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

// Sparse deformation bricks contain many zero samples. Compress outside the
// Wasm frame loop and bound the expanded size before passing files to Wasm.
const maxBytes = 256 * 1024 * 1024;
export async function packModel(words) {
  const data = new Blob([words]);
  if (data.size < 65536 || !globalThis.CompressionStream) return { data };
  const compressed = await new Response(data.stream().pipeThrough(new CompressionStream('gzip'))).blob();
  return compressed.size < data.size ? { data: compressed, encoding: 'gzip' } : { data };
}

export async function unpackModel({ data, encoding }) {
  if (!data) return new Uint32Array();
  if (encoding === 'gzip') {
    const reader = data.stream().pipeThrough(new DecompressionStream('gzip')).getReader();
    const chunks = [];
    let size = 0;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      size += value.byteLength;
      if (size > maxBytes) {
        await reader.cancel();
        throw new Error('The sculpture exceeds 256 MiB.');
      }
      chunks.push(value);
    }
    data = new Blob(chunks);
  }
  if (!data.size || data.size > maxBytes || data.size % 4) throw new Error('Invalid sculpt payload.');
  return new Uint32Array(await data.arrayBuffer());
}

// SDFWORLD, little-endian JSON byte length, UTF-8 manifest and SDF1 or SDF2 words.
// Import creates a new local identity. Never trust a file to select a DB key.
const magic = 'SDFWORLD';
export function projectFile({ name, scene, background, view, data, encoding }) {
  const header = new TextEncoder().encode(JSON.stringify({ version: 1, name, scene, background, view, encoding }));
  const size = new DataView(new ArrayBuffer(4));
  size.setUint32(0, header.length, true);
  return new Blob([magic, size, header, data], { type: 'application/octet-stream' });
}

export async function readProject(file) {
  const invalid = () => new Error('Invalid or incomplete .sdfworld file.');
  if (file.size < 12 || file.size > maxBytes + 16396) throw invalid();
  const prefix = await file.slice(0, 12).arrayBuffer();
  const start = 12 + new DataView(prefix).getUint32(8, true);
  if (new TextDecoder().decode(prefix.slice(0, 8)) !== magic || start > 16396 ||
      start >= file.size) throw invalid();
  let meta;
  try { meta = JSON.parse(await file.slice(12, start).text()); } catch { throw invalid(); }
  if (meta?.version !== 1) throw new Error('Unsupported .sdfworld version.');
  const { name, scene, background, view, encoding } = meta;
  if (encoding !== undefined && encoding !== 'gzip') throw invalid();
  if (typeof name !== 'string' || !name.trim() || name.length > 80 ||
      typeof scene !== 'string' || !Array.isArray(view) || view.length !== 17 ||
      !view.every(Number.isFinite) || (background != null &&
      (!Number.isInteger(background) || background < 0 || background > 0xffffff))) throw invalid();
  return { name: name.trim(), scene, background, view, encoding, data: file.slice(start) };
}
