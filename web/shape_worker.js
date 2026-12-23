// Run the same Wasm geometry as the editor in an isolated worker. Rendering
// trials and optimization never touch the live edit session or GPU atlas.
const version = self.location.search;
const ready = import('./sdf_web.js' + version).then(async api => {
  await api.default({ module_or_path: new URL('./sdf_web_bg.wasm' + version, import.meta.url) });
  return api;
});
self.onmessage = async ({ data: { id, op, args } }) => {
  try {
    const api = await ready;
    const value = api[op](...args);
    self.postMessage({ id, value }, ArrayBuffer.isView(value) ? [value.buffer] : []);
  } catch (error) {
    self.postMessage({ id, error: String(error) });
  }
};
