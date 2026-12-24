let planner;
let memory;
self.onmessage = async ({ data }) => {
  try {
    if (typeof data === 'string') {
      // The planner reconstructs the base scene, so it needs the viewer's bundle version.
      const versionQuery = self.location.search;
      const { default: init, BrowserPlanner } = await import(`./pkg/sdf_web.js${versionQuery}`);
      const wasm = new URL(`./pkg/sdf_web_bg.wasm${versionQuery}`, import.meta.url);
      if (!memory) memory = (await init({ module_or_path: wasm })).memory;
      planner?.free();
      planner = new BrowserPlanner(data);
      self.postMessage('ready');
      return;
    }
    const started = performance.now();
    const [request, fields] = data;
    const result = planner.plan(request, fields);
    const timings = planner.last_timings();
    self.postMessage(
      [performance.now() - started, result, memory.buffer.byteLength, timings],
      [result.buffer],
    );
  } catch (error) {
    self.postMessage(String(error));
  }
};
