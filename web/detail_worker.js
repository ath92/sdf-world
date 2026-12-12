import init, { scan_cake_detail, scan_edited_detail } from './pkg/sdf_web.js';

self.onmessage = async ({ data: { scene, edits } }) => {
  try {
    await init();
    const result = edits ? scan_edited_detail(scene, edits) : scan_cake_detail(scene);
    self.postMessage(result, [result.buffer]);
  } catch (error) {
    self.postMessage(String(error));
  }
};
