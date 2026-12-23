// worker.js -- new Worker("worker.js", { type: "module" }).
// Post { id, job } (see sucor.js); replies { id, progress } then { id, result } or { id, error }.
import { correct } from "./sucor.js";

self.onmessage = async ({ data: { id, job } }) => {
  try {
    const result = await correct(job, (progress) => self.postMessage({ id, progress }));
    self.postMessage({ id, result }, Object.values(result).filter(ArrayBuffer.isView).map((a) => a.buffer));
  } catch (e) {
    self.postMessage({ id, error: e.message });
  }
};
