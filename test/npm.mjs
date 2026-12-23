import assert from "node:assert/strict";
import { access } from "node:fs/promises";
import { correct } from "@niivue/sucor";
import { correct as threaded } from "@niivue/sucor/threaded";

const data = Uint8Array.from({ length: 8 ** 3 }, (_, i) => 1 + i % 13);
const pair = new Uint8Array(2 * data.length);
pair.set(data, data.length);
const job = {
  dim: [8, 8, 8], peAxis: 1, align: false, gain: false, refine: false,
  affine: [2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 1],
  plus: { data: pair, nt: 2 }, minus: { data }, b0: [1, 0]
};
for (const [run, worker] of [[correct, "@niivue/sucor/worker.js"], [threaded, "@niivue/sucor/threaded/worker.js"]]) {
  await access(new URL(import.meta.resolve(worker)));
  const result = await run({ ...job, threads: 2 });
  assert.deepEqual(result.plus, Float32Array.from(pair));
}
process.exit(0); // Emscripten keeps its pthread pool alive.
