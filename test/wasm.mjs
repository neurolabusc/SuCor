// The JavaScript API against the native program, on real files.
// usage: node wasm.mjs <PE+ stem> <PE- stem> [--eddy] [--threads n]     stems without .nii.gz
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { gunzipSync } from "node:zlib";
import { correct } from "../build/wasm/sucor.js";

const [a, b, ...flags] = process.argv.slice(2);
const eddy = flags.includes("--eddy"), threads = +(flags[flags.indexOf("--threads") + 1] ?? 1) || 1;
const ARRAYS = { 2: Uint8Array, 4: Int16Array, 16: Float32Array, 512: Uint16Array };

function nifti(path) {
  const buf = gunzipSync(readFileSync(path)), v = new DataView(buf.buffer, buf.byteOffset);
  const f = (o) => v.getFloat32(o, true), i = (o) => v.getInt16(o, true), n = [1, 2, 3, 4].map((k) => Math.max(i(40 + 2 * k), 1));
  const size = n[0] * n[1] * n[2] * n[3], T = ARRAYS[i(70)], at = buf.byteOffset + f(108);
  return { dim: n.slice(0, 3), nt: n[3], slope: f(112), inter: f(116), affine: [...Array(12).keys()].map((k) => f(280 + 4 * k)).concat(0, 0, 0, 1),
    data: new T(buf.buffer.slice(at, at + size * T.BYTES_PER_ELEMENT)) };
}
const numbers = (path) => readFileSync(path, "utf8").trim().split(/\s+/).map(Number);
const grad = (s) => ({ bvals: numbers(s + ".bval"), bvecs: numbers(s + ".bvec") });
const out = mkdtempSync(join(tmpdir(), "sucor"));
let bad = 0;
try {
  execFileSync("./bin/sucor", [a + ".nii.gz", b + ".nii.gz", "--pe_axis", "1", "--float", "--out_dir", out, ...(eddy ? ["--eddy"] : [])], { stdio: "ignore" });
  const plus = nifti(a + ".nii.gz"), minus = nifti(b + ".nii.gz"), t0 = performance.now();
  const r = await correct({ dim: plus.dim, affine: plus.affine, peAxis: 1, plus, minus, threads, eddy: eddy && { plus: grad(a), minus: grad(b), rounds: 2 } });
  console.log(`${((performance.now() - t0) / 1000).toFixed(1)} s, ${(r.wasmBytes / 2 ** 30).toFixed(2)} GB of WASM memory`);
  const compare = (name, x, y, limit, relative) => {
    const n = plus.dim[0] * plus.dim[1] * plus.dim[2], thr = 0.08 * r.plus.subarray(0, n).reduce((p, q) => Math.max(p, q));
    let s = 0, m = 0, c = 0;
    for (let i = 0; i < x.length; i++) if (r.plus[i % n] > thr) { s += (x[i] - y[i]) ** 2; m += y[i]; c++; }
    const e = Math.sqrt(s / c) / (relative ? m / c : 1);
    if (!(e <= limit) || x.length !== y.length) bad++;
    console.log(`  ${e <= limit ? "ok  " : "FAIL"} ${name}: rms ${e.toFixed(4)} (limit ${limit})`);
  };
  // the field's limit is the spread of DIPY's own runs, see envelope.py
  compare("field, voxels", r.field, nifti(join(out, "sucor_field.nii.gz")).data, 0.08);
  compare("PE+ series, relative", r.plus, nifti(join(out, "sucor_plus.nii.gz")).data, 0.08, true);
  compare("PE- series, relative", r.minus, nifti(join(out, "sucor_minus.nii.gz")).data, 0.08, true);
} finally {
  rmSync(out, { recursive: true });
}
process.exit(bad);
