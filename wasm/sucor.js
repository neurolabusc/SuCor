// sucor.js -- SuCor on typed arrays, for a web worker (see worker.js) or Node.
//
// An image is { data: TypedArray, nt, slope, inter } in NIfTI voxel order;
// reading NIfTI files is left to the host page.
import createModule from "./sucor_core.mjs";

const TYPES = new Map([
  [Uint8Array, 2], [Int8Array, 256], [Int16Array, 4], [Uint16Array, 512], [Int32Array, 8], [Uint32Array, 768],
  [Float32Array, 16], [Float64Array, 64],
]);
const ERRORS = ["", "invalid argument", "the images cannot be used: values must be finite, with signal", "out of memory"];
let ready;

/**
 * Corrects one DWI, an opposite phase-encoding pair, or fMRI with a fieldmap pair.
 * For one DWI use plus and eddy.plus only. An optional minus without eddy.minus
 * is a reverse b0 reference. Both single-DWI modes return affines (N x 16).
 *
 * job: { dim: [x, y, z], affine: 16 numbers (row-major, mm), peAxis: 0-2, plus, minus,
 *   b0: [i, j] volumes to estimate from,
 *   bold, boldSide: "plus" | "minus", boldJacobian,
 *   eddy: { plus: { bvals, bvecs }, minus: { bvals, bvecs }, rounds }  (bvecs: 3 x N),
 *   uncertainty, cubic, tau, refine, align, gain, fieldScale, threads }
 * returns { field, jacobian, motionMm, motionDeg, plus, minus | bold, bvecsPlus, bvecsMinus,
 *   compression, misfit, fieldSd, wasmBytes }, images as Float32Array.
 */
export async function correct(job, progress = () => {}) {
  const m = await (ready ??= createModule());
  const { dim, affine: A, plus, minus, bold, eddy } = job;
  const single = eddy && !eddy.minus;
  if ((!minus && !single) || (single && (bold || !eddy.plus || (minus?.nt ?? 1) !== 1))) throw new Error("invalid series combination");
  if (dim.length !== 3 || A.length !== 16) throw new Error("invalid geometry");
  const nv = dim[0] * dim[1] * dim[2];
  const vox = [0, 1, 2].map((j) => Math.hypot(A[j], A[4 + j], A[8 + j]));
  const held = new Set();
  const heap = (type) => new type(m.wasmMemory.buffer); // a new view each time: a thread may have grown the memory
  const alloc = (bytes) => {
    const p = bytes < 2 ** 32 ? m._malloc(bytes) >>> 0 : 0; // a size_t has 32 bits
    if (!p) throw new Error(ERRORS[3]);
    held.add(p);
    return p;
  };
  const release = (p) => { m._free(p); held.delete(p); };
  const put = (a) => {
    const p = alloc(a.byteLength);
    heap(Uint8Array).set(new Uint8Array(a.buffer, a.byteOffset, a.byteLength), p);
    return p;
  };
  const take = (p, n) => heap(Float32Array).slice(p / 4, p / 4 + n);
  const check = (status) => { if (status) throw new Error(ERRORS[status] ?? `status ${status}`); };
  // one series in WASM memory at a time
  const series = (img, volume) => {
    const type = TYPES.get(img.data.constructor), nt = img.nt ?? 1;
    if (!type || img.data.length !== nv * nt) throw new Error("image data do not match dim and nt");
    const scaled = Number.isFinite(img.slope) && img.slope !== 0;
    const data = volume === undefined ? img.data : img.data.subarray(volume * nv, (volume + 1) * nv);
    return [put(data), type, scaled ? img.slope : 1, scaled ? img.inter ?? 0 : 0, volume === undefined ? nt : 1];
  };
  const s = m._sw_new(...dim, ...vox, job.peAxis, job.tau ?? 1.5, +(job.refine ?? true), +(job.align ?? true), +(job.gain ?? true),
    job.fieldScale ?? 1, Math.min(job.threads ?? 1, navigator.hardwareConcurrency)); // more would wait for ever for a worker
  if (!s) throw new Error("invalid grid, or out of memory");
  try {
    const out = {}, side = +(!!bold && job.boldSide === "minus");
    if (minus) {
      const threshold = eddy && Math.min(...eddy.plus.bvals, ...(eddy.minus?.bvals ?? [])) + 100;
      [plus, minus].forEach((img, side) => {
        const b = eddy && [eddy.plus, eddy.minus][side]?.bvals;
        const vols = b ? Array.from(b.keys()).filter((i) => b[i] < threshold) : [job.b0?.[side] ?? 0];
        if (!vols.length || vols.some((v) => !Number.isInteger(v) || v < 0 || v >= (img.nt ?? 1))) throw new Error("no such b0 volume");
        for (const v of vols) {
          const h = series(img, v);
          check(m._sw_add(s, side, ...h, 0, v === vols.at(-1) ? vols.length : 0));
          release(h[0]);
        }
      });
      progress("estimating the field");
      check(m._sw_estimate(s));
      const [motionMm, motionDeg] = heap(Float64Array).subarray((m._sw_motion(s) >>> 0) / 8);
      Object.assign(out, { motionMm, motionDeg });
      const map = alloc(8 * nv);
      ["field", "jacobian", "compression"].forEach((name, k) => {
        if (k === 2 && !job.uncertainty) return;
        m._sw_map(s, k, side, map);
        out[name] = take(map, nv);
      });
      if (job.uncertainty) {
        progress("uncertainty");
        check(m._sw_uncertainty(s, +!!job.cubic, 8, map, map + 4 * nv));
        out.misfit = take(map, nv);
        out.fieldSd = take(map + 4 * nv, nv);
      }
      release(map);
    }
    const fix = (img, sd, jacobian, grad) => {
      const h = series(img), nt = h[4], o = alloc(4 * nv * nt);
      if (grad) {
        if (grad.bvals.length !== nt || grad.bvecs.length !== 3 * nt) throw new Error("gradients do not match the series");
        const bv = put(Float64Array.from(grad.bvals)), bd = put(Float64Array.from(grad.bvecs)), aff = put(Float64Array.from(A));
        const transforms = single ? alloc(16 * nt * 8) : 0;
        check(m._sw_eddy(s, sd, ...h, bv, bd, aff, eddy.rounds ?? 2, o, transforms));
        if (single) out.affines = heap(Float64Array).slice(transforms / 8, transforms / 8 + 16 * nt);
        out[sd ? "bvecsMinus" : "bvecsPlus"] = heap(Float64Array).slice(bd / 8, bd / 8 + 3 * nt);
        [bv, bd, aff].forEach(release);
      } else {
        check(m._sw_apply(s, sd, +!!job.cubic, +jacobian, ...h, o));
      }
      release(h[0]);
      const r = take(o, nv * nt);
      release(o);
      return r;
    };
    if (bold) {
      progress("correcting the fMRI series");
      out.bold = fix(bold, side, !!job.boldJacobian);
    } else {
      progress(single ? "correcting the DWI series" : "correcting the PE+ series");
      out.plus = fix(plus, 0, true, eddy?.plus);
      if (!single) {
        progress("correcting the PE- series");
        out.minus = fix(minus, 1, true, eddy?.minus);
      }
    }
    out.wasmBytes = m.wasmMemory.buffer.byteLength; // the heap never shrinks: this is its peak
    return out;
  } finally {
    held.forEach((p) => m._free(p));
    m._sw_free(s);
  }
}
