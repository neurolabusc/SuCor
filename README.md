# SuCor

Susceptibility, eddy-current and motion correction of echo-planar images from an opposite phase-encoding pair: the ground covered by FSL `topup` and `eddy`. A C99 port of SuCor [[SUCORREF]](#reference) in [DIPY](https://dipy.org) ([#4343](https://github.com/dipy/dipy/pull/4343)), with the same options and equivalent results. It needs only zlib, and runs in the browser.

```bash
make                                                              # builds bin/sucor
./bin/sucor PA_dwi.nii.gz AP_dwi.nii.gz --eddy --out_dir out      # diffusion
./bin/sucor PA_epi.nii.gz AP_epi.nii.gz --bold_file bold.nii.gz   # fMRI with a spin-echo fieldmap pair
./bin/sucor eddy dwi.nii.gz dwi.bval dwi.bvec                     # one series, without a pair
./bin/sucor --help
./bin/sucor eddy --help
```

Phase-encoding axis, polarity and readout times come from BIDS sidecars, else from options. Corrected series keep the datatype of their input, with a new scale factor. 64-bit types, `--float` and `sucor eddy` write float32. Existing files are replaced only with `--force`, and inputs never. `--uncertainty` adds maps of where the result can be trusted.

Like DIPY, it does not replace outlier slices or correct motion within a volume, which FSL `eddy` can. Images whose sidecars give the same polarity are refused.

Prefer `--eddy` with a pair to `sucor eddy` alone. Without a field, motion estimates can be unstable: on the `dwi` data below, DIPY's own move by 3.6 mm when its random voxel sample changes, and this port's do too.

Run `make release` to build and test a stripped executable in `build/release/`. On macOS it runs on both Apple Silicon and Intel. See [release setup](RELEASING.md) for signing and publishing.

## Speed

M4 Pro, `dwi` of [DiffusionBench](https://github.com/neurolabusc/DiffusionBench): two series of 140 x 140 x 81 x 102, with `--eddy`.

| Program | Time | Peak memory |
|---|---|---|
| sucor, 6 threads | 3.6 s | 2.1 GB |
| sucor, 14 threads | 2.5 s | 2.0 GB |
| sucor, WebAssembly, 1 thread (without files) | 21 s | 1.3 GB |
| sucor, WebAssembly, 8 threads (without files) | 3.8 s | 1.4 GB |
| DIPY, 6 threads | 25.0 s | 6.6 GB |
| DIPY, 14 threads | 21.9 s | 6.5 GB |
| FSL `topup` + `eddy_metal`, as reported by DiffusionBench | 956 s | |

## Library

`src/sucor.h` works on buffers: no files, no messages. For the browser, `make wasm` fills `build/wasm`; `sucor.js` describes the one function it exports, and `worker.js` runs it off the main thread. `make wasm THREADS=1` needs a cross-origin isolated page.

With Emscripten installed, run `npm pack` to build both variants. Install the resulting tarball in your application with `npm install /path/to/niivue-sucor-0.2.0.tgz`. Use a module worker for large images.

```js
import { correct } from "@niivue/sucor"
// dim is [x, y, z], affine is a row-major 4 x 4 matrix in mm.
const result = await correct({ dim, affine, peAxis: 1, plus: { data: pa }, minus: { data: ap } })
```

For one DWI, pass `plus: { data, nt }` and `eddy: { plus: { bvals, bvecs } }`. Omit `minus` for motion and eddy correction alone. Supply `minus: { data: reverseB0 }` to estimate the field from the low-b mean and one opposite reference. Both forms return `plus`, `bvecsPlus` and `affines` (N × 16). For two DWIs include `minus.nt` and `eddy.minus` as well.

Pass typed arrays in NIfTI order. Import from `@niivue/sucor/threaded` for multiple threads and set `threads` in the job. Each entry also exports a worker at its `/worker.js` subpath. Serve the worker, JS and WASM files together. Besides the WASM heap (above, at most 4 GB), the page holds the input and float32 output arrays: 2 GB for `dwi`.

`make WEBGPU=1 WGPU=<folder of wgpu-native>` adds `--device webgpu`. It is experimental: on an M4 Pro it beats one CPU thread but not six.

## Tests

| Command | Checks |
|---|---|
| `make test` | recovery of known distortions, invariants, independence of the thread count |
| `make ubsan-test`, `asan-test`, `tsan-test` | the same, instrumented |
| `make wasm-test` | the same, in Node; `test/browser.html` runs the worker |
| `make parity PARITY="eddy quick"` | every stage against DIPY, given the same input |
| `benchmark/ref/env/bin/python test/envelope.py [eddy] quick` | the whole pipeline against the spread of DIPY's own results |
| `benchmark/ref/env/bin/python test/cli.py` | files, sidecars and options against DIPY's workflows |

The last three need a local DIPY clone containing commit `eb5a21688` and a Python 3.12+ virtual environment with DIPY's build and runtime dependencies. Run these commands from the SuCor root, replacing `../dipy` with your clone's path.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r ../dipy/requirements/build.txt -r ../dipy/requirements/default.txt
test/reference.sh ../dipy .venv
test/fetch.sh quick
make parity PARITY="eddy quick"
```

Rerun `test/reference.sh DIPY_CLONE VENV` after fixing any setup failure. The script builds the pinned version in `benchmark/ref/`.

`test/fetch.sh quick` (5 MiB) and `test/fetch.sh dwi` (152 MiB) try the NiiVue mirror, then a pinned [DiffusionBench](https://github.com/neurolabusc/DiffusionBench) revision. Files are verified against `test/benchmark.sha256` before installation in `benchmark/data/`.

For optional local pairs, link `PA.nii.gz` and `AP.nii.gz` under `benchmark/local/<name>/` (`drdwi`, `hbn` or `csi`). Include matching `.bval` and `.bvec` files for diffusion. Git ignores this directory.

DIPY's field changes by about 0.05 voxels rms when its input changes by one rounding error, because the refinement is chaotic. End to end, results are therefore compared with that spread, not voxel by voxel.

## Reference

[SUCORREF] S. Chigurupati and E. Garyfallidis, "[SuCor: Susceptibility Distortion Correction via Parameter-Free and Self-Regularized Optimal Transport](https://arxiv.org/abs/2603.16758)", arXiv:2603.16758, 2026.
