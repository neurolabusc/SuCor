# SuCor

Susceptibility, eddy-current and motion correction of echo-planar images from an opposite phase-encoding pair: the ground covered by FSL `topup` and `eddy`. A C99 port of SuCor [[SUCORREF]](#reference) in [DIPY](https://dipy.org) ([#4343](https://github.com/dipy/dipy/pull/4343)), targeting the behavior of DIPY commit `eb5a21688`. The native build needs Make, a GNU99-compatible C compiler, pthreads, libm and zlib development files. A WebAssembly build is also available.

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

Prefer `--eddy` with a pair to `sucor eddy` alone. Without a field, motion estimates can be unstable: on the DiffusionBench `dwi` data, DIPY's own move by 3.6 mm when its random voxel sample changes, and this port's do too.

## Native builds and comparisons

`make build/libsucor.so` builds the shared library for Python comparisons. `make release` builds the CLI, runs the unit tests and strips the executable in `build/release/`. On macOS the release target builds for Apple Silicon and Intel. See [release setup](RELEASING.md) for signing and publishing.

On x86-64 the baseline is SSE2. The default build selects AVX2 kernels at runtime when the CPU supports both AVX2 and FMA. Set `SUCOR_SIMD=sse2` when running the CLI to force the baseline. Keep the Makefile's `-ffp-contract=off` and avoid global AVX2 flags. The unit tests require bitwise agreement for Gaussian filtering and FFT output across vector widths. Under AVX2, the filtered-FFT dot product, cubic-spline resampling, the fluid and Charbonnier solvers, the Cholesky factorization and the eddy fits can round differently, because they change the summation order, use explicit FMA or, for the Charbonnier weights, a refined reciprocal square root. For a fixed SIMD setting, changing the thread count must preserve results.

The CLI buffers gzip reads and can compress output chunks in parallel while writing a single gzip member per `.nii.gz` file. To compare system zlib with optional [zlib-ng](https://github.com/zlib-ng/zlib-ng), point `ZLIBNG` at the build directory containing the compatibility headers and `libz.a`. Use separate object directories so Make recompiles the I/O code with the matching headers.

From the SuCor root, with a zlib-ng checkout at `../zlib-ng`, CMake and Python with NumPy installed, run

```bash
cmake -S ../zlib-ng -B build/zlib-ng -DZLIB_COMPAT=ON -DBUILD_SHARED_LIBS=OFF
cmake --build build/zlib-ng
make B=build/system CLI=build/system/sucor
make B=build/compat CLI=build/compat/sucor ZLIBNG=build/zlib-ng
test/fetch.sh quick
python3 test/bench_cli.py quick build/system/sucor build/compat/sucor --threads 16
```

On Linux and macOS, the script alternates build order and reports median elapsed time and maximum peak RSS over three runs per build by default. Timing includes paired `--eddy` file I/O. After each run it checks output filenames and SHA-256 hashes, decompressing gzip files first. Use the same SIMD setting for both builds. For the larger comparison, substitute `dwi` for `quick` in both commands.

### Historical measurements

The following project measurements predate the current SIMD changes, including the eight-lane AVX2 eddy kernels. They provide context for Mac and browser performance. Rerun the benchmark above for the current native build.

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

`src/sucor.h` works on buffers: no files, no messages. On x86-64, `sc_simd(-1)` reports whether AVX2 and FMA are active. `sc_simd(0)` forces SSE2 process-wide and `sc_simd(1)` restores automatic selection.

For the browser, `make wasm` fills `build/wasm`; `sucor.js` describes the one function it exports, and `worker.js` runs it off the main thread. `make wasm THREADS=1` needs a cross-origin isolated page.

With Emscripten installed, run `npm pack` to build both variants. Install the resulting tarball in your application with `npm install /path/to/niivue-sucor-0.2.0.tgz`. Use a module worker for large images.

```js
import { correct } from "@niivue/sucor"
// dim is [x, y, z], affine is a row-major 4 x 4 matrix in mm.
const result = await correct({ dim, affine, peAxis: 1, plus: { data: pa }, minus: { data: ap } })
```

For one DWI, pass `plus: { data, nt }` and `eddy: { plus: { bvals, bvecs } }`. Omit `minus` for motion and eddy correction alone. Supply `minus: { data: reverseB0 }` to estimate the field from the low-b mean and one opposite reference. Both forms return `plus`, `bvecsPlus` and `affines` (N × 16). For two DWIs include `minus.nt` and `eddy.minus` as well.

Pass typed arrays in NIfTI order. Import from `@niivue/sucor/threaded` for multiple threads and set `threads` in the job. Each entry also exports a worker at its `/worker.js` subpath. Serve the worker, JS and WASM files together. Budget for the input and float32 output arrays in addition to the WASM heap.

`make WEBGPU=1 WGPU=<folder of wgpu-native>` adds `--device webgpu`. This experimental native backend handles Stage 4.

## Tests

The native unit tests, sanitizer targets and Node tests need no datasets. Build the CLI with `make` before running `test/cli.py`. The parity target builds the shared library used by the envelope checks.

| Command | Checks |
|---|---|
| `make test` | recovery of known distortions, invariants, independence of the thread count |
| `make ubsan-test`, `asan-test`, `tsan-test` | the same, instrumented |
| `make wasm-test` | unit tests in Node with Emscripten. Run `test/browser.html` separately for the browser worker |
| `make parity PARITY="eddy quick"` | eddy stages against DIPY on shared inputs |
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

For `quick` and `dwi`, `test/data.py` also checks `../DiffusionBench/<dataset>` when the corresponding directory under `benchmark/data/` is absent. For optional local pairs, link `PA.nii.gz` and `AP.nii.gz` under `benchmark/local/<name>/` (`drdwi`, `hbn` or `csi`). Include matching `.bval` and `.bvec` files for diffusion. Git ignores this directory.

## Validation gaps and next steps

Stage 2 targets bitwise agreement with DIPY. Float32 rounding can move DIPY's final field by roughly 0.03–0.06 voxels RMS. Use the envelope check for end-to-end field comparisons. For standalone eddy on `quick`, parity uses a shared voxel sample and reports the effect of independent sampling separately. For standalone `dwi`, the test compares against the spread across four independent DIPY runs because rigid fits can converge to distinct solutions.

After numerical changes, repeat the stage and pipeline checks with the pinned reference and run the CLI phantoms on all three phase-encoding axes. With both datasets available, run

```bash
make all build/libsucor.so
P=benchmark/ref/env/bin/python
"$P" test/parity.py quick dwi
"$P" test/parity.py uncertainty quick
"$P" test/parity.py eddy quick dwi
"$P" test/envelope.py quick
"$P" test/envelope.py eddy quick
"$P" test/cli.py 0 1 2
```

### Remaining coverage gaps

- Repeat the native suite on ARM64, rerun `make wasm-test` and `test/browser.html`, and run the full `test/parity.py uncertainty dwi` comparison on the current revision.
- Add real acquisitions with phase encoding along `i` and `k`. Real-data checks cover `j` only.
- Compare WebAssembly eddy output directly with DIPY. The existing comparison uses the native C program.
- Exercise the browser worker in Firefox and Safari. Browser WebGPU remains untested. The native WebGPU target alone cannot establish browser coverage.

## Reference

[SUCORREF] S. Chigurupati and E. Garyfallidis, "[SuCor: Susceptibility Distortion Correction via Parameter-Free and Self-Regularized Optimal Transport](https://arxiv.org/abs/2603.16758)", arXiv:2603.16758, 2026.
