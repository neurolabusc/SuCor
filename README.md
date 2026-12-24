# DIPY’s SuCor in C and WebAssembly

Sreekar Chigurupati and Eleftherios Garyfallidis developed SuCor to correct susceptibility distortion in echo-planar MRI using images acquired with opposite phase encoding. **The [DIPY team's Python implementation](https://github.com/dipy/dipy/pull/4343) is the reference.** If you use this port in your research, please [cite SuCor and DIPY](#reference).

This repository ports DIPY's susceptibility, eddy-current and motion correction routines to C99. The goal is to reproduce DIPY's results across devices with few dependencies. You can run the port natively or in a browser through WebAssembly. Neither requires a Python installation.

## Native quick start

Building the command-line tool requires Make, a GNU99-compatible C compiler, pthreads, libm and zlib development files. On macOS, the first build instead fetches and builds zlib-ng, which needs Git, CMake and a network connection. `make ZLIB=-lz` uses the system zlib.

```bash
make                                                              # builds bin/sucor
./bin/sucor --version                                             # SuCor and reference DIPY versions
./bin/sucor PA_dwi.nii.gz AP_dwi.nii.gz --eddy --out_dir out      # diffusion
./bin/sucor PA_epi.nii.gz AP_epi.nii.gz --bold_file bold.nii.gz   # fMRI with a spin-echo fieldmap pair
./bin/sucor eddy dwi.nii.gz dwi.bval dwi.bvec                     # one series, without a pair
./bin/sucor --help
./bin/sucor eddy --help
```

Phase-encoding axis, polarity and readout times come from BIDS sidecars, else from options. Corrected series keep the datatype of their input, with a new scale factor. 64-bit types, `--float` and `sucor eddy` write float32. Existing files are replaced only with `--force`, and inputs never. `--uncertainty` adds maps of where the result can be trusted.

For field estimation, SuCor first scales the second reference to match the first reference’s total positive signal. It then estimates a smooth gain map after alignment. These adjustments affect the fit and leave the source series on their original intensity scales. `--skip_harmonize_gain` (C option `gain = 0`, JavaScript `gain: false`) disables both steps.

Paired `--eddy` requires two 4D series. Each reference averages the volumes with b-values strictly below the minimum across both series plus 100 s/mm². Unscaled float32 inputs accumulate in float32 to match DIPY.

Like DIPY, it does not replace outlier slices or correct motion within a volume, which FSL `eddy` can. Images whose sidecars give the same polarity are refused.

Prefer `--eddy` with a pair to `sucor eddy` alone. Without a field, motion estimates can be unstable: on the DiffusionBench `dwi` data, DIPY's own move by 3.6 mm when its random voxel sample changes, and this port's do too.

## Browser demo

Run `cd html && bun install && bun run dev` and open [localhost:8092](http://localhost:8092/).
The dev and build scripts fetch the 5 MiB DiffusionBench example if `benchmark/data/quick` is missing. Vite serves the samples locally. The local demo uses [@dipy/sucor](https://www.npmjs.com/package/@dipy/sucor).
The hosted demo (`.github/workflows/pages.yml`) runs the module built from this repository instead. The npm version is pinned to `0.2.0-rc.0`, which predates the intensity-gain fix of [DIPY PR #4393](https://github.com/dipy/dipy/pull/4393), so a local demo can differ from the native program when the two scans differ in intensity scale.
The demo accepts a single DWI, a DWI with a reverse b0, or two DWIs. Use single-file NIfTI-1 images and select less than 2 GiB of files at a time. For paired scans, set opposite phase encoding on the same grid and include a volume with b < 100 in each DWI. A single reverse reference with a supplied `.bval` needs one value in [0, 100). If supplied for both scans, readout times must agree within 1%. Select each DWI with its matching `.bval`, `.bvec` and optional `.json`, or choose their folder. Processing stays in the browser.

## Native builds and comparisons

### Reference implementation and precision

We compare each stage with [DIPY PR #4393](https://github.com/dipy/dipy/pull/4393) at commit [`93ce41b62`](https://github.com/dipy/dipy/commit/93ce41b625124f2f2379695b0bd3b6f9ae8700ea). Python typically stores floating-point numbers in double precision, which NumPy calls `float64`. DIPY's [SuCor implementation](https://github.com/dipy/dipy/blob/93ce41b625124f2f2379695b0bd3b6f9ae8700ea/dipy/align/sucor.py) uses `float64` for optimal transport and regularization and `float32` for initial alignment and field refinement.

The port also uses both precisions. It stores the displacement field in double precision and the diffusion series used for eddy correction in `float32`. Rounding can change when an iterative fit stops, so the [tests](#tests) compare final results with the variation between runs of the Python reference.

### Building and benchmarking

`make build/libsucor.so` builds the shared library for Python comparisons. `make release` builds the CLI, runs the unit tests and strips the executable in `build/release/`. On macOS the release target builds for Apple Silicon and Intel. See [release setup](RELEASING.md) for signing and publishing.

On x86-64 the baseline is SSE2. The default build selects AVX2 kernels at runtime when the CPU supports both AVX2 and FMA. Set `SUCOR_SIMD=sse2` when running the CLI to force the baseline. Keep the Makefile's `-ffp-contract=off` and avoid global AVX2 flags. The unit tests require bitwise agreement for Gaussian filtering and FFT output across vector widths. Under AVX2, the filtered-FFT dot product, cubic-spline resampling, the fluid and Charbonnier solvers, the Cholesky factorization and the eddy fits can round differently, because they change the summation order, use explicit FMA or, for the Charbonnier weights, a refined reciprocal square root. On ARM64, the native build also fuses the FFT, the initial alignment and the rigid fits, and refines a reciprocal square root for the Charbonnier weights. For a fixed SIMD setting, changing the thread count must preserve results.

The CLI buffers gzip reads and can compress output chunks in parallel while writing a single gzip member per `.nii.gz` file. Parallel writes stage up to 32 chunks of 2 MiB each and replace the destination only after closing a temporary file in the same directory. On POSIX these files start with owner-only permissions. Other outputs in the same run can already have been written if one fails. On macOS it links a pinned [zlib-ng](https://github.com/zlib-ng/zlib-ng), built by `scripts/zlib-ng.sh` in `build/zlib-ng-universal`, and `ZLIB=-lz` selects the system zlib. Elsewhere the system zlib is the default, and `ZLIBNG` points at a zlib-ng build directory containing the compatibility headers and `libz.a`. The objects are rebuilt when the choice changes.

To compare the two on Linux, with a zlib-ng checkout at `../zlib-ng`, CMake and Python with NumPy installed, run

```bash
cmake -S ../zlib-ng -B build/zlib-ng -DZLIB_COMPAT=ON -DBUILD_SHARED_LIBS=OFF
cmake --build build/zlib-ng
make B=build/system CLI=build/system/sucor ZLIB=-lz
make B=build/compat CLI=build/compat/sucor ZLIBNG=build/zlib-ng
test/fetch.sh quick
python3 test/bench_cli.py quick build/system/sucor build/compat/sucor --threads 16
```

On macOS, skip the two CMake commands and omit `ZLIBNG=build/zlib-ng`. On Linux and macOS, the script alternates build order and reports median elapsed time and maximum peak RSS over three runs per build by default. Timing includes paired `--eddy` file I/O. After each run it checks output filenames and SHA-256 hashes, decompressing gzip files first. Use the same SIMD setting for both builds. For the larger comparison, substitute `dwi` for `quick` in both commands.

### Historical x86-64 measurements

An earlier optimization pass based on `87817d9` timed paired `dwi --eddy` on EPYC Milan with GCC 16.2, 16 threads and automatic AVX2/FMA. Median elapsed time went from 4.51 to 4.16 s with zlib-ng and from 5.25 to 5.08 s with system zlib. Shared-VM noise was about 0.15 s. The system-zlib change is close to that noise level. These measurements predate further changes to the FFT, Gaussian filter, Charbonnier solver and eddy kernels.

### Historical performance on Apple M4 Pro

These timings predate the current DIPY pin and subsequent kernel changes. We ran paired `--eddy` correction on the [DiffusionBench](https://github.com/neurolabusc/DiffusionBench) `dwi` dataset (PA then AP, each 140 × 140 × 81 × 102) on macOS 27.3 with 48 GiB of RAM. The tables show median elapsed time and maximum memory use over three runs per configuration (five for the native program). RSS is the resident set size of the process. Memory figures use decimal GB.

The command-line timings include startup, reading compressed NIfTI files and writing compressed outputs. We used `make release` (Apple Clang 21, arm64, zlib-ng) and DIPY's `dipy_correct_sucor` at `eb5a21688` (Python 3.13).

| Program | Threads | End-to-end time | Peak RSS |
|---|---:|---:|---:|
| Native SuCor | 6 | 2.85 s | 1.98 GB |
| Native SuCor | 14 | 1.92 s | 1.91 GB |
| DIPY | 6 | 25.45 s | 6.58 GB |
| DIPY | 14 | 22.11 s | 6.51 GB |

For comparison, the separate DiffusionBench run of FSL `topup` + `eddy_metal` took 956 s.

We timed the WebAssembly `correct()` call in Node.js 26.13 with both images in memory. Peak Node.js RSS includes input loading, JavaScript arrays and the WASM heap. These runs predate the gain fix and the latest kernel changes.

| WebAssembly threads | In-memory time | Peak Node.js RSS | Peak WASM heap |
|---:|---:|---:|---:|
| 1 | 17.96 s | 4.06 GB | 1.18 GB |
| 8 | 3.28 s | 4.24 GB | 1.36 GB |

## Library

`src/sucor.h` works on buffers: no files, no messages. On x86-64, `sc_simd(-1)` reports whether AVX2 and FMA are active. `sc_simd(0)` forces SSE2 process-wide and `sc_simd(1)` restores automatic selection.

For the browser, `make wasm` fills `build/wasm`; `sucor.js` describes the one function it exports, and `worker.js` runs it off the main thread. `make wasm THREADS=1` needs a cross-origin isolated page.

With Emscripten installed, run `npm pack` to build both variants. Install the resulting tarball in your application with `npm install /path/to/dipy-sucor-0.2.0.tgz`. Use a module worker for large images.

```js
import { correct } from "@dipy/sucor"
// dim is [x, y, z], affine is a row-major 4 x 4 matrix in mm.
const result = await correct({ dim, affine, peAxis: 1, plus: { data: pa }, minus: { data: ap } })
```

`plus` and `minus` name the first and second scan in input order, not the sign of their phase encoding, and the field is relative to `plus`.

For one DWI, pass `plus: { data, nt }` and `eddy: { plus: { bvals, bvecs } }`. Omit `minus` for motion and eddy correction alone. Supply `minus: { data: reverseB0 }` to estimate the field from the low-b mean and one opposite reference. Both forms return `plus`, `bvecsPlus` and `affines` (N × 16). For two DWIs include `minus.nt` and `eddy.minus` as well.

Pass typed arrays in NIfTI order. Import from `@dipy/sucor/threaded` for multiple threads and set `threads` in the job. Each entry also exports a worker at its `/worker.js` subpath. Serve the worker, JS and WASM files together. Budget for the input and float32 output arrays in addition to the WASM heap.

`make WEBGPU=1 WGPU=<folder of wgpu-native>` adds `--device webgpu`. This experimental native backend handles Stage 4.

## Tests

On x86-64 with AVX2 and FMA, `make test` runs both SIMD modes. The Python library checks use automatic dispatch in `build/libsucor.so` (override the path with `SUCOR_LIB`). The `SUCOR_SIMD` environment variable affects only the CLI.

The native unit tests, sanitizer targets and Node tests need no datasets. Build the CLI with `make` before running `test/cli.py`. The parity target builds the shared library used by the envelope checks.

| Command | Checks |
|---|---|
| `make test` | recovery of known distortions, invariants, independence of the thread count |
| `make ubsan-test`, `asan-test`, `tsan-test` | the same, instrumented |
| `make wasm-test` | unit tests in Node with Emscripten. Run `test/browser.html` separately for the browser worker |
| `make parity PARITY="eddy quick"` | eddy stages against DIPY on shared inputs |
| `benchmark/ref/env/bin/python test/envelope.py [eddy] quick` | the whole pipeline against the spread of DIPY's own results |
| `benchmark/ref/env/bin/python test/cli.py` | files, sidecars and options against DIPY's workflows |

The last three need a local DIPY clone containing commit `93ce41b62` and a Python 3.12+ virtual environment with DIPY's build and runtime dependencies. Run these commands from the SuCor root, replacing `../dipy` with your clone's path.

```bash
git -C ../dipy fetch https://github.com/dipy/dipy.git 93ce41b625124f2f2379695b0bd3b6f9ae8700ea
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
"$P" test/parity.py uncertainty quick dwi
"$P" test/parity.py eddy quick dwi
"$P" test/envelope.py quick
"$P" test/envelope.py eddy quick
"$P" test/cli.py 0 1 2
```

### What has been checked

On x86-64 Linux, the working tree based on `87817d9` passed stage and standalone eddy parity on `quick` and `dwi` against DIPY `93ce41b62`, uncertainty and both envelopes on `quick`, and CLI phantoms on all three axes. Paired `quick --eddy` output matched at 1 and 16 threads within each of SSE2 and automatic AVX2 dispatch. GCC, Clang, LTO, zlib-ng and the ASan, UBSan and TSan unit suites passed.

### Remaining coverage gaps

- Add real acquisitions with phase encoding along `i` and `k`. Real-data checks cover `j` only.
- Compare WebAssembly eddy output directly with DIPY. The existing comparison uses the native C program.
- Run the demo in the Safari application. We checked Chrome. An external reviewer reports that paired correction completes in Playwright's WebKit and Firefox.
- Run the threaded build in a browser. The packed module is tested in Node, while `test/browser.html` and the demo use one thread.
- Convert DICOM files successfully in the browser demo.
- Run full `dwi` uncertainty and repeat the paired motion envelope below. Rerun ARM64 (including Apple M1 without SME), WebAssembly and CI after the latest changes. Earlier ARM64 and wasm32 syntax checks with stub headers do not establish runtime coverage.
- An earlier paired `test/envelope.py eddy dwi` run failed its motion check with a ratio of 1.49 against a limit of 1.25. The check also failed before the ARM64 optimization. An external reviewer measured 0.00112 mm RMS between C and DIPY on identical input, and found that unperturbed DIPY exceeds the same limit against its perturbed runs.
- Browser WebGPU remains untested. The native WebGPU target alone cannot establish browser coverage.

## Reference

Sreekar Chigurupati and Eleftherios Garyfallidis. [SuCor: Susceptibility Distortion Correction via Parameter-Free and Self-Regularized Optimal Transport](https://arxiv.org/abs/2603.16758). arXiv:2603.16758, 2026.

Eleftherios Garyfallidis et al. [DIPY, a library for the analysis of diffusion MRI data](https://doi.org/10.3389/fninf.2014.00008). *Frontiers in Neuroinformatics* 8, 2014.
