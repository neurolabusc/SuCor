# SuCor in C

C99 port of DIPY's SuCor (`dipy.align.sucor`, `sucor_eddy`), pinned at DIPY `eb5a21688`. The aim is equivalent results at every stage, so follow DIPY, quirks included, and report its bugs upstream rather than fix them here.

## Layout

| Files | Role |
|---|---|
| `src/sucor.h` | public API: buffers in, buffers out |
| `src/sc_field.c`, `sc_fluid.c`, `sc_ot.c`, `sc_charb.c` | field: Stages 0-4 |
| `src/sc_apply.c`, `sc_apply.inc` | Stage 5, Jacobian, uncertainty |
| `src/sc_eddy.c`, `sc_eddy.inc`, `sc_eddy_avx2.inc` | GP prediction and optimization, rigid and eddy fits: four-lane baseline kernels (`sc_eddy.inc`), separate eight-lane AVX2 ones, SME GEMM on ARM with Clang |
| `src/sc_filt.c`, `sc_filt.inc`, `sc_simd.h`, `sc_linalg.c`, `sc_thread.c`, `fft.c`, `fft_lanes.inc` | numerics, vectors, thread pool, x86 dispatch (`sc_simd` in `sc_thread.c`), filtered FFT (`sc_fft_filter`, `sc_irfft3_filter`) |
| `src/sucor.c`, `sc_nii.c`, `nifti_io.c` | command line and files: the only place for messages and exit codes |
| `src/sc_webgpu.c`, `sucor_kernels.wgsl` | optional, experimental Stage 4 on the GPU |
| `wasm/` | browser library |

## Rules

- The library does no file I/O, prints nothing and returns `sc_status`. Validate input once, at the boundary, never in hot loops.
- Keep `-ffp-contract=off`: ties in Stage 2 and voxels on the border in the rigid fit hang on the last bit. Fuse only through `v4_fma` or explicit FMA intrinsics inside `SC_AVX2_FN`.
- x86: the baseline is SSE2. Functions marked `SC_AVX2_FN` run only where `sc_avx2()`; `SUCOR_SIMD=sse2` (CLI) or `sc_simd(0)` forces the baseline, whose outputs must stay bit-identical to scalar code. The Gaussian and the FFT give the same bits at every width (`make test` checks). Under AVX2 the eddy kernels, cubic-spline resampling (`sc_spline_affine`), the fluid SSD, the filtered-FFT dot product and the Charbonnier solver fuse multiply-adds, as `v4_fma` does on ARM, and the Cholesky groups sums differently; the Charbonnier weights use `rsqrtps` with two Newton steps. Compare such code with DIPY, not bitwise across modes.
- GCC spills vectors wider than 16 bytes when compiling for SSE2: use them only inside `SC_AVX2_FN`. Element-wise vector code must do the scalar operations in the same order, so that widths agree.
- Volumes are "PE-last" inside (`sc_load`, `sc_store`), NIfTI order outside: doubles for the field, float32 for the eddy series.
- Results must be bit-identical for any thread count, within one SIMD mode.
- In float32, never rebuild a signal by subtracting cumulative sums: their rounding looks like contrast on flat images (`sc_fit_eddy`).
- `gp_fit` follows L-BFGS-B step by step. The likelihood can have two minima, and another optimizer finds the wrong one.
- `test/csucor.py` mirrors the structs of `sucor.h` and `sc_core.h`: change them together.
- An input name with an extension is that file, never another of the same stem, and the files of a `.hdr`/`.img` pair must share their compression, as in nibabel (`nifti_io.c` differs from niimath here).
- Never read FSL or SPM source.

## Checks

`make test`, `ubsan-test`, `asan-test`, `tsan-test`, `wasm-test` need no data; `make test` runs both SIMD modes where AVX2 exists. Give sanitizer or zlib variants their own `B` and `CLI`. The comparisons with DIPY need `test/reference.sh` and local datasets (`test/data.py`); run them after any numerical change:

```bash
make build/libsucor.so; P=benchmark/ref/env/bin/python
$P test/parity.py [eddy|uncertainty] [dataset ...]   # stages, given the same input
$P test/envelope.py [eddy] quick                     # pipeline, against DIPY's own spread
$P test/cli.py [0 1 2]                               # program (bin/sucor), per PE axis
```

- The Python checks load `build/libsucor.so` (or `SUCOR_LIB`) in the automatic SIMD mode; `SUCOR_SIMD=sse2` reaches only the CLI. When changing eddy kernels, edit `sc_eddy.inc` and `sc_eddy_avx2.inc` together.
- `test/bench_cli.py quick|dwi BUILD... [--runs 3] [--threads 0]` times paired `--eddy` runs and fails unless decompressed outputs match: compare only builds that should agree (zlib against zlib-ng, same SIMD mode). Record dataset, hardware, compiler, threads, SIMD mode and zlib with any timing. `test/bench_eddy.py [libsucor.so]` times `sc_eddy_series` alone.
- Stage 2 matches DIPY bit for bit. The final field cannot: DIPY's own moves by 0.03-0.06 voxels rms after one rounding error in float32.
- Without a field, `sucor eddy` on `dwi` has rigid fits with two solutions about 3.5 mm apart. DIPY differs from itself by 7-8% rms there, so only that dataset is judged by DIPY's spread.
- The standalone eddy check in `parity.py` gives DIPY C's voxel sample. With their own samples, both programs vary by about 0.02-0.04 mm on `quick` and `drdwi`.
- Answers to audits: `audit_response.md` (git-ignored).
- Gaps: real data only with PE along `j` (`i`, `k` on phantoms); Firefox, Safari and WebGPU in a browser never run; WASM eddy compared with the native program, not with DIPY; ARM64, WASM and `parity.py uncertainty dwi` not rerun since the x86 SIMD changes.
- Tried and rejected for speed: single-precision Gaussian accumulation (field moves 0.071 voxels rms), smaller thread chunks and scanning for empty regions. The filtered FFT now combines the two axis-0 transforms in one pass. Profile again before ranking bottlenecks.
- x86 (EPYC Milan, 16 threads): DRAM bandwidth (40-65 GB/s) bounds the Charbonnier solver and the fluid loop; under AVX2 the Charbonnier weights are recomputed where used rather than streamed. Eddy rounds keep 16 threads 87% busy, each volume 12% slower than alone. `ZLIBNG=` halves the time to read gzip input.
- Write `.nii.gz` as one gzip member: `DecompressionStream` in browsers rejects several.
- `benchmark/envelope` caches DIPY's runs, not C's, in a folder per DIPY revision.
