# SuCor in C

C99 port of DIPY's SuCor (`dipy.align.sucor`, `sucor_eddy`), pinned at DIPY `eb5a21688`. The aim is equivalent results at every stage, so follow DIPY, quirks included, and report its bugs upstream rather than fix them here.

## Layout

| Files | Role |
|---|---|
| `src/sucor.h` | public API: buffers in, buffers out |
| `src/sc_field.c`, `sc_fluid.c`, `sc_ot.c`, `sc_charb.c` | field: Stages 0-4 |
| `src/sc_apply.c`, `sc_apply.inc` | Stage 5, Jacobian, uncertainty |
| `src/sc_eddy.c` | Gaussian process prediction and its optimizer, rigid and eddy fits |
| `src/sc_filt.c`, `sc_filt.inc`, `sc_simd.h`, `sc_linalg.c`, `sc_thread.c`, `fft.c` | numerics, vectors, thread pool |
| `src/sucor.c`, `sc_nii.c`, `nifti_io.c` | command line and files: the only place for messages and exit codes |
| `src/sc_webgpu.c`, `sucor_kernels.wgsl` | optional, experimental Stage 4 on the GPU |
| `wasm/` | browser library |

## Rules

- The library does no file I/O, prints nothing and returns `sc_status`. Validate input once, at the boundary, never in hot loops.
- Keep `-ffp-contract=off`: ties in Stage 2 and voxels on the border in the rigid fit hang on the last bit.
- Volumes are "PE-last" inside (`sc_load`, `sc_store`), NIfTI order outside: doubles for the field, float32 for the eddy series.
- Results must be bit-identical for any thread count.
- In float32, never rebuild a signal by subtracting cumulative sums: their rounding looks like contrast on flat images (`sc_fit_eddy`).
- `gp_fit` follows L-BFGS-B step by step. The likelihood can have two minima, and another optimizer finds the wrong one.
- `test/csucor.py` mirrors the structs of `sucor.h` and `sc_core.h`: change them together.
- An input name with an extension is that file, never another of the same stem, and the files of a `.hdr`/`.img` pair must share their compression, as in nibabel (`nifti_io.c` differs from niimath here).
- Never read FSL or SPM source.

## Checks

`make test`, `ubsan-test`, `asan-test`, `tsan-test`, `wasm-test` need no data. The comparisons with DIPY need `test/reference.sh` and local datasets (`test/data.py`); run them after any numerical change:

```bash
make build/libsucor.so; P=benchmark/ref/env/bin/python
$P test/parity.py [eddy|uncertainty] [dataset ...]   # stages, given the same input
$P test/envelope.py [eddy] quick                     # pipeline, against DIPY's own spread
$P test/cli.py [0 1 2]                               # program, per PE axis
```

- Stage 2 matches DIPY bit for bit. The final field cannot: DIPY's own moves by 0.03-0.06 voxels rms after one rounding error in float32.
- Without a field, `sucor eddy` on `dwi` has rigid fits with two solutions about 3.5 mm apart. DIPY differs from itself by 7-8% rms there, so only that dataset is judged by DIPY's spread.
- The standalone eddy check in `parity.py` gives DIPY C's voxel sample. With their own samples, both programs vary by about 0.02-0.04 mm on `quick` and `drdwi`.
- Answers to audits: `audit_response.md` (git-ignored).
- Gaps: real data only with PE along `j` (`i`, `k` on phantoms); Firefox, Safari and WebGPU in a browser never run; WASM eddy compared with the native program, not with DIPY.
- Tried and rejected for speed: single-precision Gaussian accumulation (field moves 0.071 voxels rms), smaller thread chunks, one pass for the FFT along axis 0, scanning for empty regions. Joint resampling is the largest remaining cost.
- Write `.nii.gz` as one gzip member: `DecompressionStream` in browsers rejects several.
- `benchmark/envelope` caches DIPY's runs, not C's, in a folder per DIPY revision.
