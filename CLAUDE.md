@AGENTS.md

## Build and validation

- Native builds, zlib-ng and the paired benchmark: [README.md](README.md#native-builds-and-comparisons). Open gaps: [README.md](README.md#validation-gaps-and-next-steps).

## Native audit, 2026-12-24

The review covered the working tree relative to `8579d63`, including the new kernel includes and CLI benchmark. Keep `src/fft_lanes.inc`, `src/sc_eddy.inc`, `src/sc_eddy_avx2.inc` and `test/bench_cli.py` with the changes when committing. No external `audit_temp.md` was present.

### Invariants to preserve

- Validate NIfTI rank before indexing dimension or pixel-size arrays. Text writers check the stream error flag and close status. Pool creation unwinds only the synchronization objects that initialized successfully.
- The Gaussian passes must use the actual axis. A halved PE dimension can be one, giving two axes unit stride. Charbonnier neighbor pointers start inside their arrays. Apply the PE shift at the point of indexing. A failed scratch allocation must reach the caller as `SC_ERR_MEM` before the solver reads any output.
- The eddy worker layout in `volume_ws_bytes` computes offsets and total bytes together before narrowing on 32-bit systems. The GP matrix guard protects signed indices and byte counts. Motion and eddy fitting reuse scratch sequentially.
- In AVX2 rigid fitting, widen each partial sum before horizontal addition. For identity motion, compute the field-shifted coordinate in double before converting the fraction to float. The regression at voxel 128 uses a displacement smaller than the spacing of float32 coordinates there.
- The Gaussian and transformed FFT arrays are checked bitwise. The filtered FFT dot product is a separate reduction and has a relative tolerance. The AVX2 Cholesky implementation groups operations differently. Check GP predictions with shared parameters and with fitted parameters against DIPY before changing it.

### Review follow-up

- Existing AVX2 code contains explicit FMA intrinsics beyond the portable `v4_fma` helper: `sc_eddy_avx2.inc`, `sc_charb.c`, the filtered-FFT dot in `fft.c`, `spline_task_avx2` in `sc_filt.c` and the SSD in `sc_fluid.c`. Keep automatic contraction disabled. Review those sites individually before extending or consolidating them, especially in the rigid fit and solver reductions.
- Keep specialized inner loops until profiling supports unification. Candidates for smaller refactors are the baseline eddy naming macros, shared geometry setup, named fluid scratch views and common trilinear row setup. Preserve reduction order and border decisions.
- See the README for real-data, platform and browser gaps. The README timings (M4 Pro) predate the SIMD changes, and no x86 timing of the current tree is recorded. Remeasure on an idle machine before a release comparison.

### Checks performed on Linux x86-64

- GCC and Clang native tests, GCC release, ASan, UBSan and TSan passed. Both SSE2 and AVX2 paths ran. A temporary fault-injection harness also forced failure at each of the three pthread initialization calls and at both PCG operator calls. Pool creation returned NULL and the solver returned `SC_ERR_MEM`.
- DIPY eddy parity passed on `quick` and `dwi`. Fitted GP prediction errors on the shared sample were 2.0e-7 and 1.8e-8 relative RMS. The standalone `dwi` series difference was 8.4% RMS, inside the 10% spread-based limit. Keep that distinction when reporting agreement.
- The `quick` field and eddy envelopes passed. The motion ratio of 1.23 is close to the 1.25 limit. Keep the multi-seed comparison. All three PE-axis CLI checks passed, including invalid NIfTI-1 and NIfTI-2 rank rejection.
- On `quick`, the one-thread zlib and 16-thread zlib-ng outputs matched after decompression in each SIMD mode. Their hashes need not agree across modes.
- ARM64 and browser execution remain unverified for this revision. No Emscripten compiler was available. x86-32 (`-m32 -march=i686`, with and without SSE2) now compiles with a stub `gnu/stubs-32.h`; aarch64 (with SME) and wasm32 compile cleanly but were not run.
- Stage parity passed for both datasets, with exact Stage 2 fields. The 40-draw uncertainty check passed on `quick`. The full `dwi` uncertainty comparison remains open.
- The paired `dwi` CLI outputs matched across zlib and zlib-ng at 16 threads. Peak RSS was 1,593.1 and 1,593.5 MiB respectively on EPYC Milan, GCC 16.2, automatic AVX2. This was a single validation run with concurrent tests. Use isolated repeated runs for timing.

### Second pass, 2026-12-24

Agents for bugs, refactoring and docs; decisions in `audit_response.md` (git-ignored). Outputs on `quick` stayed bit-identical in both SIMD modes at 1, 3, 4 and 16 threads; ASan, UBSan, TSan and `test/cli.py 0 1 2` passed.

- Fixed: the baseline `consecutive` kernel in `sc_eddy.inc` guarded `_mm_movemask_ps` with `SC_AVX2`, which `__i386__` also defines; it now uses `__SSE2__ && !__EMSCRIPTEN__`, as `v4_pairs` does. Removed `rigid_at_avx2` and `track_start_avx2` (copies of the shared helpers) and an unused `quad` typedef in `sc_charb.c`.
- Deferred, low: the parallel `CROSS_GRAD_SD` count in `sc_charb.c` tests `a != b` while the fill tests `a - b != 0`, so equal infinities would overrun a segment (unreachable: input is checked finite; fix by counting `a - b != 0`). `build_mov_grad_avx2` drops a lane maximum before a trailing NaN (only for unchecked library input). The CLI leaks `read_table` tables and `sc_sibling` names at exit (as in `8579d63`). `uint64_t` pool state is 4-byte aligned on i386.
- Refactor candidates, in order: an `SC_PICK(f)` dispatch macro for about 20 `sc_avx2() ? f_avx2 : f` sites; dropping `KERN`/`KATTR` from `sc_eddy.inc` (now included once, as `_base`); shared scalar tails of `real_task_avx2`, `spline_task_avx2` and `fit_eddy_avx2`; removing `update_task_avx2` and the AVX2 momentum loop if profiling shows no gain (DRAM-bound).
- Tests: `make test` takes about 1 s including the SSE2 rerun; nothing pruned. Worth adding: `sc_simd(0/1)` memcmp of `sc_half_f` and `sc_upsample_*` in `widths()`, covering `tri_planes_avx2` and friends.
- AVX2 Charbonnier weights use `rsqrtps` plus two Newton steps (relative error under 6e-14), a deliberate accuracy change judged against DIPY, not bitwise.
