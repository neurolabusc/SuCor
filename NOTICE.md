# Third-party notices

SuCor is BSD-3-Clause, see `LICENSE`. No FSL or SPM source was read; FSL was only run, as a black box.

| Files | Origin | Licence |
|---|---|---|
| `src/sc_*.c`, `src/sucor.c` | port of `dipy.align.sucor`, `dipy.align.sucor_eddy` and `dipy.workflows.align`, [DIPY](https://dipy.org) `93ce41b62` | BSD-3-Clause, Copyright (c) 2008-2026, dipy developers |
| `src/sucor_kernels.wgsl` | DIPY, unchanged but for a comment | BSD-3-Clause, as above |
| `src/sc_eddy.c` (`gp_fit` and its helpers) | follows the algorithm of L-BFGS-B 3.0, as in SciPy, by C. Zhu, R. Byrd, J. Nocedal and J. L. Morales, with the line search of J. J. Moré and D. J. Thuente | BSD-3-Clause |
| `src/fft.c` (index map) | `stc.c` of [niimath](https://github.com/rordenlab/niimath) | BSD-2-Clause, Copyright (c) 2020, Chris Rorden's Lab |
| `src/nifti_io.c`, `src/nifti_io.h` | niftilib and znzlib, condensed by [niimath](https://github.com/rordenlab/niimath), with a changed lookup of image files; by R. W. Cox, M. Jenkinson, R. Reynolds, C. Rorden | public domain |

Linked, not included: zlib, or on macOS zlib-ng (zlib licence); with `WEBGPU=1`, wgpu-native (MIT or Apache-2.0) or emdawnwebgpu (BSD-3-Clause).

## niimath licence, for the index map of `src/fft.c`

```
BSD 2-Clause License

Copyright (c) 2020, Chris Rorden's Lab
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
