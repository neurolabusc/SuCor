"""Stage 4 on WebGPU against the CPU: DIPY's own check (one phantom level, 40 steps, 1e-3), then times.

usage: SUCOR_LIB=build/gpu/libsucor.so gpu.py [dataset ...]
"""
import sys
import time

import numpy as np

import csucor as c
import data


assert c.L.sc_gpu_available(), "no GPU"
SCHEDULE = [(v.ss, v.fwhm, v.steps, v.sig_cross, v.sig_pe, v.max_step) for v in (c.Level * 4).in_dll(c.L, "sc_schedule")]
p, bad = c.pool(6), 0
for pe in (0, 1, 2):
    a, b, vox, _ = data.pair(f"phantom{pe}")
    a, b = np.clip(a, 0, None), np.clip(b, 0, None)
    one = [(1, 0.0, 40, *SCHEDULE[3][3:])]
    x, y = (c.fluid(a, b, np.zeros_like(a), vox, pe, p, one, patience=10**6, scale=1, gpu=k)[0] for k in (0, 1))
    d = np.abs(x - y).max()
    bad += not d <= 1e-3
    print(f"phantom{pe}: 40 steps, max |GPU - CPU| {d:.1e} {'ok' if d <= 1e-3 else 'FAIL'}")
for name in sys.argv[1:]:
    a, b, vox, pe = data.pair(name)
    a, b = np.clip(a, 0, None), np.clip(b, 0, None)
    for gpu, what in ((0, "CPU, 6 threads"), (1, "GPU")):
        t = []
        for _ in range(3):
            t0 = time.perf_counter()
            c.fluid(a, b, np.zeros_like(a), vox, pe, p, SCHEDULE, gpu=gpu)
            t.append(time.perf_counter() - t0)
        print(f"{name}: {what}, best of 3: {min(t):.3f} s")
sys.exit(bad)
