"""Time sc_eddy_series of one library build, and hash its output. usage: bench_eddy.py [libsucor.so]"""
import hashlib
import os
import sys
import time

import numpy as np

if len(sys.argv) > 1:
    os.environ["SUCOR_LIB"] = sys.argv[1]
import csucor as c
import data

raw, bvals, bvecs, affine = data.series("drdwi")
x = np.stack(np.meshgrid(*[np.linspace(-3, 3, n) for n in raw.shape[:3]], indexing="ij"))
field = 3 * np.exp(-(x**2).sum(0) / 4)
p, t = c.pool(6), []
for _ in range(5):
    t0 = time.perf_counter()
    out = c.eddy(raw, bvals, bvecs, field, affine, 1, p)[0]
    t.append(time.perf_counter() - t0)
print(f"best of 5: {min(t):.3f} s, output {hashlib.sha1(out.tobytes('F')).hexdigest()[:12]}")
