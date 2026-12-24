"""End to end: is C within the spread of DIPY's own results under relative input noise?

usage: envelope.py dataset [draws [noise]]  quick, drdwi, dwi, hbn, csi; noise 1e-7
       envelope.py eddy dataset [draws]     quick, drdwi, dwi: field, eddy currents and motion

DIPY's draws are cached in benchmark/envelope, by DIPY revision. Judged by medians: a correct
port is one more draw, and would sometimes exceed the maximum of a few.

The noise is 1e-7, a rounding error in float32: DIPY refines the field and fits motion
in float32, which 1e-15 never reaches. The limit, 1.25 times DIPY's spread, applies to
the rms over all volumes of the eddy results; the worst volume is shown.
"""

import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor
from unittest import mock

import numpy as np
from dipy.version import git_revision

import data

CACHE = pathlib.Path(__file__).parents[1] / "benchmark/envelope" / git_revision[:9] / "nifti"
GATE = 1e-7


def perturbed(v, seed, size):
    # Preserve the NIfTI strides. Changing order alone changes DIPY's block means.
    noise = np.random.default_rng(seed).standard_normal(v.shape)
    return np.multiply(v, 1 + size * noise, order="F" if v.flags.f_contiguous else "C")


def dipy_field(job):
    import dipy.align.sucor as s

    name, seed, size = job
    f = CACHE / f"{name}_{seed}_{size:g}.npz"
    if not f.exists():
        a, b, vox, pe = data.pair(name)
        a, b = perturbed(a.astype(float), 2 * seed, size), perturbed(b.astype(float), 2 * seed + 1, size)
        cp, cm, u, info = s.sucor(a, b, vox, pe_axis=pe, return_info=True, num_threads=2)
        np.savez(f, u=u, err=error(cp, cm, info.get("minus_affine"), vox, pe), info=str(info))
    z = np.load(f)
    return z["u"], float(z["err"]), "minus_affine" in str(z["info"])


def error(cp, cm, A, vox, pe):
    """Relative AP/PA difference in the head."""
    import dipy.align.sucor as s

    if A is not None:
        cm = s.minus_to_plus(cm, A, vox)
    m = cp > 0.08 * cp.max()
    return np.abs(cp - cm)[m].sum() / (0.5 * (cp + cm)[m].sum())


def main(name, draws=7, size=GATE):
    import csucor as c

    CACHE.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4) as ex:
        ref = list(ex.map(dipy_field, [(name, k, size) for k in range(1, draws + 1)]))
    a, b, vox, pe = data.pair(name)
    own = c.sucor(a.astype(float), b.astype(float), vox, pe, c.pool(6))
    err = error(own["plus"], own["minus"], own["A"], vox, pe)
    m = np.clip(a, 0, None) > 0.08 * a.max()
    rms = lambda x, y: np.sqrt(np.mean((x - y)[m] ** 2))
    among = [rms(ref[i][0], ref[j][0]) for i in range(draws) for j in range(i)]
    ours = [rms(own["field"], x[0]) for x in ref]
    errs = [x[1] for x in ref]
    assert {x[2] for x in ref} == {own["moved"]}, "C and DIPY disagree on whether the head moved"
    ok = np.median(ours) <= 1.25 * np.median(among), err <= 1.05 * np.median(errs)
    print(f"{name}: field rms, C-DIPY median {np.median(ours):.4f} ({min(ours):.4f}-{max(ours):.4f}), "
          f"DIPY-DIPY {np.median(among):.4f} ({min(among):.4f}-{max(among):.4f}) {'ok' if ok[0] else 'FAIL'}")
    print(f"{name}: AP/PA error, C {err:.4f}, DIPY median {np.median(errs):.4f} ({min(errs):.4f}-{max(errs):.4f}) {'ok' if ok[1] else 'FAIL'}")
    return all(ok)


def eddy_metrics(p, m, motion, rotated, sides, mask):
    """AP/PA error of each shell, world transforms, b-vectors.

    Volumes are paired by order where the directions of a shell match within 5 degrees, else the shell means are compared.
    """
    shell = [np.round(np.asarray(x[1]) / 500).astype(int) for x in sides]
    err = []
    for s in np.unique(shell[0]):
        i, j = (np.flatnonzero(x == s) for x in shell)
        same = i.size == j.size and (s == 0 or (np.abs((sides[0][2][:, i] * sides[1][2][:, j]).sum(0)) > np.cos(np.radians(5))).all())
        x, y = p[mask][:, i], m[mask][:, j]
        if not same:
            x, y = x.mean(1, keepdims=True), y.mean(1, keepdims=True)
        err.append((np.abs(x - y).mean(0) / (0.5 * (x + y).mean(0))).mean())
    return np.array(err), np.stack(motion), np.stack(rotated)


def dipy_eddy(job):
    import dipy.align.sucor as s
    import dipy.align.sucor_eddy as e

    name, seed, size = job
    f = CACHE / f"eddy_{name}_{seed}_{size:g}.npz"
    if not f.exists():
        sides = [data.series(name, k) for k in (0, 1)]
        affine, pe = sides[0][3], 1
        vox = [float(x) for x in np.linalg.norm(affine[:3, :3], axis=0)]
        raw = [perturbed(x[0].astype(float), 2 * seed + k, size) for k, x in enumerate(sides)]
        b0 = e.mean_b0_pair(raw[0], raw[1], sides[0][1], sides[1][1])
        _, _, u, info = s.sucor(*b0, vox, pe_axis=pe, return_info=True)
        motion, series = [], e.eddy_correct_series

        def spy(*a, **k):
            r = series(*a, **k)
            motion.append(r[2]["affines"])
            return r

        with mock.patch.object(e, "eddy_correct_series", spy):
            p, m, rp, rm = e.eddy_correct_pair(raw[0], raw[1], sides[0][1], sides[0][2], sides[1][1], sides[1][2], u, pe, affine=affine,
                                               voxel_size=vox, minus_affine=info.get("minus_affine"), num_processes=6)
        err, A, bv = eddy_metrics(p, m, motion, (rp, rm), sides, b0[0] > 0.08 * b0[0].max())
        np.savez(f, err=err, A=A, bv=bv)
    z = np.load(f)
    return z["err"], z["A"], z["bv"]


def c_eddy(sides):
    import csucor as c

    affine, pe, p = sides[0][3], 1, c.pool(6)
    thr = min(x[1].min() for x in sides) + 100
    b0 = [x[0][..., x[1] < thr].astype(float).mean(-1) for x in sides]
    r = c.estimate(*b0, np.linalg.norm(affine[:3, :3], axis=0), pe, p)
    out = [c.eddy(*x[:3], u, affine, pe, p, prealign=pre) for x, u, pre in zip(sides, (r["field"], r["eddy_minus"]), (None, r["prealign"]))]
    return eddy_metrics(out[0][0], out[1][0], [x[2] for x in out], [x[1] for x in out], sides, b0[0] > 0.08 * b0[0].max())


def main_eddy(name, draws=7):
    CACHE.mkdir(parents=True, exist_ok=True)
    sides = [data.series(name, k) for k in (0, 1)]
    own, ctr = c_eddy(sides), sides[0][3] @ np.r_[np.array(sides[0][0].shape[:3]) / 2, 1]
    with ProcessPoolExecutor(2) as ex:
        ref = list(ex.map(dipy_eddy, [(name, k, GATE) for k in range(1, draws + 1)]))
    print(name)
    want = np.median([x[0] for x in ref], 0)
    good = [(own[0] <= 1.05 * want).all()]
    print(f"  AP/PA error per shell: C {np.round(own[0], 4)}, DIPY median {np.round(want, 4)} {'ok' if good[0] else 'over'}")
    for what, of in (("motion, mm", lambda x: (x[1] @ ctr)[..., :3]), ("rotation, deg", lambda x: np.degrees(x[1][..., :3, :3]).reshape(*x[1].shape[:2], 9)),
                     ("b-vectors", lambda x: np.moveaxis(x[2], 1, 2))):
        v, o = np.stack([of(x) for x in ref]), of(own)
        i, j = np.triu_indices(draws, 1)
        each = lambda d: np.sqrt((d**2).mean(-1))  # pair of runs, side, volume
        ours, among = each(v - o), each(v[i] - v[j])
        pooled = [np.median(np.sqrt((x**2).mean((1, 2)))) for x in (ours, among)]
        good.append(pooled[0] <= 1.25 * pooled[1])
        a, b = np.median(ours, 0), np.median(among, 0)
        ratio = np.divide(a, b, out=np.zeros_like(a), where=b > 0)
        w = np.unravel_index(ratio.argmax(), ratio.shape)
        print(f"  {what}: rms over volumes, C-DIPY {pooled[0]:.2e}, DIPY-DIPY {pooled[1]:.2e}, ratio {pooled[0] / pooled[1]:.2f} {'ok' if good[-1] else 'over'}; "
              f"worst volume PE{'+-'[w[0]]} {w[1]}: {a[w]:.1e} against {b[w]:.1e}, ratio {ratio[w]:.2f}")
    return all(good)


if __name__ == "__main__":
    run, args = (main_eddy, sys.argv[2:]) if sys.argv[1] == "eddy" else (main, sys.argv[1:])
    sys.exit(not run(args[0], *map(int, args[1:2]), *map(float, args[2:])))
