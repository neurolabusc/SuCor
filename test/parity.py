"""Stage-by-stage comparison of the C library with DIPY's SuCor.

usage: parity.py [dataset ...]          phantom0-2 (default), quick, drdwi, dwi, hbn, csi
       parity.py eddy [dataset ...]     phantom0-2 (default), quick, drdwi, dwi
       parity.py uncertainty [dataset ...]
"""
import ctypes as C
import sys
from unittest import mock

import numpy as np
import scipy.fft as sfft
import scipy.ndimage as ndi

import csucor as c
import data
import dipy.align.sucor as s
import dipy.align.sucor_eddy as e

L, ptr, fails = c.L, c.ptr, []


def check(name, got, want, limit, *, rel=False, rms=False):
    d = np.abs(np.asarray(got, float) - np.asarray(want, float))
    v = np.sqrt((d**2).mean()) if rms else d.max()
    if rel:
        v /= np.abs(want).max()
    good = v <= limit
    if not good:
        fails.append(name)
    print(f"  {'ok  ' if good else 'FAIL'} {name:52s} {v:.1e} (limit {limit:.0e}{' rel' if rel else ''}{' rms' if rms else ''})", flush=True)


def numerics(p):
    r = np.random.default_rng(0)
    d = (13, 14, 22)
    v = r.normal(size=d)
    print("numerics")
    for name, mode, code in (("nearest", "nearest", 0), ("reflect", "reflect", 1)):
        for dt, fn in ((np.float32, L.sc_gauss_f), (np.float64, L.sc_gauss_d)):
            x = v.astype(dt)
            want = ndi.gaussian_filter(x, (3.0, 0.4, 6.1), mode=mode)
            t = np.empty_like(x)
            assert fn(ptr(x), ptr(t), c.ivec(d), c.dvec((3.0, 0.4, 6.1)), c.ivec((0, 1, 2)), code, p)
            check(f"gaussian {name} {dt.__name__}", x, want, 2e-7 if dt == np.float32 else 1e-14)
    R = np.eye(3) + 0.05 * r.normal(size=(3, 3))
    M = np.c_[R, [0.7, -1.2, 0.4]]
    for name, mode, zero in (("zero", "grid-constant", 1), ("nearest", "nearest", 0)):
        out = np.empty(d)
        assert L.sc_spline_affine(ptr(v), c.ivec(d), c.dvec(M.ravel()), zero, ptr(out), p)
        check(f"cubic spline {name}", out, ndi.affine_transform(v, R, M[:, 3], order=3, mode=mode), 1e-12)
    h = c.ivec((0, 0, 0))
    L.sc_half_dims(c.ivec(d), h)
    x = v.astype(np.float32)
    want = ndi.zoom(x, 0.5, order=1)
    out = np.empty(tuple(h), np.float32)
    assert L.sc_half_f(ptr(x), c.ivec(d), ptr(out)) and out.shape == want.shape
    check("zoom by 0.5", out, want, 2e-7)
    # The fluid pyramid rounds in image order, even when j is stored last.
    x = np.asfortranarray(x[:5, :6, :7])
    g = c.geom(x.shape, (1, 1, 1), 1)
    small = s._block_mean(x, 2)
    coarse = np.empty_like(c.last(small, 1, np.float32))
    fine = c.last(x, 1, np.float32)
    L.sc_block_mean_f(ptr(fine), C.byref(g), 2, 1, ptr(coarse), p)
    check("float32 block means", c.first(coarse, 1), small, 0)
    L.sc_upsample_f(ptr(coarse), c.ivec(coarse.shape), 2, ptr(fine), C.byref(g), p)
    check("float32 field interpolation", c.first(fine, 1), s._upsample(small, x.shape, 2), 0)
    # A C-order image with PE=i gives strided lines, even after reshaping.
    a, b = (np.asfortranarray(np.abs(x)) for x in v[:2, :2, :8])
    got, valid = np.empty(a.shape), np.empty(len(a), np.uint8)
    c.ok(L.sc_column_ot(*a.shape, ptr(a.copy()), ptr(b.copy()), 0, p, ptr(got), ptr(valid)))
    check("strided PE line masses", got, s._column_ot(a, b)[0], 0)
    m = (r.random((12, 13, 14)) > 0.02).astype(np.uint8)
    want = ndi.binary_erosion(m, iterations=2)
    L.sc_erode(ptr(m), c.ivec(m.shape), 2)
    check("erosion", m, want, 0)
    for q in (1, 99, 37.5):
        check(f"percentile {q}", L.sc_percentile(ptr(v.ravel().copy()), C.c_size_t(v.size), C.c_double(q)), np.percentile(v, q), 0)
    for d in ((12, 14, 35), (9, 11, 26), (62, 4, 7)):
        v = r.normal(size=d)
        f = C.c_void_p(L.sc_fft_create(c.ivec(d)))
        re, im = np.empty((2, d[0], d[1], d[2] // 2 + 1))
        L.sc_rfft3(f, ptr(v), ptr(re), ptr(im), p)
        check(f"rfft {d}", np.r_[re.ravel(), im.ravel()], (lambda z: np.r_[z.real.ravel(), z.imag.ravel()])(sfft.rfftn(v)), 1e-12)
        back = np.empty(d)
        L.sc_irfft3(f, ptr(re), ptr(im), ptr(back), p)
        check(f"irfft {d}", back, v, 1e-13)
        L.sc_fft_free(f)


def stages(name, p):
    a, b, vox, pe = data.pair(name)
    print(name, a.shape, "PE axis", pe)
    g = c.geom(a.shape, vox, pe)
    A, B = np.clip(a, 0, None), np.clip(b, 0, None)
    al, bl = c.last(A, pe), c.last(B, pe)
    n = al.shape[-1]
    N = al.size // n
    # Stage 2
    f0, _, valid = s._column_ot(al.reshape(N, n), bl.reshape(N, n))
    got, v = np.empty((N, n)), np.empty(N, np.uint8)
    c.ok(L.sc_column_ot(N, n, ptr(al), ptr(bl), 2, p, ptr(got), ptr(v)))
    check("Stage 2 valid lines", v, valid, 0)
    check("Stage 2 field", got, f0, 1e-9)
    # Stage 3
    f0 = f0.reshape(al.shape)
    want = s._charbonnier_regularize(f0, np.broadcast_to(valid.reshape(al.shape[:2])[..., None], al.shape).copy())
    got = np.empty(al.shape)
    c.ok(L.sc_charbonnier(ptr(f0), ptr(valid.astype(np.uint8)), g.d, C.c_double(1.5), p, ptr(got)))
    check("Stage 3 field", got, want, 1e-9)
    u3 = c.first(want, pe)
    # Stage 4: one evaluation
    fs = s._FluidSSD((al * 100 / al.mean()).astype(np.float32), b_pe=(bl * 100 / al.mean()).astype(np.float32))
    u = want.astype(np.float32)
    ssd, grad = fs.value_grad(u)
    gg, line = np.empty((N, n), np.float32), np.empty(N)
    L.sc_ssd_grad(ptr(fs.cdf_a), ptr(fs.cdf_b), ptr(u), N, n, C.c_double(fs.den), ptr(gg), ptr(line))
    check("Stage 4 SSD", line.sum() / fs.den, ssd, 1e-5, rel=True)
    check("Stage 4 gradient", gg.reshape(u.shape), grad, 1e-5, rel=True)
    # fixed step counts
    scale, s._STAGE4_MAX_SCALE = s._STAGE4_MAX_SCALE, 1
    big = 10**9
    kw = dict(pe_axis=pe, patience=big)
    fin = [(1, 0.0, 20, 1.0, 0.3, 0.15)]
    want, _ = s._fluid_refine(A, B, u3, vox, schedule=fin, project=False, **kw)
    got, _, _ = c.fluid(A, B, u3, vox, pe, p, fin, patience=big, scale=1)
    check("Stage 4 finest level, 20 steps", got, want, 2e-5)
    ten = [(x[0], x[1], 10, *x[3:]) for x in s._FLUID_SCHEDULE]
    want, _ = s._fluid_refine(A, B, u3, vox, schedule=ten, **kw)
    got, _, _ = c.fluid(A, B, u3, vox, pe, p, ten, patience=big, scale=1, project=1)
    check("Stage 4 all levels, 10 steps each", got, want, 1e-3, rms=True)
    # the stop rule: steps until two in a row bring no progress
    _, info = s._fluid_refine(A, B, u3, vox, schedule=[(1, 0.0, 100, 1.0, 0.3, 0.15)], project=False, pe_axis=pe, patience=2)
    _, _, nit = c.fluid(A, B, u3, vox, pe, p, [(1, 0.0, 100, 1.0, 0.3, 0.15)], patience=2, scale=1)
    check("Stage 4 steps before stopping", nit[0], info["levels"][0]["nit"], 0)
    # Stage 0
    ce = np.argwhere(s._head_mask(A)).mean(0) * vox
    _, info = s._fluid_refine(A, B, np.zeros_like(A), vox, schedule=ten[:2], pe_sigma_min=0.0, momentum=0.9, project=False, motion_center=ce, **kw)
    _, M, _ = c.fluid(A, B, np.zeros_like(A), vox, pe, p, ten[:2], ce, pe_min=0.0, mom=0.9, patience=big, scale=1)
    J = info["joint_A"]
    check("Stage 0 rotation (deg), 10 steps each", np.degrees(M[:3, :3]), np.degrees(J[:3, :3]), 1e-3)
    check("Stage 0 shift of the head (mm)", M[:3, :3] @ ce + M[:3, 3], J[:3, :3] @ ce + J[:3, 3], 1e-3)
    s._STAGE4_MAX_SCALE = scale
    # Stage 1, without its inner refinement
    lg, d = s._estimate_arm_gain(a, b, vox, pe_axis=pe, refine=False)
    o, q, rms = c.Opts(), np.empty(al.shape), C.c_double()
    L.sc_opts_default(C.byref(o))
    o.refine = 0
    c.ok(L.sc_gain(C.byref(g), ptr(c.last(a, pe)), ptr(c.last(b, pe)), C.byref(o), p, ptr(q), C.byref(rms), 2))
    check("Stage 1 log gain map (no refinement)", c.first(q, pe), lg, 1e-9)
    check("Stage 1 rms log gain (no refinement)", rms.value, d["rms_log_gain"], 1e-9)
    # Stage 5
    for t in ("linear", "cubic"):
        for jac in (True, False):
            for sign in ("plus", "minus"):
                w = s.apply_field(a.astype(np.float32), u3, pe_axis=pe, pe_direction=sign, interpolation=t, jacobian_modulation=jac)
                q = c.apply(a.astype(np.float32), u3, vox, pe, 1 if sign == "plus" else -1, p, cubic=int(t == "cubic"), jacobian=int(jac))
                check(f"Stage 5 {t} {sign}{'' if jac else ' no Jacobian'}", q, w, 1e-6, rel=True)
    q = np.empty(a.shape, np.float32, order="F")
    L.sc_jacobian(C.byref(g), ptr(c.last(u3, pe)), ptr(q))
    check("Jacobian map", q, s.field_jacobian(u3, pe_axis=pe), 1e-6)
    L.sc_compression(C.byref(g), ptr(c.last(u3, pe)), ptr(q))
    check("compression map", q, s.field_compression(u3, pe_axis=pe), 1e-6)
    # frames, projection
    T = s._pe_pair_rigid_transform([0.02, -0.01, 0.015], [0.8, -0.5], ce, pe)
    q = c.last(b, pe)
    c.ok(L.sc_minus_to_plus(C.byref(g), c.dvec(T.ravel()), ptr(q), p))
    check("PE- image on the PE+ grid", c.first(q, pe), s.minus_to_plus(b, T, vox), 1e-6, rel=True)
    steep = 6 * u3 / max(np.abs(np.diff(u3, axis=pe)).max(), 1)
    want, k = s._project_pe_bound(steep, pe)
    q = c.last(steep, pe)
    check(f"fold projection: lines ({k})", L.sc_project_bound(C.byref(g), ptr(q), 0), k, 0)
    check("fold projection: field", c.first(q, pe), want, 1e-6)


def eddy(name, p):
    pe = int(name[-1]) if name.startswith("phantom") else 1
    if name.startswith("phantom"):
        raw, bvals, bvecs, field, affine = data.dwi_phantom(pe)
    else:
        raw, bvals, bvecs, affine = data.series(name)
        a, b, vox, _ = data.pair(name)
        field = s.sucor(a, b, vox, pe_axis=pe)[2]
    print("eddy", name, raw.shape)
    n = raw.shape[3]
    g = c.geom(raw.shape, np.linalg.norm(affine[:3, :3], axis=0), pe)
    fl, r = c.last(field, pe), np.random.default_rng(0)
    # one interpolation
    M = np.eye(4) + np.r_[np.c_[0.01 * r.normal(size=(3, 3)), 0.5 * r.normal(size=3)], np.zeros((1, 4))]
    sh = np.array(fl.shape)
    coef = np.array([0.3, -0.2, 0.25, 0.4])
    X = np.stack(np.meshgrid(*[(np.arange(q) - q / 2) / (q / 2) for q in sh], indexing="ij"))
    ed = c.first(coef[0] + np.tensordot(coef[1:], X, 1), pe).copy()
    v0 = raw[..., 1].astype(float)
    grad = np.gradient(field, axis=pe)
    want = e._joint_resample(v0, np.ascontiguousarray(field), np.ascontiguousarray(grad), M, pe, eddy=ed, eddy_grad=np.gradient(ed, axis=pe, edge_order=2))
    got = np.empty(fl.shape, np.float32)
    f32 = lambda x: np.ascontiguousarray(x, np.float32)
    Mp = c.dvec([0] * 16)
    one = c.dvec([1] * 3)
    L.sc_pos_affine(C.byref(g), c.dvec(M.ravel()), one, one, Mp)
    L.sc_joint_resample(C.byref(g), ptr(f32(c.last(v0, pe))), ptr(f32(np.stack([fl, c.last(grad, pe)]))), Mp, c.dvec(coef), None, ptr(got))
    check("joint resample", c.first(got, pe), want, 1e-6, rel=True)
    # as in the correction, prediction and fits see volumes without susceptibility distortion: fits of raw ones
    # (dwi) stop at the iteration cap, where rounding decides
    flat = np.stack([e._joint_resample(raw[..., v].astype(float), np.ascontiguousarray(field), np.ascontiguousarray(grad), np.eye(4), pe) for v in range(n)], -1)
    # prediction with DIPY's voxel sample and parameters
    mean = flat[..., bvals <= 50].mean(-1)
    midx = np.flatnonzero((mean > 0.08 * mean.max()).ravel())
    S = e._masked_signal(flat, midx).copy()
    d = bvecs * (bvals > 50)
    loo, hyper = e._gp_leave_one_out(S.copy(), bvals, d)
    idx = np.random.default_rng(0).choice(S.shape[1], size=min(4000, S.shape[1]), replace=False)
    Sc = (S - S.mean(0))[:, idx]
    G = np.ascontiguousarray(Sc @ Sc.T / idx.size)
    W = np.empty((n, n))
    S32 = np.ascontiguousarray(S, np.float32)
    pred_got = np.empty_like(S32)
    h = c.dvec([hyper["l_ang"], hyper["l_b"], hyper["noise"], hyper["mix"]])
    assert L.sc_gp_weights(ptr(G), c.dvec(bvals), ptr(np.ascontiguousarray(d)), n, h, ptr(W), None)
    assert L.sc_gp_predict(ptr(W), ptr(S32), n, C.c_size_t(S32.shape[1]), p, ptr(pred_got))
    check("prediction, DIPY's parameters", pred_got, loo, 1e-6, rel=True)
    h = c.dvec([0] * 4)
    assert L.sc_gp_weights(ptr(G), c.dvec(bvals), ptr(np.ascontiguousarray(d)), n, h, ptr(W), None)
    pooled, hp = np.empty_like(W), c.dvec([0] * 4)
    assert L.sc_gp_weights(ptr(G), c.dvec(bvals), ptr(np.ascontiguousarray(d)), n, hp, ptr(pooled), p)
    check("pooled GP weights and parameters, bitwise", int(pooled.tobytes() != W.tobytes() or bytes(hp) != bytes(h)), 0, 0)
    assert L.sc_gp_predict(ptr(W), ptr(S32), n, C.c_size_t(S32.shape[1]), p, ptr(pred_got))
    print("       parameters fitted: C", np.round(list(h), 4), "DIPY", np.round([hyper[k] for k in ("l_ang", "l_b", "noise", "mix")], 4))
    check("prediction, own fit on the same sample", pred_got, loo, 1e-4, rel=True, rms=True)
    if name.startswith("phantom"):  # the likelihood can have two minima: is DIPY's found on any set of volumes?
        worst = 0
        for k in range(20):
            q = np.sort(r.choice(n, r.integers(8, n + 1), replace=False))
            Y, b, v, W = S[q] - S[q].mean(0), bvals[q], np.ascontiguousarray(d[:, q]), np.empty((2, q.size, q.size))
            G = np.ascontiguousarray(Y @ Y.T / Y.shape[1])
            t = e._fit_gp_hyperparams(Y, *e._angular_gram(v)[:1], b, e._angular_gram(v)[1])
            for i, h in enumerate(([0] * 4, [t["l_ang"], t["l_b"], t["noise"], t["mix"]])):
                assert L.sc_gp_weights(ptr(G), c.dvec(b), ptr(v), q.size, c.dvec(h), ptr(W[i]), None)
            worst = max(worst, np.sqrt((((W[0] - W[1]) @ Y) ** 2).mean() / (Y**2).mean()))
        check("prediction, own fit on 20 sets of volumes", worst, 0, 1e-3)
    # rigid fit and eddy field of single volumes
    A_d = e._downsampled_affine(affine, raw.shape[:3])
    Ap = A_d[:, [*g.ax, 3]]
    inverse = c.dvec([0] * 16)
    assert L.sc_inv4(c.dvec(Ap.ravel()), inverse)
    inverse = np.array(inverse).reshape(4, 4)
    mm = deg = du = 0
    order = np.zeros((n, 2))  # DIPY as it runs by itself: mm, deg
    apart = lambda T, U: (np.abs((T - U)[:3, :3] @ ctr + (T - U)[:3, 3]).max(), np.degrees(np.abs((T - U)[:3, :3])).max())
    ctr = affine[:3, :3] @ (np.array(raw.shape[:3]) / 2) + affine[:3, 3]
    for v in range(n):
        pred = np.zeros(raw.shape[:3], np.float32)
        pred.ravel()[midx] = loo[v]
        mov, sta = e._downsample(flat[..., v]), e._downsample(pred)
        T = c.dvec([0] * 16)
        ml, sl = c.last(mov, pe), c.last(sta, pe)
        # Rounding of the inverse affine decides which border voxels count, and the axis order moves fits that
        # reach the iteration cap (phantoms: up to 0.009 mm). The kernel check shares both.
        with mock.patch.object(np.linalg, "inv", lambda _: inverse):
            want = e._fit_volume_motion(ml, sl, Ap, 2)
        assert L.sc_fit_motion(C.byref(g), ptr(f32(ml)), ptr(f32(sl)), c.ivec(ml.shape), c.dvec(Ap.ravel()), T)
        T = np.array(T).reshape(4, 4)
        mm, deg = np.maximum((mm, deg), apart(T, want))
        order[v] = apart(T, e._fit_volume_motion(np.ascontiguousarray(mov), np.ascontiguousarray(sta), A_d, pe))
        if v % max(n // 6, 1) != 1 % max(n // 6, 1):
            continue
        want = e._fit_volume_eddy_field(flat[..., v], pred, pe)[0]
        k = c.dvec([0] * 4)
        assert L.sc_fit_eddy(C.byref(g), ptr(f32(c.last(flat[..., v], pe))), ptr(f32(c.last(pred, pe))), k)
        du = max(du, np.abs(k[0] + np.tensordot(np.array(k)[1:], X, 1) - want).max())
    check("rigid fit (mm)", mm, 0, 1e-3)
    check("rigid fit (deg)", deg, 0, 1e-3)
    print("       rigid fit, DIPY with its own axis order and inverse: up to %.1e mm (volume %d), %.1e deg (volume %d); median %.1e mm, %.1e deg"
          % (order[:, 0].max(), order[:, 0].argmax(), order[:, 1].max(), order[:, 1].argmax(), *np.median(order, 0)))
    check("eddy field (voxels)", du, 0, 1e-4)
    del flat, S, S32, loo, pred_got
    # the whole series; C draws its own voxel sample
    A = s._pe_pair_rigid_transform([0.01, -0.02, 0.015], [0.8, -0.5], np.zeros(3), pe)
    out, bv, aff, info = c.eddy(raw, bvals, bvecs, field, affine, pe, p, prealign=A)
    want, wb, wi = e.eddy_correct_series(raw, bvals, bvecs, field, pe, affine=affine, prealign=A, num_processes=6)
    print("       updates: C", np.round(info.updates[:2], 5), "DIPY", np.round(wi["iter_updates"], 5))
    m = want.mean(-1) > 0.08 * want.mean(-1).max()
    check("series, relative to the head's mean", out[m] / want[m].mean(), want[m] / want[m].mean(), 5e-3, rms=True)
    check("b-vectors", bv, wb, 1e-3)
    check("volume motion (mm)", (aff - wi["affines"])[:, :3, :3] @ ctr + (aff - wi["affines"])[:, :3, 3], 0, 2e-2)
    print("       volume rotation (deg): largest difference %.1e" % np.degrees(np.abs((aff - wi["affines"])[:, :3, :3])).max())
    del out, want
    # As `sucor eddy` runs: no field, no prealign, each with its own axis order and inverse. DIPY is given C's
    # voxel sample. For dwi that is not enough: its rigid fits have two solutions a coarse voxel apart, which
    # rounding decides, so there the limit is the difference between DIPY's own samples.
    class Sample:
        def choice(self, nv, size, replace):
            order = np.argsort(c.first(np.arange(m.size).reshape(sh), pe).ravel()[masked[0]])
            pick, q = [], 1
            for i in range(nv):
                q = (q * 6364136223846793005 + 1442695040888963407) % 2**64
                if (q >> 11) * 2.0**-53 * (nv - i) < size - len(pick):
                    pick.append(order[i])
            return np.array(pick)

    masked, signal, rng = [None], e._masked_signal, np.random.default_rng

    def keep(x, midx):
        masked[0] = midx
        return signal(x, midx)

    def dipy(draw):
        with mock.patch.object(np.random, "default_rng", draw), mock.patch.object(e, "_masked_signal", keep):
            o, b, i = e.eddy_correct_series(raw, bvals, bvecs, zero, pe, affine=affine, num_processes=6)
        return o, b, i["affines"]

    def result(o, b, A):
        return o[m] / scale, b, (A[:, :3, :3] @ ctr + A[:, :3, 3])

    zero, own_sample = np.zeros(raw.shape[:3]), [lambda *_, k=k: rng(k) for k in range(4)]
    runs = []
    for draw in own_sample if name == "dwi" else [lambda *_: Sample(), own_sample[0]]:
        o = dipy(draw)
        if not runs:
            m = o[0].mean(-1) > 0.08 * o[0].mean(-1).max()
            scale = o[0][m].mean()
        runs.append(result(*o))
        del o
    own = result(*c.eddy(raw, bvals, bvecs, zero, affine, pe, p)[:3])
    rms, top = lambda x: np.sqrt((x**2).mean()), lambda x: np.abs(x).max()
    for i, (what, size, limit) in enumerate((("series", rms, 5e-3), ("b-vectors", top, 1e-3), ("volume motion (mm)", top, 2e-2))):
        apart = [size(own[i] - x[i]) for x in runs]
        if name == "dwi":
            limit = 1.25 * np.median([size(runs[j][i] - runs[k][i]) for j in range(4) for k in range(j)])
            check(f"alone, {what}", np.median(apart), 0, limit)
        else:
            check(f"alone, {what}", apart[0], 0, limit)
            print(f"       with DIPY's own voxel sample: {apart[1]:.1e}")


def uncertainty(name, p):
    a, b, vox, pe = data.pair(name)
    print("uncertainty", name)
    cp, cm, u, info = s.sucor(a, b, vox, pe_axis=pe, return_info=True)
    seeds = range(20 if name.startswith("phantom") else 5)  # one map of 8 draws is too noisy to compare
    ref = [s.estimate_uncertainty(a, b, vox, field=u, corr_plus=cp, corr_minus=cm, info=info, pe_axis=pe, n_samples=8, seed=k) for k in seeds]
    g, r, o = c.geom(a.shape, vox, pe), c.Result(), c.Opts()
    L.sc_opts_default(C.byref(o))
    f = c.last(u, pe)
    r.field = f.ctypes.data_as(C.POINTER(c.D))
    if info.get("minus_affine") is not None:
        r.moved = 1
        r.A = c.dvec(np.ravel(info["minus_affine"]))
    A, B = c.last(a, pe), c.last(b, pe)
    new = lambda: np.empty(a.shape, np.float32, order="F")
    maps = lambda n, seed, *out: c.ok(L.sc_uncertainty(C.byref(g), ptr(A), ptr(B), C.byref(r), C.byref(o), 0, n, C.c_uint64(seed), p, *out))
    mis, sigma, sd = new(), C.c_double(-1), [new() for _ in seeds]
    maps(0, 0, None, None, C.byref(sigma))
    check("noise s.d., asked for alone", sigma.value, ref[0]["noise_sigma"], 1e-9, rel=True)
    for k in seeds:
        maps(8, k, None if k else ptr(mis), ptr(sd[k]), None)
    check("misfit", mis, ref[0]["misfit"], 1e-4, rms=True)
    m = a > 0.08 * a.max()
    x = np.stack([v[m] for v in sd] + [v["field_sd"][m] for v in ref])
    R, n, med = np.corrcoef(x), len(sd), np.median(x, 1)
    pairs = np.triu_indices(n, 1)
    cross, dipy, own = np.median(R[:n, n:]), np.median(R[n:, n:][pairs]), np.median(R[:n, :n][pairs])
    print(f"       field s.d. medians: C {np.round(med[:n], 4)}, DIPY {np.round(med[n:], 4)}")
    print(f"       r between seeds, median: C-DIPY {cross:.4f}, DIPY-DIPY {dipy:.4f}, C-C {own:.4f}")
    check("field s.d. median, relative", np.median(med[:n]) / np.median(med[n:]), 1, 0.1)
    # Can the maps be told apart? Even a perfect port has the lower correlation half of the time, so the labels are permuted.
    rng, gram, lm = np.random.default_rng(0), x @ x.T, np.log(med)
    labels = np.array([rng.permutation(np.r_[np.ones(n), -np.ones(n)]) for _ in range(5000)])
    for what, stat in (("map", lambda w: ((w @ gram) * w).sum(-1)), ("median", lambda w: np.abs(w @ lm)),
                       ("agreement within C or DIPY", lambda w: np.abs(((w > 0) @ R * (w > 0)).sum(-1) - ((w < 0) @ R * (w < 0)).sum(-1)))):
        q = np.mean(stat(labels) >= stat(np.r_[np.ones(n), -np.ones(n)][None]) * (1 - 1e-9))
        print(f"       field s.d. {what}: p = {q:.3f}")
        check(f"field s.d. {what} differs, 0.02 / 3 - p", max(0.02 / 3 - q, 0), 0, 0)  # three tests share the 0.02


if __name__ == "__main__":
    pool = c.pool(6)
    run, names = {"eddy": eddy, "uncertainty": uncertainty}.get("".join(sys.argv[1:2])), sys.argv[2:]
    if not run:
        run, names = stages, sys.argv[1:]
        numerics(pool)
    for d in names or ["phantom0", "phantom1", "phantom2"]:
        run(d, pool)
    print("FAILED: " + ", ".join(fails) if fails else "all within limits")
    sys.exit(bool(fails))
