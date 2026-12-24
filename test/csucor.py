"""ctypes access to build/libsucor.so. Volumes are NumPy arrays (X, Y, Z)."""
import ctypes as C
import os
import pathlib

import numpy as np

L = C.CDLL(os.environ.get("SUCOR_LIB") or str(pathlib.Path(__file__).parent.parent / "build/libsucor.so"))
D, I, S, P = C.c_double, C.c_int, C.c_size_t, C.c_void_p


class Geom(C.Structure):
    _fields_ = [("d", I * 3), ("ax", I * 3), ("pos", I * 3), ("fs", S * 3), ("vox", D * 3), ("nline", S), ("nv", S)]


class Series(C.Structure):
    _fields_ = [("data", P), ("datatype", I), ("slope", D), ("inter", D), ("nt", I)]


class Opts(C.Structure):
    _fields_ = [("tau", D), ("refine", I), ("align", I), ("gain", I), ("field_scale", D), ("gpu", I)]


class Result(C.Structure):
    _fields_ = [("field", C.POINTER(D)), ("field_minus", C.POINTER(D)), ("field_unscaled", C.POINTER(D)), ("moved", I),
                ("A", D * 16), ("motion_mm", D), ("motion_deg", D), ("rms_log_gain", D)]


class Level(C.Structure):
    _fields_ = [("ss", I), ("fwhm", D), ("steps", I), ("sig_cross", D), ("sig_pe", D), ("max_step", D)]


class FluidOpts(C.Structure):
    _fields_ = [("lv", C.POINTER(Level)), ("nlv", I), ("pe_sigma_min", D), ("momentum", D), ("patience", I),
                ("max_scale", I), ("project", I), ("center", P), ("gpu", I), ("nifti_inputs", I)]


class EddyInfo(C.Structure):
    _fields_ = [("updates", D * 16)]


L.sc_pool_create.restype = P
L.sc_percentile.restype = D
L.sc_fft_create.restype = P


def ptr(a):
    return None if a is None else a.ctypes.data_as(P)


def ivec(v):
    return (I * len(v))(*[int(x) for x in v])


def dvec(v):
    return (D * len(v))(*[float(x) for x in v])


def pool(n):
    return P(L.sc_pool_create(n))


def ok(status):
    assert status == 0, f"status {status}"


def geom(shape, vox, pe):
    g = Geom()
    ok(L.sc_geom_init(C.byref(g), ivec(shape[:3]), dvec(vox), pe))
    return g


def last(v, pe, dtype=np.float64):
    return np.array(np.moveaxis(v, pe, -1), dtype=dtype, order="C")


def first(v, pe):
    return np.moveaxis(v, -1, pe)


def series(a):
    a = np.asfortranarray(a)
    code = {"uint8": 2, "int16": 4, "int32": 8, "float32": 16, "float64": 64, "uint16": 512}[a.dtype.name]
    s = Series(ptr(a), code, 1.0, 0.0, a.shape[3] if a.ndim == 4 else 1)
    s.keep = a
    return s


def estimate(a, b, vox, pe, p, **kw):
    g, o, r = geom(a.shape, vox, pe), Opts(), Result()
    L.sc_opts_default(C.byref(o))
    for k, v in kw.items():
        setattr(o, k, v)
    ok(L.sc_estimate(C.byref(g), ptr(last(a, pe)), ptr(last(b, pe)), C.byref(o), p, C.byref(r)))

    def take(q):
        return first(np.ctypeslib.as_array(q, tuple(g.d)).copy(), pe) if q else None

    fm, pre = np.empty(tuple(g.d)), (D * 16)()
    L.sc_eddy_minus(C.byref(g), C.byref(r), ptr(fm), pre)
    out = dict(field=take(r.field), field_minus=take(r.field_minus), moved=bool(r.moved), A=np.array(r.A).reshape(4, 4),
               eddy_minus=first(fm, pe), prealign=pre if r.moved else None)
    L.sc_result_free(C.byref(r))
    return out


def fluid(a, b, f, vox, pe, p, sched, center=None, pe_min=1.0, mom=0.95, patience=15, scale=4, project=0, gpu=0):
    g, x = geom(a.shape, vox, pe), last(f, pe)
    A, nit = dvec([0] * 16), ivec([0] * 4)
    ce = None if center is None else dvec(center)
    levels = (Level * len(sched))(*[Level(*x) for x in sched])
    nifti = int(a.flags.f_contiguous) + int(b.flags.f_contiguous)
    o = FluidOpts(levels, len(sched), pe_min, mom, patience, scale, project, C.cast(ce, P) if ce else None, gpu, nifti)
    ok(L.sc_fluid(C.byref(g), ptr(last(a, pe)), ptr(last(b, pe)), ptr(x), C.byref(o), p, A, nit))
    return first(x, pe), np.array(A).reshape(4, 4), list(nit)


def apply(data, field, vox, pe, sign, p, cubic=0, jacobian=1):
    g, out = geom(data.shape, vox, pe), np.empty(data.shape, np.float32, order="F")
    s = series(data)
    ok(L.sc_apply(C.byref(g), ptr(last(field, pe)), sign, cubic, jacobian, C.byref(s), p, ptr(out)))
    return out


def eddy(raw, bvals, bvecs, field, affine, pe, p, prealign=None, rounds=2):
    g, out = geom(raw.shape, np.linalg.norm(affine[:3, :3], axis=0), pe), np.empty(raw.shape, np.float32, order="F")
    s, bv, aff, info = series(raw), np.array(bvecs, float, order="C"), np.empty((raw.shape[3], 4, 4)), EddyInfo()
    ok(L.sc_eddy_series(C.byref(g), C.byref(s), dvec(bvals), ptr(bv), ptr(last(field, pe)), dvec(affine.ravel()),
                        None if prealign is None else dvec(np.ravel(prealign)), rounds, p, ptr(out), ptr(aff), C.byref(info)))
    return out, bv, aff, info


def sucor(a, b, vox, pe, p, **kw):
    r = estimate(a, b, vox, pe, p, **kw)
    r["plus"] = apply(a, r["field"], vox, pe, 1, p)
    r["minus"] = apply(b, r["field_minus"] if r["moved"] else r["field"], vox, pe, -1, p)
    r["A"] = r["A"] if r["moved"] else None
    return r
