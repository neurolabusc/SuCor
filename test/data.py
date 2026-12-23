"""Image pairs for the comparisons with DIPY: a synthetic phantom and local datasets."""
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]


def phantom(pe=1, shape=(32, 36, 20), noise=4.0):
    """An ellipsoidal head with a sinus-like field; returns PE+, PE-, field."""
    from dipy.align.sucor import apply_field

    rng = np.random.default_rng(0)
    x = np.stack(np.meshgrid(*[np.linspace(-1, 1, n) for n in shape], indexing="ij"))
    r = np.sqrt((x**2 / np.array([0.75, 0.8, 0.85])[:, None, None, None] ** 2).sum(0))
    img = 600 / (1 + np.exp((r - 1) * 25)) * (1 + 0.5 * (np.sin(9 * x[0]) * np.cos(8 * x[1]) * np.cos(7 * x[2])))
    c = np.zeros(3)
    c[pe] = 0.5
    u = 3.0 * np.exp(-((x - c[:, None, None, None]) ** 2).sum(0) / 0.12) - 0.6 * x[(pe + 1) % 3]
    a, b = (apply_field(img, u, pe_axis=pe, pe_direction=d) for d in ("minus", "plus"))
    # whole numbers, as from a scanner: block averages are then exact, so Stage 2 ties cannot differ
    return np.rint(a + rng.normal(0, noise, shape)), np.rint(1.05 * b + rng.normal(0, noise, shape)), u


def files(name):
    if name in ("drdwi", "hbn", "csi"):
        folder = ROOT / "benchmark/local" / name
        return folder / "PA", folder / "AP"
    if name not in ("quick", "dwi"):
        raise KeyError(name)
    folder = ROOT / "benchmark/data" / name
    if not folder.is_dir():
        folder = ROOT.parent / "DiffusionBench" / name
    if name == "quick":
        return folder / "DWI_dir80_PA", folder / "DWI_dir80_AP"
    return tuple(next(folder.glob(f"*_dir-{arm}_dwi.bval")).with_suffix("") for arm in ("PA_run-23", "AP_run-22"))


def pair(name):
    """First volumes of a pair: PE+, PE-, voxel size, PE axis."""
    if name.startswith("phantom"):
        pe = int(name[-1])
        a, b, _ = phantom(pe)
        return a, b, [2.0, 2.2, 2.5], pe
    import nibabel as nib

    v = [nib.load(str(f) + ".nii.gz") for f in files(name)]
    x = [np.asarray(i.dataobj[..., 0] if i.ndim == 4 else i.dataobj, float) for i in v]
    return *x, [float(z) for z in np.sqrt((v[0].affine[:3, :3] ** 2).sum(0))], 1


def dwi_phantom(pe):
    """A small diffusion series with known motion and eddy fields: raw, bvals, bvecs, field, affine.

    The affine is oblique, and its determinant positive for PE axis 2.
    """
    # with 18 voxels along PE, DIPY's own motion estimates jump when its affine is rounded
    shape = (30, 20, 34) if pe == 2 else (30, 34, 18)
    import dipy.align.sucor_eddy as e

    rng = np.random.default_rng(0)
    a, _, u = phantom(pe, shape, noise=0)
    bvals = np.r_[0, np.full(12, 1000.0), 0, np.full(12, 2000.0)]
    g = rng.normal(size=(3, bvals.size))
    g = g / np.linalg.norm(g, axis=0) * (bvals > 0)
    affine = np.diag([2.0 if pe == 2 else -2.0, 2.2, 2.5, 1.0])
    affine[:3, :3] = e._rigid_about([0.2, -0.1, 0.3], [0, 0, 0], np.zeros(3))[:3, :3] @ affine[:3, :3]
    affine[:3, 3] = [31, -28, -17]
    zero, x = np.zeros(shape), np.linspace(-1, 1, shape[0])[:, None, None]
    out = []
    for v, b in enumerate(bvals):
        img = a * np.exp(-b * 4e-4 * (1 + 0.8 * x * g[0, v] ** 2))
        w = e._rigid_about(rng.normal(0, 0.008, 3), rng.normal(0, 0.4, 3), np.array(shape) / 2)
        c = [np.linspace(-1, 1, n).reshape([-1 if i == k else 1 for k in range(3)]) for i, n in enumerate(shape)]
        ed = np.broadcast_to(sum(q * s for q, s in zip(rng.normal(0, 0.4, 3), c)), shape).copy() * (b > 0)
        out.append(np.rint(e._joint_resample(img, zero, zero, w, pe, eddy=ed) + rng.normal(0, 3, shape)))
    return np.stack(out, -1).astype(np.int16), bvals, g, u, affine


def series(name, arm=0):
    """One diffusion series: raw (scaled), bvals, bvecs (3, N), affine."""
    import nibabel as nib

    f = str(files(name)[arm])
    i = nib.load(f + ".nii.gz")
    return np.asarray(i.dataobj, np.float32), np.loadtxt(f + ".bval"), np.loadtxt(f + ".bvec"), i.affine
