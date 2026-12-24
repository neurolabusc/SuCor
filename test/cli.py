"""The command line against DIPY's own workflows: files, sidecars, readout, polarity, maps.

Both programs run on small phantoms, written as BIDS files in a temporary folder.
"""
import json
import pathlib
import subprocess
import sys
import tempfile

import nibabel as nib
import numpy as np

import data

ROOT = pathlib.Path(__file__).parents[1]
fails = []


def check(what, ok, detail=""):
    print(f"  {'ok  ' if ok else 'FAIL'} {what} {detail}")
    if not ok:
        fails.append(what)


def run(*args):
    return subprocess.run([ROOT / "bin/sucor", *map(str, args)], capture_output=True, text=True)


def close(what, a, b, limit, scale=None):
    a, b = np.asarray(nib.load(a).dataobj, float), np.asarray(nib.load(b).dataobj, float)
    d = np.sqrt(np.mean((a - b) ** 2)) / (scale or 1)
    check(what, a.shape == b.shape and d <= limit, f"rms {d:.1e} (limit {limit:g})")


def main(pe):
    from dipy.workflows.align import EddyCorrectionFlow, SUCORFlow

    raw, bvals, bvecs, field, affine = data.dwi_phantom(pe)
    a, b, _ = data.phantom(pe, raw.shape[:3])
    letter = "ijk"[pe]
    with tempfile.TemporaryDirectory() as tmp:
        t = pathlib.Path(tmp)

        def write(name, v, meta, dtype=np.int16, slope=None):
            i = nib.Nifti1Image(v if slope else v.astype(dtype), affine)
            i.set_data_dtype(dtype)
            i.header["descrip"] = b"kept"
            nib.save(i, t / f"{name}.nii.gz")
            if meta is not None:
                (t / f"{name}.json").write_text(json.dumps(meta, indent=1))
            return t / f"{name}.nii.gz"

        plus = write("sub-1_dir-PA_epi", a, dict(PhaseEncodingDirection=letter, TotalReadoutTime=0.05))
        minus = write("sub-1_dir-AP_epi", b, dict(PhaseEncodingDirection=letter + "-", TotalReadoutTime=0.05))
        if pe == 0:
            for cls in (nib.Nifti1Image, nib.Nifti2Image):
                bad = t / "bad-rank.nii"
                nib.save(cls(a.astype(np.int16), affine), bad)
                header = cls.header_class
                with bad.open("r+b") as f:
                    hdr = header.from_fileobj(f)
                    hdr["dim"][0] = 8
                    f.seek(0)
                    f.write(hdr.binaryblock)
                result = run(bad, minus, "--out_dir", t / "bad")
                check(f"{cls.__name__} invalid rank rejected", result.returncode > 0 and "cannot read" in result.stderr)
        # scaled integers; its metadata is inherited from a less specific sidecar
        bold = write("sub-1_task-rest_run-1_bold", np.stack([b, 0.9 * b, 1.1 * b], -1) * 0.37, None, np.uint16, slope=True)
        (t / "sub-1_task-rest_bold.json").write_text('{"PhaseEncodingDirection": "%s-", "TotalReadoutTime": 0.04}' % letter)
        SUCORFlow().run(str(plus), str(minus), bold_file=str(bold), uncertainty=True, out_dir=str(t / "d"), num_threads=4)
        r = run(plus, minus, "--bold_file", bold, "--uncertainty", "--out_dir", t / "c", "--num_threads=4")
        check("fMRI run", r.returncode == 0, r.stderr if r.returncode else "")
        check("polarity from the inherited sidecar", "polarity: minus" in r.stderr)
        check("readout ratio", "x 0.80000" in r.stderr)
        # limits: the largest difference among five DIPY runs with 1e-7 input noise; for the series, the smallest
        for name, limit in (("field", 0.17), ("jacobian", 0.038), ("compression", 0.039), ("misfit", 0.05), ("field_sd", 0.11)):
            close(name, t / f"c/sucor_{name}.nii.gz", t / f"d/sucor_{name}.nii.gz", limit)
        close("fMRI series", t / "c/sucor_bold.nii.gz", t / "d/sucor_bold.nii.gz", 0.066, scale=0.37 * a.mean())
        h, w = (nib.load(t / f"{x}/sucor_bold.nii.gz").header for x in "cd")
        check("header", h.get_data_dtype() == w.get_data_dtype() and h["descrip"] == w["descrip"] and np.allclose(h.get_best_affine(), affine))

        # stored integers without a scale factor
        whole = write("sub-1_task-whole_bold", np.stack([a, 0.8 * a], -1), None)
        SUCORFlow().run(str(plus), str(minus), bold_file=str(whole), pe_axis=pe, estimate_readout=1.0, apply_readout=1.0, skip_refine=True, out_dir=str(t / "di"))
        r = run(plus, minus, "--bold_file", whole, "--pe_axis", pe, "--estimate_readout", 1, "--apply_readout", 1, "--skip_refine", "--out_dir", t / "ci")
        check("integer fMRI run", r.returncode == 0, r.stderr if r.returncode else "")
        close("integer fMRI series", t / "ci/sucor_bold.nii.gz", t / "di/sucor_bold.nii.gz", 0.03, scale=a.mean())
        slope = [nib.load(t / f"{x}/sucor_bold.nii.gz").dataobj.slope for x in ("ci", "di")]
        check("its scale factor", abs(slope[0] / slope[1] - 1) < 0.02, f"C {slope[0]:.6g}, DIPY {slope[1]:.6g}")
        # a requested volume that is not a b0 falls back to the first b0
        np.savetxt(t / "pick.bval", [[1000, 0, 1000]], fmt="%g")
        three = write("three", np.stack([a * 0.3, a, a * 0.4], -1), None), write("three_minus", np.stack([b * 0.3, b, b * 0.4], -1), None)
        # files that share a stem with an input must not be read instead
        nib.save(nib.Nifti1Image(np.asarray(nib.load(three[0]).dataobj)[::-1], affine), t / "three.nii")
        v = nib.load(three[1])
        for name, x in (("pair.img.gz", np.asarray(v.dataobj)), ("pair.img", np.asarray(v.dataobj)[::-1])):
            nib.save(nib.Nifti1Pair(x, v.affine, dtype=v.get_data_dtype()), t / name)
        three = three[0], t / "pair.hdr.gz"
        r = run(*three, "--pe_axis", pe, "--bvalues_files_plus", t / "pick.bval", "--bvalues_files_minus", t / "pick.bval", "--skip_refine", "--out_dir", t / "p")
        run(plus, minus, "--skip_refine", "--out_dir", t / "q")
        check("the first b0 replaces a wrong b0_ref", "volume 1 is used" in r.stderr)
        close("and gives the same field", t / "p/sucor_field.nii.gz", t / "q/sucor_field.nii.gz", 0)
        (t / "pair.img.gz").unlink()
        check("an incomplete pair is refused, whatever shares its stem", all(run(three[0], t / x, "--pe_axis", pe, "--skip_refine", "--out_dir", t / "x").returncode for x in ("pair.hdr.gz", "pair.img.gz")))

        # nothing is replaced unasked, and an input never
        before = (t / "q/sucor_field.nii.gz").read_bytes(), minus.read_bytes()
        again = run(plus, minus, "--skip_refine", "--skip_align_arms", "--out_dir", t / "q")
        over = [run(plus, minus, "--skip_refine", "--out_dir", t / "y", "--out_plus", minus, *f) for f in ((), ("--force",))]
        over.append(run(plus, minus, "--skip_refine", "--out_dir", t / "new", "--out_plus", f"../{minus.name}"))
        over.append(run(plus, minus, "--skip_refine", "--skip_align_arms", "--out_dir", t / "q", "--force=false"))
        same = run(plus, minus, "--skip_refine", "--out_dir", t / "y", "--out_plus", "s.nii.gz", "--out_minus", "./s.nii.gz")
        check("existing files, inputs and doubled outputs are refused", all(x.returncode for x in (again, *over, same)) and not any((t / "y").iterdir())
              and before == ((t / "q/sucor_field.nii.gz").read_bytes(), minus.read_bytes()))
        (t / "q/sucor_field.nii.gz").write_bytes(b"old output")
        r = run(plus, minus, "--skip_refine", "--out_dir", t / "q", "--force")
        check("--force replaces outputs", r.returncode == 0 and before[0] == (t / "q/sucor_field.nii.gz").read_bytes())
        check("a zero readout time is refused", run(*[write(x, v, None) for x, v in (("PA0", a), ("AP0", b))], "--pe_axis", pe,
                                                   "--estimate_readout", 0.05, "--apply_readout", 0, "--out_dir", t / "x").returncode != 0)

        bad = write("sub-1_dir-XX_epi", b, dict(PhaseEncodingDirection=letter))
        check("same polarity is refused", run(plus, bad, "--out_dir", t / "x").returncode != 0 and not (t / "x").exists())
        moved = nib.load(minus)
        moved = nib.Nifti1Image(np.asarray(moved.dataobj), affine + np.outer([1, 0, 0, 0], [0, 0, 0, 1.0]))
        nib.save(moved, t / "moved.nii.gz")
        check("a shifted grid is refused", run(plus, t / "moved.nii.gz", "--pe_axis", pe, "--out_dir", t / "x").returncode != 0)
        plain = write("PA", a, None), write("AP", b, None)
        check("an unknown axis is refused", run(*plain, "--out_dir", t / "x").returncode != 0)

        dwi = write("dwi", raw, None)
        np.savetxt(t / "dwi.bval", bvals[None], fmt="%g")
        np.savetxt(t / "dwi.bvec", bvecs)
        fmm = write("field", field * np.linalg.norm(affine[:3, pe]), None, np.float32)
        args = [str(dwi), str(t / "dwi.bval"), str(t / "dwi.bvec")]
        EddyCorrectionFlow().run(*args, field_file=str(fmm), pe_direction=letter, out_dir=str(t / "d"), num_processes=4)
        r = run("eddy", *args, "--field_file", fmm, "--pe_direction", letter, "--out_dir", t / "c")
        check("eddy run", r.returncode == 0, r.stderr if r.returncode else "")
        close("eddy series", t / "c/eddy_corrected.nii.gz", t / "d/eddy_corrected.nii.gz", 5e-3, scale=raw.mean())
        # DIPY with other voxel samples: up to 1e-3
        x, y = (np.loadtxt(t / f"{k}/eddy_corrected.bvec") for k in "cd")
        check("b-vectors", x.shape == y.shape and np.abs(x - y).max() <= 1.5e-3, f"max {np.abs(x - y).max():.1e} (limit 0.0015)")
        check("b-values", np.array_equal(*(np.loadtxt(t / f"{k}/eddy_corrected.bval") for k in "cd")))
        # three volumes: a square table holds one row per axis
        first = write("dwi3", raw[..., :3], None)
        np.savetxt(t / "dwi3.bval", bvals[None, :3], fmt="%g")
        np.savetxt(t / "dwi3.bvec", bvecs[:, :3])
        r = run("eddy", first, t / "dwi3.bval", t / "dwi3.bvec", "--pe_direction", letter, "--out_dir", t / "e")
        y = np.loadtxt(t / "e/eddy_corrected.bvec")
        check("3 x 3 b-vectors keep their layout", np.abs(y - bvecs[:, :3]).max() < 0.1, f"max change {np.abs(y - bvecs[:, :3]).max():.2f}")
        hole = field.copy()
        hole[tuple(np.array(hole.shape) // 2)] = np.nan
        holed = raw.astype(np.float32)
        holed[0, 0, 0, 3] = np.nan
        r = run("eddy", write("holed", holed, None, np.float32), *args[1:], "--pe_direction", letter, "--out_dir", t / "x")
        check("a NaN in the series is refused", r.returncode != 0 and "finite" in r.stderr)
        for what, v in (("a NaN in the field", hole), ("a field of two volumes", np.stack([field, field], -1))):
            f = write("bad_field", v, None, np.float32)
            check(what + " is refused", run("eddy", *args, "--field_file", f, "--pe_direction", letter, "--out_dir", t / "x").returncode != 0)
        center = affine @ np.r_[np.array(raw.shape[:3]) / 2, 1]
        x, y = (np.einsum("ijk,j", np.loadtxt(t / f"{k}/eddy_affine.txt").reshape(4, 4, -1), center) for k in "cd")
        check("motion at the center", np.abs(x - y).max() <= 5e-2, f"max {np.abs(x - y).max():.1e} mm (limit 0.05)")


if __name__ == "__main__":
    import dipy

    check("DIPY version matches the reference", f"DIPY {dipy.__version__}" in run("--version").stdout.splitlines())
    for axis in map(int, sys.argv[1:] or (0, 1, 2)):
        print("PE axis", axis)
        main(axis)
    print("FAILED: " + ", ".join(fails) if fails else "all within limits")
    sys.exit(bool(fails))
