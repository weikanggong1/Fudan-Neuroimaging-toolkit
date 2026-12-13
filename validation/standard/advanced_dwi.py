"""Extra diffusion tests. All paths refer to a separate subject's acquisition."""
import os
from pathlib import Path
import sys

import numpy as np
import nibabel as nib

NAMES = ("FNIT_topup", "FNIT_eddy", "FNIT_noddi")


def _topup(folder, out, device):
    from fnit import FNIT_topup
    from fnit.topup import TOPUPConfig

    image, acq = folder / "b0_pair.nii", folder / "acqparams.txt"
    values = np.loadtxt(acq, ndmin=2)
    if (nib.load(image).shape[3:] != (2,) or values.shape != (2, 4)
            or not np.all(np.isfinite(values)) or np.any(values[:, 3] <= 0)
            or not np.array_equal(values[0, :3], -values[1, :3])
            or not np.array_equal(np.sort(np.abs(values[0, :3])), [0, 0, 1])):
        raise ValueError("TOPUP requires two b0 volumes and two opposite, timed PE rows")
    cfg = TOPUPConfig(maximum_iterations=(2,) * 9)
    argv = ["topup", f"--imain={image}", f"--datain={acq}",
            f"--out={out / 'native'}", f"--fout={out / 'native_field'}",
            f"--iout={out / 'native_pair'}", f"--logout={out / 'topup.log'}",
            "--ssqlambda=1", "--regmod=bending_energy", "--estmov=1,1,1,1,1,0,0,0,0",
            "--minmet=0,0,0,0,0,1,1,1,1", "--splineorder=3", "--numprec=double",
            "--interp=spline", "--scale=1"]
    for opt, vals in (("warpres", cfg.warp_resolution_mm), ("subsamp", cfg.subsampling),
                      ("fwhm", cfg.fwhm_mm), ("miter", cfg.maximum_iterations),
                      ("lambda", cfg.regularization)):
        argv.append(f"--{opt}=" + ",".join(map(str, vals)))

    def run():
        return FNIT_topup(device=device, config=cfg).run(
            image, acq, out=out / "fnit", fout=out / "fnit_field.nii",
            iout=out / "fnit_pair.nii")

    return argv, run, [("field_hz", out / "fnit_field.nii", out / "native_field.nii", "image"),
                       ("corrected_b0", out / "fnit_pair.nii", out / "native_pair.nii", "image"),
                       ("motion", out / "fnit_movpar.txt", out / "native_movpar.txt", "topup_motion")]

def _validate(folder, corrected=False):
    prefix = "corrected" if corrected else "dwi"
    dwi, mask = folder / (prefix + ".nii"), folder / "mask.nii"
    bvec = folder / ("corrected.bvec" if corrected else "bvec")
    bval = folder / "bval"
    series, region = nib.load(dwi), nib.load(mask)
    b, g = np.loadtxt(bval).ravel(), np.loadtxt(bvec, ndmin=2)
    if (series.ndim != 4 or series.shape[3] != len(b) or g.shape != (3, len(b))
            or not np.isfinite(b).all() or not np.isfinite(g).all() or (b < 0).any()
            or not np.any(b < 100) or not np.any(b > 100)
            or np.any(np.linalg.norm(g[:, b > 100], axis=0) < 0.9)):
        raise ValueError("Need matching DWI, b-value and 3×N gradient files")
    support = np.asarray(region.dataobj)
    if (series.shape[:3] != region.shape or not np.isin(support, [0, 1]).all()
            or not support.any() or not np.allclose(series.affine, region.affine, rtol=0, atol=1e-4)):
        raise ValueError("Need a nonempty binary mask on the DWI grid")
    if corrected and len(np.unique(np.round(b[b > 100] / 100.))) < 2:
        raise ValueError("NODDI requires at least two nonzero diffusion shells")
    return dwi, mask, bvec, bval, len(b)


def _eddy(folder, out, device):
    from fnit import FNIT_eddy
    from fnit.eddy import EDDYConfig

    dwi, mask, bvec, bval, count = _validate(folder)
    acqp, index = folder / "acqparams.txt", folder / "index.txt"
    rows = np.loadtxt(acqp, ndmin=2)
    ids = np.loadtxt(index).ravel()
    if (rows.shape[1] != 4 or not np.isfinite(rows).all() or np.any(rows[:, 3] <= 0)
            or not np.all(np.sort(np.abs(rows[:, :3]), axis=1) == [0, 0, 1])
            or len(ids) != count or not np.isin(ids, np.arange(1, len(rows)+1)).all()):
        raise ValueError("Invalid phase-encoding, readout or volume index")
    cfg = EDDYConfig(niter=2, fwhm_mm=(4., 0.))
    argv = ["eddy_cuda", "diffusion", f"--imain={dwi}", f"--mask={mask}",
            f"--acqp={acqp}", f"--index={index}", f"--bvecs={bvec}", f"--bvals={bval}",
            f"--out={out / 'native'}", "--flm=quadratic", "--slm=linear", "--resamp=jac",
            "--niter=2", "--fwhm=4,0", "--ff=10", "--initrand=12345", "--nvoxhp=1000",
            "--repol", "--nthr=1"]

    def run():
        return FNIT_eddy(device=device, config=cfg).run(
            dwi, mask, acqp, index, bvec, bval, out=out / "fnit", gp_seed=12345, ref_scan_no=0)

    suffix = ".nii" if os.environ.get("FSLOUTPUTTYPE") == "NIFTI" else ".nii.gz"
    return argv, run, [("corrected_dwi", out / ("fnit" + suffix), out / "native.nii", "image", mask),
                       ("rotated_bvecs", out / "fnit.eddy_rotated_bvecs",
                        out / "native.eddy_rotated_bvecs", "matrix"),
                       ("motion", out / "fnit.eddy_parameters",
                        out / "native.eddy_parameters", "eddy_motion")]

def _noddi(folder, out, device):
    from fnit import FNIT_noddi
    from fnit.amico_noddi import AMICONODDIConfig

    dwi, mask, bvec, bval, _ = _validate(folder, corrected=True)
    python = os.environ.get("FNIT_AMICO_PYTHON", sys.executable)
    argv = [python, "-I", "-B", str(Path(__file__).resolve()), "--amico",
            str(dwi), str(mask), str(bvec), str(bval), str(out / "native")]

    def run():
        config = AMICONODDIConfig(lut_batch_size=100)
        return FNIT_noddi(method="amico", device=device, config=config).run(
            dwi, mask, bvec, bval, output_dir=out / "fnit", naming="amico")

    return argv, run, [(key, out / "fnit" / f"fit_{key}.nii.gz",
                        out / "native" / f"fit_{key}.nii.gz", "image", mask)
                       for key in ("NDI", "ODI", "FWF", "RMSE")]


def _amico(dwi, mask, bvec, bval, dest):
    # Separate process only. No reference library is imported by the toolkit.
    import importlib.metadata

    version = importlib.metadata.version("dmri-amico")
    if version != "2.0.3":
        raise RuntimeError(f"AMICO 2.0.3 required, found {version}")
    root = Path(dest).parent / "amico_cache"
    root.mkdir()
    os.environ.update(HOME=str(root), XDG_CACHE_HOME=str(root / ".cache"))
    import amico

    print(f"dmri-amico={version}", flush=True)
    amico.lut.precompute_rotation_matrices(12, 500)
    scheme = str(root / "acquisition.scheme")
    amico.util.fsl2scheme(bvalsFilename=bval, bvecsFilename=bvec, schemeFilename=scheme, bStep=100)
    model = amico.Evaluation(study_path=str(root), subject=".", output_path=dest)
    model.set_config("nthreads", 4)
    model.set_config("BLAS_nthreads", 1)
    model.load_data(dwi_filename=dwi, scheme_filename=scheme, mask_filename=mask, b0_thr=100)
    model.set_model("NODDI")
    model.generate_kernels(regenerate=True, lmax=12, ndirs=500)
    model.load_kernels()
    model.set_solver(lambda1=0.5, lambda2=0.001)
    model.set_config("doComputeRMSE", True)
    model.fit()
    model.save_results()


def build(name, inputs, out, device):
    """One extra directory per acquisition. Never substitute a standard subject."""
    if name not in NAMES:
        raise KeyError(name)
    if not inputs.get("extras"):
        raise ValueError("Supply a separate acquisition with DWI metadata")
    folder = Path(inputs["extras"]).resolve()
    return {"FNIT_topup": _topup, "FNIT_eddy": _eddy, "FNIT_noddi": _noddi}[name](
        folder, out, device)


if __name__ == "__main__":
    if len(sys.argv) != 7 or sys.argv[1] != "--amico":
        raise SystemExit("Use the paired runner to invoke this reference")
    _amico(*sys.argv[2:])
