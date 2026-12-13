"""Rigid registration on the coarse pyramid, with a portable native LTA receipt."""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time

if __package__:
    from .anatomy import digest
else:
    from anatomy import digest


NAME = "FNIT_mri_robust_register"
MAX_SIZE = 96
SATURATION = 50


def command(moving, fixed, output):
    return ["mri_robust_register", "--mov", str(moving), "--dst", str(fixed),
            "--lta", str(output), "--sat", str(SATURATION), "--maxsize", str(MAX_SIZE),
            "--maxit", "5", "--epsit", "0.01", "-verbose", "0"]


def build(name, inputs, out, device, *, ordered_cpu_irls=False):
    from fnit import FNIT_mri_robust_register

    if name != NAME:
        raise ValueError(f"Unknown registration task {name}")
    moving, fixed = inputs["raw_t1"], inputs["fixed"]
    candidate, native = out / "fnit.lta", out / "native.lta"

    def run():
        result = FNIT_mri_robust_register(
            moving, fixed, mode="rigid", device=device, saturation=SATURATION,
            ordered_cpu_irls=ordered_cpu_irls, pyramid_max_size=MAX_SIZE, iterations_per_level=5, stop_distance=0.01,
        )
        if str(device).startswith("cuda") and not result.report["device"].startswith("cuda"):
            raise RuntimeError("Requested CUDA registration did not run on CUDA")
        result.transform.save(candidate)

    return command(moving, fixed, native), run, [("rigid_mm", candidate, native, "lta")]


def compare_lta(left, right):
    """Evaluate the two world transforms at the same source-grid positions."""
    import numpy as np
    from nibabel.affines import apply_affine
    from fnit._transforms import load_lta, same_geometry

    a, b = load_lta(left), load_lta(right)
    if a.space != "world" or b.space != "world":
        raise ValueError("Both LTAs must use scanner RAS")
    if not same_geometry(a.source, b.source) or not same_geometry(a.target, b.target):
        raise ValueError("Mismatched LTA source or target geometry")
    axes = [np.linspace(0, n-1, 5) for n in b.source.shape]
    positions = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    ras = apply_affine(b.source.affine, positions)
    errors = np.linalg.norm(apply_affine(a.matrix, ras) - apply_affine(b.matrix, ras), axis=1)
    return dict(n=len(errors), mean_mm=float(errors.mean()), max_mm=float(errors.max()),
                p99_mm=float(np.percentile(errors, 99)), rms_mm=float(np.sqrt((errors**2).mean())))


def acquire(root, output, subject):
    def t1(s):
        return root / s / "ses-test" / "anat" / f"{s}_ses-test_T1w.nii.gz"

    moving, fixed = t1(subject), t1("sub-02" if subject == "sub-01" else "sub-01")
    case = output / subject / NAME
    case.mkdir(parents=True, exist_ok=False)
    native = case / "native.lta"
    argv = command(moving, fixed, native)
    binary = shutil.which(argv[0])
    if not binary:
        raise FileNotFoundError(argv[0])
    stamp = Path(os.environ.get("FREESURFER_HOME", ".")) / "build-stamp.txt"
    record = dict(argv=argv, executable=digest(binary), inputs=[digest(moving), digest(fixed)],
                  version=stamp.read_text().strip() if stamp.exists() else None,
                  host=platform.node(), function=NAME, subject=subject)
    with (case / "reference.log").open("w") as log:
        start = time.perf_counter()
        rc = subprocess.run(argv, cwd=case, stdout=log, stderr=subprocess.STDOUT,
                            timeout=1800).returncode
        record.update(seconds=time.perf_counter()-start, returncode=rc)
    ok = rc == 0 and native.is_file() and native.stat().st_size > 0
    if ok:
        record["output"] = digest(native)
    receipt = case / ("timing.json" if ok else "error.json")
    receipt.write_text(json.dumps(record, indent=2))
    print(subject, NAME, rc, round(record["seconds"], 3), flush=True)
    return ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    subjects = [f"sub-{i:02}" for i in range(1, 11)]
    parser.add_argument("--subject", choices=subjects, nargs="+", default=subjects)
    args = parser.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                      OPENBLAS_NUM_THREADS="1")
    results = [acquire(args.data.resolve(), args.out.resolve(), sub) for sub in args.subject]
    raise SystemExit(int(not all(results)))
