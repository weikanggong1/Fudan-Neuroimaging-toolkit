"""Check independent EDDY commands, receipts and all scientific outputs without refitting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from validation.eddy.gpu_reference import CUDA_SHA256, check_device
from validation.standard.anatomy import digest

if __package__:
    from .prepare import NAMES, protocol, read, require, verify_data
else:
    from prepare import NAMES, protocol, read, require, verify_data

CPU_SHA256 = "a1858f454d77e7869b829d9e84a3917fc782e27657d63511616e3c865a5ed577"


def reference_receipt(data, output, case, backend="cuda"):
    """Recompute hashes before trusting the independent clock or any individual output."""
    verify_data(case, data)
    rec = read(output / "reference.json")
    require(backend in ("cuda", "cpu"), "Unknown reference backend")
    if backend == "cuda":
        check_device(rec)
        require(rec["gpu"]["name"] == "NVIDIA H200", "Expected H200 reference")
    command = [
        "eddy_" + backend,
        "diffusion",
        f"--imain={data / 'dwi.nii'}",
        f"--mask={data / 'mask.nii'}",
        f"--acqp={data / 'acqparams.txt'}",
        f"--index={data / 'index.txt'}",
        f"--bvecs={data / 'bvec'}",
        f"--bvals={data / 'bval'}",
        f"--out={output / 'native'}",
        "--flm=quadratic",
        "--slm=linear",
        "--resamp=jac",
        "--niter=2",
        "--fwhm=4,0",
        "--ff=10",
        "--initrand=12345",
        "--nvoxhp=1000",
        "--repol",
        "--nthr=1" if backend == "cuda" else "--nthr=8",
    ]
    require(
        rec["command"] == command
        and rec["executable"] == (CUDA_SHA256 if backend == "cuda" else CPU_SHA256)
        and rec["reference"] == command[0]
        and (output / "native.eddy_command_txt").read_text().split() == command
        and rec["FSLOUTPUTTYPE"] == "NIFTI"
        and np.isfinite(rec["seconds"])
        and rec["seconds"] > 0,
        "Wrong binary, invocation or timing",
    )
    require(
        rec["inputs"]
        == {k: case["sha256"][k] for k in NAMES}
        == read(output / "started.json")["inputs"],
        "Reference ran on different inputs",
    )
    names = (
        "native.nii",
        "native.eddy_rotated_bvecs",
        "native.eddy_parameters",
        "native.eddy_outlier_map",
    )
    require(
        rec["outputs"] == {name: digest(output / name) for name in names},
        "Changed reference outputs",
    )
    dwi = nib.load(data / "dwi.nii")
    native = nib.load(output / "native.nii")
    require(
        native.shape == dwi.shape
        and np.isfinite(np.asarray(native.dataobj)).all()
        and np.allclose(dwi.affine, native.affine, atol=1e-3, rtol=0),
        "Bad native output geometry or data",
    )
    for name, shape in [
        (names[1], (3, 52)),
        (names[2], (52, 16)),
        (names[3], (52, 68)),
    ]:
        table = np.loadtxt(output / name, skiprows=int(name == names[3]))
        require(table.shape == shape and np.isfinite(table).all(), "Bad table " + name)
        if name == names[3]:
            require(np.isin(table, [0, 1]).all(), "Bad reference outlier map")
    return {
        "case": case["case"],
        "split": case["split"],
        "seconds": rec["seconds"],
        "inputs": rec["inputs"],
        "outputs": rec["outputs"],
        "receipt": digest(output / "reference.json"),
    }


def audit(root, index, case, backend="cuda"):
    return reference_receipt(
        root / "input" / str(index), root / ("eddy_" + backend) / str(index), case, backend
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--cases", type=int, nargs="+", choices=range(1, 5), default=[1, 2, 3, 4]
    )
    args = parser.parse_args()
    if len(set(args.cases)) != len(args.cases):
        parser.error("Duplicate case selection")
    _, frozen = protocol()
    rows = [audit(args.runs.resolve(), i, frozen["cases"][i - 1], args.backend) for i in args.cases]
    with args.out.open("x") as stream:
        json.dump(
            {"reference": "eddy_" + args.backend,
             "executable": CUDA_SHA256 if args.backend == "cuda" else CPU_SHA256,
             "verified": len(rows), "rows": rows},
            stream,
            indent=2,
            allow_nan=False,
        )
    print("Verified CPU references", len(rows))


if __name__ == "__main__":
    main()
