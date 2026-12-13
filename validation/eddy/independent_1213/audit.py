"""Check CPU-only EDDY commands, receipts and all scientific outputs without refitting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from validation.standard.anatomy import digest

if __package__:
    from .prepare import NAMES, protocol, read, require, verify_data
else:
    from prepare import NAMES, protocol, read, require, verify_data

EXECUTABLE = "a1858f454d77e7869b829d9e84a3917fc782e27657d63511616e3c865a5ed577"


def reference_receipt(data, output, case):
    """Recompute hashes before trusting the CPU clock or any individual output."""
    verify_data(case, data)
    rec = read(output / "reference.json")
    command = [
        "eddy_cpu",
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
        "--nthr=8",
    ]
    require(
        rec["command"] == command
        and rec["executable"] == EXECUTABLE
        and rec["reference"] == "eddy_cpu"
        and rec["FSLOUTPUTTYPE"] == "NIFTI"
        and np.isfinite(rec["seconds"])
        and rec["seconds"] > 0,
        "Wrong binary, invocation or timing",
    )
    require(
        rec["inputs"]
        == {k: case["sha256"][k] for k in NAMES}
        == read(output / "started.json")["inputs"],
        "CPU ran on different inputs",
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
            require(np.isin(table, [0, 1]).all(), "Bad CPU outlier map")
    return {
        "case": case["case"],
        "split": case["split"],
        "seconds": rec["seconds"],
        "inputs": rec["inputs"],
        "outputs": rec["outputs"],
        "receipt": digest(output / "reference.json"),
    }


def audit(root, index, case):
    return reference_receipt(
        root / "input" / str(index), root / "eddy_cpu" / str(index), case
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--cases", type=int, nargs="+", choices=range(1, 5), default=[1, 2, 3, 4]
    )
    args = parser.parse_args()
    if len(set(args.cases)) != len(args.cases):
        parser.error("Duplicate case selection")
    _, frozen = protocol()
    rows = [audit(args.runs.resolve(), i, frozen["cases"][i - 1]) for i in args.cases]
    with args.out.open("x") as stream:
        json.dump(
            {"executable": EXECUTABLE, "verified": len(rows), "rows": rows},
            stream,
            indent=2,
            allow_nan=False,
        )
    print("Verified CPU references", len(rows))


if __name__ == "__main__":
    main()
