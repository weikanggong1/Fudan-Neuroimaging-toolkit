"""Run the independent standard CPU EDDY protocol and bind its input and output files."""
import argparse
from pathlib import Path

from validation.standard.advanced_dwi import _eddy
from validation.standard.anatomy import digest
from validation.standard.run import external, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=10800)
    args = parser.parse_args()
    if args.timeout < 1 or args.threads < 1:
        parser.error("timeout and threads must be positive")
    data = args.data.resolve(strict=True)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    argv, _, files = _eddy(data, out, "cuda:0")
    argv = [f"--nthr={args.threads}" if opt.startswith("--nthr=") else opt for opt in argv]
    names = ("dwi.nii", "mask.nii", "bvec", "bval", "index.txt", "acqparams.txt")
    record = {"inputs": {name: digest(data / name) for name in names}}
    write(out / "started.json", record)
    record["seconds"] = external(argv, out, record, "FNIT_eddy", args.timeout)
    record["outputs"] = {pair[2].name: digest(pair[2]) for pair in files}
    record["outputs"]["native.eddy_outlier_map"] = digest(out / "native.eddy_outlier_map")
    write(out / "reference.json", record)
    print("eddy_cpu", record["seconds"])


if __name__ == "__main__":
    main()
