"""Run the diffusion benchmark on one or more prespecified acquisitions."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument(
        "--cases", type=int, choices=range(1, 5), nargs="+", default=[1, 2, 3, 4]
    )
    parser.add_argument("--function", choices=("both", "mmorf", "eddy"), default="both")
    parser.add_argument(
        "--phase",
        choices=("all", "prepare", "reference", "gpu", "score"),
        default="all",
    )
    parser.add_argument(
        "--outlier-statistics",
        choices=("pooled", "shell", "final_shell"),
        default="shell",
        help="EDDY only, selected on the GPU pass",
    )
    args = parser.parse_args()
    root = args.runs.resolve()
    if len(set(args.cases)) != len(args.cases):
        parser.error("Duplicate case")
    phases = (
        [args.phase]
        if args.phase != "all"
        else ["prepare", "reference", "gpu", "score"]
    )
    funcs = [args.function] if args.function != "both" else ["mmorf", "eddy"]
    mm = "validation.standard.independent.mm"
    cohort = "validation.eddy.independent_1213."
    timer = "validation.eddy.optimizations.20261213_h200."

    def call(module, *items, gpu=False, threads=4):
        env = dict(
            os.environ,
            OMP_NUM_THREADS=str(threads),
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS=str(threads),
            FSLOUTPUTTYPE="NIFTI_GZ",
        )
        if not gpu:
            env["CUDA_VISIBLE_DEVICES"] = ""
        subprocess.run(
            [sys.executable, "-m", module, *map(str, items)], env=env, check=True
        )

    for phase in phases:
        for index in args.cases:
            data = root / "input" / str(index)
            if phase == "prepare":
                if not data.exists():
                    call(cohort + "prepare", "--runs", root, "--cases", index)
                else:
                    from validation.eddy.independent_1213.score import identify

                    if identify(data)["case"] != index:
                        raise ValueError("Unexpected input binding")
            for function in funcs:
                print(phase, function, index, flush=True)
                if function == "mmorf":
                    mode = "native" if phase == "reference" else phase
                    options = ["--root", root / "mm", "--cases", index]
                    if phase == "prepare":
                        options.extend(["--inputs", data])
                    if phase in ("gpu", "score"):
                        options.extend(["--out", root / "mc-mm"])
                    call(mm, mode, *options, gpu=phase in ("gpu", "prepare"))
                else:
                    ref = root / "eddy_cpu" / str(index)
                    cand = root / "eddy" / str(index)
                    if phase == "reference":
                        call(
                            timer + "reference",
                            "--data",
                            data,
                            "--out",
                            ref,
                            "--threads",
                            8,
                            "--timeout",
                            10800,
                            threads=8,
                        )
                    elif phase == "gpu":
                        call(
                            timer + "measure",
                            "--data",
                            data,
                            "--out",
                            cand,
                            "--outlier-statistics",
                            args.outlier_statistics,
                            "--offset-model",
                            "linear",
                            gpu=True,
                        )
                    elif phase == "score":
                        source = Path(__file__).resolve().parents[3] / "src/fnit/eddy"
                        call(
                            cohort + "score",
                            "--data",
                            data,
                            "--reference",
                            ref,
                            "--candidate",
                            cand,
                            "--source",
                            source,
                            "--out",
                            cand / "paired.json",
                        )


if __name__ == "__main__":
    main()
