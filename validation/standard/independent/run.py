"""Run the diffusion benchmark on one or more prespecified acquisitions."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from validation.standard.gpu_reference import reserve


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
        cmd = [sys.executable, "-m", module, *map(str, items)]
        if not gpu:
            env["CUDA_VISIBLE_DEVICES"] = ""
            subprocess.run(cmd, env=env, check=True)
            return
        index = env.get("CUDA_VISIBLE_DEVICES", "")
        if not index.isdecimal():
            raise ValueError("Select one physical GPU with CUDA_VISIBLE_DEVICES")
        with reserve(index) as slot:
            env["CUDA_VISIBLE_DEVICES"] = slot["gpu_index"]
            subprocess.run(cmd, env=env, check=True)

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
                    if phase in ("reference", "score"):
                        options.extend(["--reference", root / "mm-gpu"])
                    call(mm, mode, *options, gpu=phase in ("reference", "gpu", "prepare"))
                else:
                    ref = root / "eddy_cuda" / str(index)
                    cand = root / "eddy" / str(index)
                    if phase == "reference":
                        call(
                            timer + "reference",
                            "--data",
                            data,
                            "--out",
                            ref,
                            "--timeout",
                            10800,
                            gpu=True,
                            threads=1,
                        )
                    elif phase == "gpu":
                        call(
                            timer + "measure",
                            "--data",
                            data,
                            "--out",
                            cand,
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
