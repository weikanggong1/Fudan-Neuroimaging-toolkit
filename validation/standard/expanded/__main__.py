"""Run one or several extended protocols in a fresh directory."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from validation.standard.prepare_data import SUBJECTS

MODULE = __package__ + "."
PAIRS = {"FNIT_mcflirt": "mcflirt", "FNIT_mmorf": "mmorf", "FNIT_probtrackx2": "probtrackx2"}
NAMES = tuple(PAIRS) + (
    "FNIT_fslvbm",
    "FNIT_convert_space",
    "FNIT_bwas",
    "FNIT_fMRIVolume_pipeline",
    "FNIT_newmsm",
    "FNIT_fMRISurface_pipeline",
)


def commands(fn, paths, out, subjects):
    """Yield an ordered list of modules and arguments. Never parse shell commands."""

    def get(key):
        if key not in paths or not isinstance(paths[key], str) or not paths[key]:
            raise ValueError("Missing path: " + key)
        return Path(paths[key]).expanduser().resolve()

    d = out / fn
    selected = ["--subject", *subjects]
    if fn in PAIRS:
        extra = ["--posterior", get("posterior")] if fn == "FNIT_probtrackx2" else []
        yield [
            MODULE + "expanded",
            "--task",
            PAIRS[fn],
            "--data",
            get("data"),
            "--inputs",
            get("inputs"),
            "--out",
            d,
            *extra,
            *selected,
        ]
        yield [MODULE + "audit_pairs", "--runs", d, "--out", out / (fn + ".json"), *extra]
    elif fn == "FNIT_fslvbm":
        common = [
            "--data",
            get("data"),
            "--template",
            get("gm"),
            "--refmask",
            get("refmask"),
            *selected,
        ]
        yield [MODULE + "vbm", "gpu", *common, "--weights", get("weights"), "--out", d / "gpu"]
        yield [
            MODULE + "vbm_native",
            *common,
            "--fsl",
            get("fsl"),
            "--fast",
            get("fast"),
            "--fsenv",
            get("fsenv"),
            "--out",
            d / "native",
        ]
        yield [
            MODULE + "vbm",
            "score",
            "--candidate",
            d / "gpu",
            "--reference",
            d / "native",
            "--refmask",
            get("refmask"),
            "--out",
            d / "scores",
            *selected,
        ]
    elif fn == "FNIT_convert_space":
        vbm = paths.get("vbm") or out / "FNIT_fslvbm/gpu"
        yield [
            MODULE + "space",
            "--assets",
            get("spaces"),
            "--wb",
            get("wb"),
            "--vbm",
            Path(vbm).expanduser().resolve(),
            "--out",
            d,
            *selected,
        ]
    elif fn == "FNIT_bwas":
        yield [MODULE + "bwas", "--data", get("abide"), "--source", get("bwas_cpu"), "--out", d]
        yield [
            "validation.bwas.benchmark_abide",
            "--bids-root",
            get("abide"),
            "--fnit-result",
            d / "candidate",
            "--upstream-source",
            get("bwas_cpu"),
            "--summary",
            d / "all_edges.json",
            "--device",
            "cuda:0",
        ]
    elif fn == "FNIT_fMRIVolume_pipeline":
        yield [
            MODULE + "volume",
            "--data",
            get("data"),
            "--out",
            d,
            "--template",
            get("template"),
            "--mask",
            get("mask"),
            "--weights",
            get("weights"),
            *selected,
        ]
    elif fn == "FNIT_newmsm":
        common = ["--root", d, "--assets", get("hcp"), *selected]
        yield [MODULE + "msm", "prepare", *common, "--wb", get("wb"), "--surfaces", get("surfaces")]
        yield [MODULE + "msm", "gpu", *common]
        yield [
            MODULE + "msm",
            "native",
            *common,
            "--binary",
            get("newmsm"),
            "--libraries",
            paths["msm_libs"],
        ]
        yield [MODULE + "msm_verify", "--root", d]
    elif fn == "FNIT_fMRISurface_pipeline":
        volume = paths.get("volume") or out / "FNIT_fMRIVolume_pipeline"
        for sub in subjects:
            yield [
                MODULE + "surface",
                "--data",
                get("data"),
                "--volume",
                Path(volume).expanduser().resolve(),
                "--surfaces",
                get("surfaces"),
                "--assets",
                get("hcp"),
                "--wb",
                get("wb"),
                "--subject",
                sub,
                "--out",
                d,
            ]
    else:
        raise ValueError("Unknown function")


def stage_environment(module):
    """Isolate the bilateral registration settings from other benchmarks."""
    if module in (MODULE + "msm", MODULE + "surface"):
        return dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="1",
                    OPENBLAS_NUM_THREADS="1")
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--function", choices=NAMES, nargs="+", required=True)
    p.add_argument("--subject", choices=SUBJECTS, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    subs = a.subject or SUBJECTS
    if len(set(subs)) != len(subs) or len(set(a.function)) != len(a.function):
        p.error("Duplicate subject or function")
    if a.subject and "FNIT_bwas" in a.function:
        p.error("ABIDE is a separate group and does not accept a ds000114 subject selector")
    paths = json.loads(a.config.read_text())
    out = a.out.resolve()
    plan = [c for name in NAMES if name in a.function for c in commands(name, paths, out, subs)]
    out.mkdir(parents=True, exist_ok=False)
    for cmd in plan:
        print(cmd[0], flush=True)
        subprocess.run([sys.executable, "-m", *map(str, cmd)], check=True,
                       env=stage_environment(cmd[0]))


if __name__ == "__main__":
    main()
