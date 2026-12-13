"""Alternate two FAST implementations on one GPU and verify all saved results."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import nibabel as nib
import torch

import fnit
from bench_pair import FAST, sha, store


def load_previous(checkout):
    source = checkout / "src/fnit"
    current = Path(fnit.__file__).resolve().parent
    if sha(source / "_nib.py") != sha(current / "_nib.py"):
        raise ValueError("Cannot share different image helpers")
    name = "fnit._previous_fast"
    spec = importlib.util.spec_from_file_location(name, source / "fast/__init__.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.TorchFAST


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("previous", "data", "old", "new", "out"):
        parser.add_argument("--" + flag, required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.cuda.set_per_process_memory_fraction(
        min(1., 20e9 / torch.cuda.get_device_properties(device).total_memory), device)
    models = {"old": load_previous(args.previous), "new": fnit.FNIT_fslfast}
    checks = {k: json.loads((getattr(args, k) / "timings.json").read_text()) for k in models}
    for receipt in checks.values():
        if not (receipt["complete"] and receipt["task"] == "fast"
                and receipt["cases"] == list(range(1, 11))):
            raise ValueError("Expected a complete ten-person FAST run")
    report = dict(gpu=torch.cuda.get_device_name(), threads=torch.get_num_threads(),
                  torch=str(torch.__version__), script_sha256=sha(__file__),
                  sources={k: checks[k]["source_sha256"] for k in models},
                  rows=[], complete=False)
    paths = {name: args.out / f"output_{name}.nii" for name in FAST}
    for i in range(1, 11):
        brain = args.data / f"batch{(i-1)%5+1}" / f"sub-{i:02}" / "FNIT_fslfast/1/brain.nii"
        fingerprint = sha(brain)
        ref = checks["old"]["rows"][i-1]["reference"]
        if ref != checks["new"]["rows"][i-1]["reference"] or ref["inputs"]["brain.nii"] != fingerprint:
            raise ValueError(f"Inconsistent inputs for {i}")
        a, b = ("old", "new") if i % 2 else ("new", "old")
        order = [a, b, a, b, b, a]
        trials = []
        for k in order:
            torch.cuda.synchronize()
            start = perf_counter()
            result = models[k](device=device)(brain)
            torch.cuda.synchronize()
            split = perf_counter()
            for key, field in FAST.items():
                nib.save(getattr(result, field), paths[key])
            torch.cuda.synchronize()
            end = perf_counter()
            del result
            if {key: sha(path) for key, path in paths.items()} != checks[k]["rows"][i-1]["candidate_sha256"]:
                raise ValueError(f"Different FAST output in case {i}, {k}")
            trials.append(dict(version=k, api_s=split-start, save_s=end-split, total_s=end-start))
        warm = {k: {field: median(r[field] for r in trials[2:] if r["version"] == k)
                    for field in ("api_s", "save_s", "total_s")} for k in models}
        x = warm["old"]["total_s"]
        y = warm["new"]["total_s"]
        report["rows"].append(dict(case=i, trials=trials, warm=warm, reference_s=ref["seconds"],
                                   old_s=x, new_s=y, speedup=x/y, fsl_over_old=ref["seconds"]/x,
                                   fsl_over_new=ref["seconds"]/y, all_files_verified=True))
        report["summary"] = {field: median(r[field] for r in report["rows"])
                             for field in ("old_s", "new_s", "speedup", "fsl_over_old", "fsl_over_new")}
        report["complete"] = i == 10
        store(args.out / "alternate.json", report)
        print(i, report["summary"], flush=True)


if __name__ == "__main__":
    main()
