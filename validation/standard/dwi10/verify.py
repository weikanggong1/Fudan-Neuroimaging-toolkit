"""Recompute paired ds003138 metrics and verify input, time and output receipts."""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import shutil
import statistics
import time

from validation.standard import advanced_dwi
from validation.standard.anatomy import digest
from validation.standard.metrics import compare
from validation.standard.run import write

eddy = importlib.import_module("validation.eddy.optimizations.20261213_h200.compare")
V = Path(advanced_dwi.__file__).resolve().parents[1]
MANIFEST = V / "dmri_pipeline/public10_20261002/dataset_manifest.json"
EPATH = Path(eddy.__file__).parent
TASKS = ("topup", "eddy", "noddi")


def require(valid, message):
    if not valid:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def binding(path, keys):
    return {key: digest(path / key) for key in keys}


def metric_equal(current, previous):
    if isinstance(current, dict):
        return isinstance(previous, dict) and current.keys() == previous.keys() and all(
            metric_equal(value, previous[k]) for k, value in current.items())
    if isinstance(current, float):
        return abs(current - previous) < 1e-12
    return current == previous


def locations(args, number, task):
    subject = args.manifest["subjects"][number - 1]
    if number == 1 and args.previous:
        source = args.previous / "extras" / subject
        if task == "eddy":
            return source, args.eddy_previous / "pair_v3_52_1_v3", args.eddy_previous / "native52"
        out = args.previous / "run1" / subject / ("FNIT_" + task)
        return source, out, out
    source = args.runs / "input" / subject
    if task == "eddy":
        reference = "eddy_cpu" if args.previous else "eddy_cuda"
        return source, args.runs / "eddy_gpu" / str(number), args.runs / reference / str(number)
    out = args.runs / task / str(number)
    return source, out, out


def validate_input(args, number, source):
    meta = read(source / "provenance.json")
    name = args.manifest["subjects"][number - 1]
    require((meta["dataset"], meta["version"], meta["subject"], meta["visit"]) ==
            ("ds003138", "1.0.1", name, "ses-1"), "Dataset or subject mismatch")
    if number > 1 or not args.previous:
        paths = [r for r in args.manifest["files"] if r["path"].startswith(name + "/ses-1/")
                 and "/anat/" not in r["path"]]
        require(len(paths) == len(meta["sources"]) == 18, "Wrong source count")
        for raw, info in zip(paths, meta["sources"]):
            f = args.runs / "raw" / raw["path"]
            require(raw["path"] == info["path"] and raw["size"] == f.stat().st_size and
                    digest(f) == info["sha256"], "Original DWI file changed")
            if "sha256" in raw:
                require(raw["sha256"] == info["sha256"], "SHA-256 differs from fixed manifest")
            else:
                import hashlib
                require(hashlib.new(raw["content_digest_algorithm"], f.read_bytes()).hexdigest()
                        == raw["content_digest"], "Upstream digest differs from fixed manifest")
    else:
        require(meta["sha256"] == read(V / "standard/advanced_dwi.public.json")["inputs"],
                "First scan does not match published inputs")
    return meta


def score_eddy(args, i, source, output, ref, meta):
    config, row = eddy.measurement(output)
    old = read(EPATH / "full52.json")
    historical = bool(args.previous)
    for key in ("filetype", "output_fov", "iterations", "profile", "topup", "threads", "device"):
        require(config[key] == old["meta"][key], "Different EDDY setting " + key)
    names = ("dwi.nii", "mask.nii", "index.txt", "bval", "bvec", "acqparams.txt")
    inputs = binding(source, names)
    require(config["inputs"] == inputs and all(meta["sha256"][k] == v for k, v in inputs.items()),
            "EDDY input mismatch")
    source_root = V.parent / "src/fnit/eddy"
    if historical:
        require(config["source"] == old["source"]["after"] and config["script"] == old["meta"]["script"],
                "Different historical EDDY source")
    else:
        actual = {str(p.relative_to(source_root)): digest(p) for p in source_root.rglob("*.py")}
        qc = read(output / "1/fnit.eddy_qc.json")
        require(config["source"] == actual and config["script"] == digest(EPATH / "measure.py"),
                "Current EDDY implementation changed")
        require(config.get("outlier_check") == qc.get("outlier_check") == "within_shell_after_registration"
                and qc["gp_seed_override"] == 12345 and qc["tf32"] and qc["output_fov"] == config["output_fov"],
                "Current EDDY QC does not match the prepared protocol")
    full = read(ref / "reference.json")
    require(full["outputs"] == binding(ref, full["outputs"]), "Modified native EDDY output")
    native = eddy.verify_reference(ref, config, backend="cpu" if historical else "cuda")
    if historical:
        require(native["options"] == old["fsl"]["options"] and
                native["executable"] == old["fsl"]["executable"] == digest(shutil.which("eddy_cpu")),
                "Historical EDDY reference changed")
    scores = eddy.score(output / "1", ref, source / "mask.nii")
    if i != 1 or not args.previous:
        argv, _, _ = advanced_dwi.build("FNIT_eddy", {"extras": source}, ref, "cuda:0")
        if historical:
            argv[0], argv[-1] = "eddy_cpu", "--nthr=8"
        require(argv == full["command"], "Unexpected EDDY command")
    if i == 1 and args.previous:
        require(row["seconds"] == old["after"]["seconds"][0] and row["outputs"] == old["outputs"]
                and native == old["fsl"] and metric_equal(scores, old["default"]),
                "First scan no longer matches public full-FOV EDDY")
    return dict(inputs=inputs, fnit_s=row["seconds"], reference_s=native["seconds"],
                implementation="archived" if historical else "current",
                reference=full["reference"], reference_gpu=full.get("gpu"),
                peak_bytes=row["allocated"], reference_executable=native["executable"],
                candidate_outputs=row["outputs"], reference_outputs=native["outputs"],
                metrics=scores, stage_s=row["stages_s"], candidate_source_sha256=digest(output/"metadata.json"),
                reference_receipt=digest(ref/"reference.json"), candidate_receipt=digest(output/"1/timing.json"))


def score_other(args, i, task, source, output, ref, meta):
    name = "FNIT_" + task
    x = read(output / ("rescored.json" if i == 1 and args.previous else "record.json"))
    f = read(output / "candidate.json")
    ref_file = ref / ("ref.json" if i == 1 and args.previous else "reference.json")
    g = read(ref_file)
    require(x["function"] == name and x["subject"] == source.name and x["repeat"] == 1 and
            x["status"] == "paired" and x["stage"] == "complete", "Unexpected record")
    require(x["fnit_s"] == f["fnit_s"] and x["reference_s"] == g["reference_s"] and
            x["gpu"] == "NVIDIA H200" and x["threads"] == 2, "Timing receipt mismatch")
    data = source
    expected = meta["sha256"]
    names = ("b0_pair.nii", "acqparams.txt")
    if task == "noddi":
        names = ("corrected.nii", "corrected.bvec", "mask.nii", "bval")
        if i != 1 or not args.previous:
            data = args.runs / "fixed" / str(i)
            fixed = read(data / "binding.json")
            fit = args.runs / "eddy_gpu" / str(i)
            require(fixed["source"] == digest(source / "provenance.json") and
                    fixed["metadata"] == digest(fit / "metadata.json") and
                    fixed["timing"] == digest(fit / "1/timing.json"), "Wrong upstream EDDY fit")
            expected = fixed["files"]
            import nibabel as nib
            import numpy as np
            a, b = (nib.load(p) for p in (data / "corrected.nii", fit / "1/fnit.nii.gz"))
            require(np.array_equal(a.affine,b.affine) and np.array_equal(np.asanyarray(a.dataobj),
                    np.asanyarray(b.dataobj)) and digest(data/"corrected.bvec") == digest(
                    fit / "1/fnit.eddy_rotated_bvecs"), "Different corrected data")
    inputs = binding(data, names)
    require(all(expected[k] == v for k, v in inputs.items()), "Input changed")
    if i != 1 or not args.previous:
        require(inputs == f["inputs"] == g["inputs"] == x["inputs"] and
                x["candidate_receipt"] == digest(output / "candidate.json") and
                x["reference_receipt"] == digest(ref_file) and
                f["host"] == g["host"] and f["adapter"] == g["adapter"] == digest(advanced_dwi.__file__),
                "Different run or implementation")
    argv, _, pairs = advanced_dwi.build(name, {"extras": data}, output, "cuda:0")
    argv = list(map(str, argv))
    if task == "noddi" and i == 1 and args.previous:
        require(argv[4:] == g["command"][4:], "Different AMICO options")
    else:
        require(argv == g["command"], "Different reference command")
    require(digest(shutil.which(argv[0])) == g["executable"], "Different executable")
    m, cand, native = {}, {}, {}
    for key, a, b, kind, *mask in pairs:
        require(not a.samefile(b), "Shared result")
        item = x["metrics"][key]
        cand[key], native[key] = digest(a), digest(b)
        require(item["candidate_sha256"] == cand[key] and item["reference_sha256"] == native[key],
                "Output hash mismatch")
        score = compare(a, b, kind, *mask)
        require(metric_equal(score, {k:item[k] for k in score}), "Measured scores changed")
        m[key] = score
    if i != 1 or not args.previous:
        require(f["outputs"] == cand and g["outputs"] == native, "Different source file")
    else:
        initial = read(V / "standard/advanced_dwi.public.json")["cases"][name]
        require(initial["fnit_s"] == f["fnit_s"] and initial["reference_s"] == g["reference_s"] and
                all(initial["metrics"][k]["candidate_sha256"] == cand[k] and
                    initial["metrics"][k]["reference_sha256"] == native[k] for k in m),
                "First scan does not match the release")
    return dict(inputs=inputs, fnit_s=f["fnit_s"], reference_s=g["reference_s"],
                peak_bytes=f["allocated"], reference_executable=g["executable"],
                candidate_outputs=cand, reference_outputs=native, metrics=m,
                candidate_receipt=digest(output / "candidate.json"), reference_receipt=digest(ref_file))


def reduce_rows(rows):
    med = statistics.median
    groups = {}
    for task in TASKS:
        active = [e for e in rows if e["task"] == task]
        if not active:
            continue
        require(len(active) == len({e["case"] for e in active}), "Duplicate case")
        metrics = {}
        for label, items in active[0]["metrics"].items():
            metrics[label] = {key:med(e["metrics"][label][key] for e in active)
                              for key in items if key in ("mae","rmse","max_abs","p99_abs","r",
                              "translation_mae_mm","rotation_mae_rad","differing")
                              and all(key in e["metrics"][label] for e in active)}
        groups[task] = dict(n=len(active), cases=[e["case"] for e in active],
                            fnit_s=med(e["fnit_s"] for e in active),
                            reference_s=med(e["reference_s"] for e in active),
                            paired_ratio=med(e["ratio"] for e in active), metrics=metrics,
                            peak_bytes=max(e["peak_bytes"] for e in active))
    return groups


def selection_options(parser):
    parser.add_argument("--cases", type=int, nargs="+", default=list(range(1, 11)), choices=range(1, 11))
    parser.add_argument("--tasks", nargs="+", default=list(TASKS), choices=TASKS)


def validate_selection(args, parser):
    if len(set(args.cases)) != len(args.cases) or len(set(args.tasks)) != len(args.tasks):
        parser.error("Duplicate case or task")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "previous", "eddy-previous", "out"):
        parser.add_argument("--" + name, type=Path, required=name in ("runs", "out"))
    selection_options(parser)
    parser.add_argument("--watch", type=int, default=0)
    args = parser.parse_args()
    validate_selection(args, parser)
    if bool(args.previous) != bool(args.eddy_previous):
        parser.error("Supply both previous directories together")
    if args.watch < 0:
        parser.error("Polling interval cannot be negative")
    for name in ("previous", "eddy_previous", "runs"):
        if getattr(args, name):
            setattr(args, name, getattr(args, name).resolve(strict=True))
    expected = len(args.cases) * len(args.tasks)
    args.manifest = read(MANIFEST)
    args.out.mkdir(parents=True, exist_ok=False)
    rows, complete = [], set()
    while True:
        changed = False
        for i in args.cases:
            for task in args.tasks:
                if (i, task) in complete:
                    continue
                source, out, ref = locations(args, i, task)
                if i != 1 or not args.previous:
                    if task == "eddy":
                        if not (out / "1/timing.json").is_file() or not (ref/"reference.json").is_file():
                            continue
                    elif not (out/"record.json").is_file():
                        continue
                meta = validate_input(args, i, source)
                r = (score_eddy(args, i, source, out, ref, meta) if task == "eddy" else
                     score_other(args, i, task, source, out, ref, meta))
                require(min(r["fnit_s"], r["reference_s"]) > 0 and r["peak_bytes"] > 0 and
                        r["peak_bytes"] <= 20_000_000_000, "Invalid timing or GPU peak")
                r.update(case=i, task=task, ratio=r["reference_s"]/r["fnit_s"], reused=(i == 1 and bool(args.previous)))
                write(args.out / f"{task}-{i:02d}.json", r)
                print(time.strftime("%F %T"), i, task, r["fnit_s"], r["reference_s"], r["ratio"], flush=True)
                rows.append(r)
                complete.add((i, task))
                changed = True
        if changed or not (args.out / "verified.json").exists():
            rows.sort(key=lambda v:(v["task"],v["case"]))
            report = dict(dataset="ds003138", version="1.0.1", manifest=digest(MANIFEST),
                          complete=len(rows) == expected, verified=len(rows), expected=expected,
                          selected_cases=args.cases, selected_tasks=args.tasks, full_cohort=len(rows) == 30,
                          reference=("FSL and AMICO CPU" if args.previous or "eddy" not in args.tasks
                                     else "FSL EDDY-CUDA on H200, TOPUP and AMICO on CPU"),
                          candidate="H200", summary=reduce_rows(rows),
                          verifier=digest(__file__), rows=rows)
            write(args.out / "verified.json", report)
        if len(rows) == expected:
            break
        if not args.watch:
            raise SystemExit("Partial set. See verified.json")
        time.sleep(args.watch)


if __name__ == "__main__":
    main()
