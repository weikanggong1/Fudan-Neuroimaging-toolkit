"""One command for every configured comparison, with explicit coverage per API."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

from .run import EXTRA, PUBLIC_APIS, write
from .advanced_dwi import NAMES

GROUP = {"FNIT_bwas", "FNIT_bigflica", "FNIT_superbigflica"}


def route(name, args):
    if name in args.plans:
        return "standard"
    if name in GROUP:
        return "group" if name in args.groups else None
    if name == "FNIT_eddy" and args.eddy_subset:
        return "eddy_subset"
    if name in NAMES:
        return "extras" if args.extras else None
    return None if name in EXTRA else "standard"


def invoke(module, arguments, env=None):
    return subprocess.run([sys.executable, "-m", "validation.standard."+module,
                           *map(str, arguments)], env=env).returncode


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    for flag in ("inputs", "fs-reference", "extras", "eddy-subset", "recipes", "gpu-lock"):
        p.add_argument("--"+flag, type=Path)
    p.add_argument("--group-config", type=Path, action="append", default=[])
    p.add_argument("--historical-fs-cpu", action="store_true", help="Replay an explicit FreeSurfer CPU reference")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--function", nargs="+", choices=sorted(PUBLIC_APIS))
    p.add_argument("--subject", nargs="+", help="Only for individual jobs on the standard cohort")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--timeout", type=int, default=3600)
    p.add_argument("--require-all", action="store_true")
    args = p.parse_args(argv)
    args.plans = json.loads(args.recipes.read_text()) if args.recipes else {}
    args.groups = {}
    if not isinstance(args.plans, dict) or args.plans.keys() - (PUBLIC_APIS.keys()-GROUP):
        p.error("unknown or group recipe, use --group-config for cohorts")
    for path in args.group_config:
        name = json.loads(path.read_text())["function"]
        if name not in GROUP or name in args.groups:
            p.error("unknown or duplicate group configuration")
        args.groups[name] = path
    names = args.function or list(PUBLIC_APIS)
    if len(set(names)) != len(names) or args.repeat < 1 or args.timeout < 1:
        p.error("supply distinct names, positive repeat and positive timeout")
    routes = {n: route(n, args) for n in names}
    if args.subject and any(r and r != "standard" for r in routes.values()):
        p.error("--subject selects ds000114 only. Specify the standard --function names")
    if args.repeat != 1 and "group" in routes.values():
        p.error("use independent output directories for group repeats")
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    report = {n: {"status": "pending", "job": r} if r else
              {"status": "unavailable", "reason": EXTRA[n]} for n, r in routes.items()}
    write(root/"coverage.json", report)
    failed = False
    for job in ("standard", "extras", "eddy_subset", "group"):
        tasks = [n for n, r in routes.items() if r == job]
        if not tasks:
            continue
        dest = root / job
        if job == "group":
            for name in tasks:
                summary = dest / name / "summary.json"
                rc = invoke("extra_group", ["--config", args.groups[name], "--summary", summary])
                item = json.loads(summary.read_text()) if summary.is_file() else {}
                ok = not rc and item.get("paired")
                report[name].update(status="paired" if ok else "failed", result=item)
                failed |= not ok
                write(root/"coverage.json", report)
            continue
        options = ["--out", dest, "--function", *tasks, "--device", args.device,
                   "--repeat", args.repeat, "--timeout", args.timeout]
        env = os.environ.copy()
        if args.gpu_lock:
            options.extend(["--gpu-lock", args.gpu_lock])
        if job == "standard":
            options.extend(["--data", args.data])
            if args.historical_fs_cpu:
                options.append("--historical-fs-cpu")
            if args.subject:
                options.extend(["--subject", *args.subject])
            for key in ("inputs", "fs_reference", "recipes"):
                if getattr(args, key):
                    options.extend(["--"+key.replace("_", "-"), getattr(args, key)])
        else:
            options.extend(["--extras", getattr(args, job)])
            env.update(OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
        rc = invoke("run", options, env)
        failed |= bool(rc)
        path = dest/"summary.json"
        summary = json.loads(path.read_text()) if path.is_file() else {}
        expected = args.repeat
        if job == "standard":
            from .prepare_data import SUBJECTS
            expected *= len(args.subject or SUBJECTS)
        for name in tasks:
            item = summary.get(name, {})
            ok = item.get("paired") == expected
            report[name].update(status="paired" if ok else "failed", expected=expected, result=item)
            failed |= not ok
        if job == "standard" and any(x.get("paired") for x in summary.values()):
            # Check the output identities again. Re-scoring with masks is optional
            # because a custom recipe may select a different comparison region.
            failed |= bool(invoke("audit", [dest, "--out", root/"tables"]))
        write(root/"coverage.json", report)
    paired = sum(v["status"] == "paired" for v in report.values())
    with (root/"coverage.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["function", "job", "status", "paired", "expected", "fnit_s",
                         "reference_s", "reason"])
        for name, info in report.items():
            result = info.get("result", {})
            writer.writerow([name, info.get("job"), info["status"], result.get("paired"),
                             info.get("expected"), result.get("fnit_s"), result.get("reference_s"),
                             info.get("reason")])
    print(f"Paired APIs: {paired}/{len(names)}. See {root/'coverage.csv'}")
    return int(failed or (bool(args.function or args.require_all) and paired != len(names)))


if __name__ == "__main__":
    raise SystemExit(main())
