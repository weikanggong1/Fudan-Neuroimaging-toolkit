"""Re-read independent NIfTI and motion files, verify receipts and recompute all scores."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from validation.standard.anatomy import digest
from validation.standard.metrics import compare
from validation.standard.prepare_data import SUBJECTS
from validation.standard.run import write


def equivalent(current, stored):
    if isinstance(current, dict):
        return isinstance(stored, dict) and all(
            k in stored and equivalent(v, stored[k]) for k, v in current.items()
        )
    if isinstance(current, (tuple, list)):
        return (
            isinstance(stored, list)
            and len(current) == len(stored)
            and all(equivalent(x, y) for x, y in zip(current, stored))
        )
    if isinstance(current, float):
        return math.isfinite(current) and math.isclose(
            current, stored, rel_tol=1e-10, abs_tol=1e-12
        )
    return current == stored


def audit(p, posterior):
    x = json.loads(p.read_text())
    sub = x["subject"]
    if (
        sub not in SUBJECTS
        or sub not in p.parts
        or x["stage"] != "complete"
        or x["status"] != "paired"
    ):
        raise ValueError("Missing complete pair")
    if not x["device"].startswith("cuda") or not 0 < x["allocated"] <= 20_000_000_000:
        raise ValueError("Invalid GPU measurement")
    fn = x["function"]
    if not all(math.isfinite(x[k]) and x[k] > 0 for k in ("reference_s", "fnit_s")):
        raise ValueError("Invalid wall time")
    if fn == "FNIT_probtrackx2":
        from validation.standard.tracking_gpu import verify_gpu
        verify_gpu(x)
        mask = posterior / sub / "fnit/nodif_brain_mask.nii.gz"
        if digest(mask) != x["input_sha256"][mask.name]:
            raise ValueError("Posterior mask changed")
        for f, h in x["input_sha256"].items():
            if digest(mask.parent / f) != h:
                raise ValueError("Posterior changed")
    if fn == "FNIT_mmorf":
        from validation.standard.mmorf_gpu import check_receipt
        check_receipt(x, x["gpu_uuid"], x["reference_s"])
        if x["reference_log_sha256"] != digest(p.parent / "reference.log"):
            raise ValueError("Changed reference log")
        for f, h in x["shared_sha256"].items():
            if digest(p.parent / f) != h:
                raise ValueError("Shared inputs changed")
    for key, m in x["metrics"].items():
        left, right = (p.parent / m[side + "_file"] for side in ("candidate", "reference"))
        if (
            left.samefile(right)
            or digest(left) != m["candidate_sha256"]
            or digest(right) != m["reference_sha256"]
        ):
            raise ValueError("Invalid output identity")
        roi = None
        if key == "masked_density":
            roi = mask
        if key.endswith("_foreground"):
            roi = p.parent / "ref/mask.nii"
        if not equivalent(compare(left, right, m["kind"], roi), m):
            raise ValueError("Recomputed metrics changed: " + sub + " " + key)
    return dict(
        subject=sub,
        fnit_s=x["fnit_s"],
        reference_s=x["reference_s"],
        ratio=x["reference_s"] / x["fnit_s"],
        allocated=x["allocated"],
        record_sha256=digest(p),
        reference_binary=x["executable"],
        metrics=x["metrics"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--posterior", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    groups = {}
    for root in args.runs:
        env = json.loads((root / "environment.json").read_text())
        if "H200" not in str(env):
            raise ValueError("Wrong GPU model")
        for path in sorted(root.glob("sub-*/**/record.json")):
            fn = json.loads(path.read_text())["function"]
            row = audit(path, args.posterior)
            cases = groups.setdefault(fn, {})
            if row["subject"] in cases:
                raise ValueError("Repeated subject")
            cases[row["subject"]] = row
    report = {}
    for fn, cases in groups.items():
        rows = list(cases.values())
        if len({r["reference_binary"] for r in rows}) != 1:
            raise ValueError("Mixed reference binaries")
        out = {key: median(r[key] for r in rows) for key in ("fnit_s", "reference_s", "ratio")}
        out.update(
            n=len(rows),
            faster=sum(r["ratio"] > 1 for r in rows),
            peak=max(r["allocated"] for r in rows),
        )
        print(fn, out, flush=True)
        report[fn] = dict(summary=out, rows=rows)
    if not report:
        raise ValueError("No pairs found")
    write(args.out, report)


if __name__ == "__main__":
    main()
