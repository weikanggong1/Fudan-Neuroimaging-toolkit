"""Score the three anatomy components independently of the connectome pipeline."""
import argparse
import json
from pathlib import Path
from statistics import median

import nibabel as nib
import numpy as np

from validation.standard.anatomy import digest
from validation.connectome_1213.anatomy import NAMES, paths, inputs


def read(path):
    return json.loads(path.read_text())


def compare(left, right, kind):
    a, b = nib.load(left), nib.load(right)
    if a.shape != b.shape or not np.allclose(a.affine, b.affine, atol=1e-4, rtol=0):
        raise ValueError("Different voxel grids")
    if kind == "five" and (a.ndim != 4 or a.shape[-1] != 5):
        raise ValueError("Invalid tissue images")
    x, y = a.get_fdata(dtype=np.float32), b.get_fdata(dtype=np.float32)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Non-finite values")
    if kind == "atlas" and (np.max(x) != 84 or np.max(y) != 84):
        raise ValueError("Invalid region count")
    if kind == "five" and not all(((z == 1) | (z == 0)).all() for z in (x, y)):
        raise ValueError("Expected binary channels")
    unequal = np.count_nonzero(x != y)
    support = int(np.count_nonzero(x)) + int(np.count_nonzero(y))
    if not support:
        raise ValueError("Both images empty")
    delta = np.abs(x-y)
    return dict(n=int(x.size), unequal=int(unequal), max_abs=float(delta.max()),
                mae=float(delta.mean(dtype=np.float64)),
                support_dice=float(2 * np.count_nonzero((x != 0) & (y != 0)) / support),
                max_affine_diff=float(np.max(abs(a.affine-b.affine))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cpu", "gpu", "subjects", "bindings", "download", "data", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--subject", nargs="+", default=[f"sub-{i:02}" for i in range(4, 9)])
    args = parser.parse_args()
    if len(args.subject) != len(set(args.subject)):
        parser.error("Repeated subject")
    rows = []
    for case in args.subject:
        seg, source = inputs(args, case)
        gpu, cpu = [read(base/case/"timing.json") for base in (args.gpu, args.cpu)]
        if (gpu["host"] != cpu["host"] or not gpu["host"] or "H200" not in gpu["device"]
                or not (0 < gpu["allocated"] <= gpu["reserved"] <= 20e9)):
            raise ValueError("Device or host mismatch")
        if rows and (rows[0]["source_sha256"] != gpu["source_sha256"]
                     or rows[0]["references"] != cpu["references"]):
            raise ValueError("Different software")
        for role, result in (("cpu", cpu), ("gpu", gpu)):
            if (result["script_sha256"] != digest(Path(__file__).with_name("anatomy.py"))
                    or result["role"] != role or result["subject"] != case
                    or any(result[key] != value for key, value in source.items())):
                raise ValueError("Receipt mismatch")
        row = dict(**source, case=case, source_sha256=gpu["source_sha256"], peak=gpu["allocated"],
                   reserved=gpu["reserved"], references=cpu["references"], device=gpu["device"],
                   torch=gpu["torch"], stages={})
        for name in NAMES:
            a, b = [paths(base/case)[name] for base in (args.gpu, args.cpu)]
            if (a.samefile(b) or digest(a) != gpu["outputs"][name] or digest(b) != cpu["outputs"][name]
                    or any(not (0 < r["seconds"][name] < float("inf")) for r in (gpu, cpu))):
                raise ValueError("Check independent outputs and times")
            row["stages"][name] = dict(cpu_s=cpu["seconds"][name], fnit_s=gpu["seconds"][name],
                                       ratio=cpu["seconds"][name]/gpu["seconds"][name],
                                       candidate_sha256=gpu["outputs"][name],
                                       reference_sha256=cpu["outputs"][name],
                                       **compare(a, b, name))
        rows.append(row)
        print(case, flush=True)
    summary = {}
    for name in NAMES:
        metrics = [row["stages"][name] for row in rows]
        summary[name] = {k: median(val[k] for val in metrics)
                         for k in ("cpu_s", "fnit_s", "ratio", "support_dice", "mae")}
        summary[name].update(unequal=sum(x["unequal"] for x in metrics), n=sum(x["n"] for x in metrics),
                             max_abs=max(x["max_abs"] for x in metrics),
                             faster=sum(x["ratio"] > 1 for x in metrics))
    print(summary)
    with args.out.open("x") as file:
        json.dump(dict(scope="fixed FreeSurfer T1 anatomy components only", n=len(rows),
                       summary=summary, rows=rows, checker_sha256=digest(__file__),
                       script_sha256=digest(Path(__file__).with_name("anatomy.py"))),
                  file, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
