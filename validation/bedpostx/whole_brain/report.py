"""Collect verified, path-free per-case results and subject-level medians."""
import argparse
import json
from pathlib import Path
from statistics import median

import nibabel as nib
import numpy as np

from prepare import identity, write, digest
from score import describe

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def load_fit(root, label, meta):
    path = root/label/"receipt.json"
    fit = read(path)
    qc = read(root/(label+"_qc.json"))
    if (qc["receipt_sha256"] != digest(path) or fit["input_sha256"] != digest(root/"inputs.json")
            or qc["n"] != meta["nvoxels"] or qc["files"] != len(fit["outputs"])):
        raise ValueError("Unverified run")
    if label in ("fnit", "previous", "alternate"):
        if fit["script"] != digest(HERE/"fit.py") or any(
                fit["config"][k] != v for k,v in meta["config"].items()):
            raise ValueError("FNIT protocol changed")
    elif fit["script"] != digest(HERE/"reference.py") or fit["merge_script"] != digest(HERE/"merge.py"):
        raise ValueError("Reference scripts changed")
    return dict(fit, qc=qc)


def strata(root):
    mask = np.asanyarray(nib.load(root/"input/nodif_brain_mask.nii.gz").dataobj)>0
    x = np.asanyarray(nib.load(root/"input/data.nii.gz").dataobj)[mask]
    # No voxels removed from the main comparison. Inspect interpolation tails separately.
    negative = np.any(x < 0, axis=1)
    both = [np.asanyarray(nib.load(p).dataobj)[mask].astype(np.float64)
            for p in (root/"fnit/mean_f2samples.nii.gz", root/"fsl/mean_f2samples.nii")]
    return {key: describe(*(a[region] for a in both))
            for key, region in [("any_negative",negative), ("no_negative",~negative)] if region.any()}


def case(root, index):
    meta = identity(root)
    with_repeat = (root/"paired.json").exists()
    metrics = read(root/("paired.json" if with_repeat else "metrics.json"))
    if (meta["nvoxels"] != metrics["nvoxels"] or meta["config"]["model"] != metrics["model"] or
            meta["config"]["nfibres"] != metrics["nfibres"] or
            metrics["sha256"]["mask"] != meta["files"]["nodif_brain_mask.nii.gz"]):
        raise ValueError("Score input differs from fit")
    if with_repeat and metrics["fnit_vs_fsl"] != read(root/"metrics.json")["fnit_vs_fsl"]:
        raise ValueError("Primary scores changed on repeat")
    result = dict(case=index, inputs=meta, scores=metrics, figure=digest(root/"brain.png"))
    for key in ("fnit","fsl","repeat")[:2+int(with_repeat)]:
        fit = load_fit(root, key, meta)
        if any(fit["outputs"][name] != h or digest(root/key/name) != h
               for name,h in metrics["sha256"][key].items()):
            raise ValueError("Scored map differs from fit")
        result[key] = fit
    if result["fsl"]["seed"] != result["fnit"]["config"]["seed"]:
        raise ValueError("Unexpected base seed")
    if with_repeat and (result["repeat"]["seed"] != result["fsl"]["seed"]+1 or
                        result["repeat"]["target"] != result["fsl"]["target"] or
                        result["repeat"]["executable"] != result["fsl"]["executable"]):
        raise ValueError("Invalid seed repeat")
    if with_repeat:
        other = result["alternate"] = load_fit(root, "alternate", meta)
        if (other["config"] != dict(result["fnit"]["config"], seed=result["repeat"]["seed"])
                or other["core"] != result["fnit"]["core"]):
            raise ValueError("Invalid second FNIT fit")
        control = read(root/"fnit_repeat.json")
        if control["sha256"]["mask"] != metrics["sha256"]["mask"]:
            raise ValueError("Invalid second FNIT mask")
        for side, label in [("fnit","alternate"), ("fsl","fnit")]:
            if any(result[label]["outputs"][key] != h or digest(root/label/key) != h
                   for key,h in control["sha256"][side].items()):
                raise ValueError("FNIT repeat hashes changed")
        metrics["alternate_vs_fnit"] = control["fnit_vs_fsl"]
    if (root/"previous/receipt.json").exists():
        old = result["previous"] = load_fit(root, "previous", meta)
        new = result["fnit"]
        if old["config"] != new["config"] or not old["previous_eager"]:
            raise ValueError("Different baseline parameters")
        result["identical_previous"] = sum(old["outputs"][name] == h for name,h in new["outputs"].items())
        result["previous_ratio"] = old["fnit_s"]/new["fnit_s"]
    if meta["protocol"] == "dual":
        result["f2_by_input_signal"] = strata(root)
    result["ratio"] = result["fsl"]["native_s"]/result["fnit"]["fnit_s"]
    return result


def summary(rows):
    def describe_rows(get):
        v = [get(r) for r in rows]
        if any(x is None for x in v):
            return dict(n=sum(x is not None for x in v), median=None, min=None, max=None)
        return dict(n=len(v), median=median(v), min=min(v), max=max(v))

    groups = (("fnit_vs_fsl", "repeat_vs_fsl", "alternate_vs_fnit")
              if all("repeat" in r for r in rows) else ("fnit_vs_fsl",))
    report = dict(cases=len(rows), voxels=sum(r["inputs"]["nvoxels"] for r in rows),
                  fnit_s=describe_rows(lambda r:r["fnit"]["fnit_s"]),
                  native_s=describe_rows(lambda r:r["fsl"]["native_s"]),
                  speedup=describe_rows(lambda r:r["ratio"]),
                  peak_allocated=max(r["fnit"]["peak_allocated"] for r in rows),
                  peak_reserved=max(r["fnit"]["peak_reserved"] for r in rows))
    for side in groups:
        result = report[side] = dict(maps={}, axes={})
        fields = rows[0]["scores"][side]
        for name in fields["maps"]:
            result["maps"][name] = {k:describe_rows(lambda r:r["scores"][side]["maps"][name][k])
                                    for k in ("r","mae","rmse","bias","p99_abs")}
        for name in fields["axes"]:
            table = result["axes"][name] = {}
            for cutoff in ("all","0.05","0.1","0.2"):
                def axis(row):
                    return row["scores"][side]["axes"][name][cutoff]
                totals = {k:sum(axis(r)[k] for r in rows) for k in ("n","left_only","right_only","neither")}
                if sum(totals.values()) != report["voxels"]:
                    raise ValueError("Direction denominator is incomplete")
                table[cutoff] = dict(**totals, median_deg=describe_rows(lambda r:axis(r)["median_deg"]),
                                     p95_deg=describe_rows(lambda r:axis(r)["p95_deg"]))
        pairs = [r["scores"][side]["matching"]["top2"]["0.1"] for r in rows]
        result["top2_at_01"] = {k:sum(r[k] for r in pairs) for k in
                                 ("complete_voxels","ambiguous_voxels","swapped_voxels")}
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    cases = [case(root, i) for i,root in enumerate(args.case, 1)]
    if (len({r["inputs"]["files"]["data.nii.gz"] for r in cases}) != len(cases)
            or len({r["inputs"]["protocol"] for r in cases}) != 1
            or len({r["fnit"]["core"] for r in cases}) != 1
            or len({r["fsl"]["executable"] for r in cases}) != 1):
        raise ValueError("Cannot pool repeated scans, different software or different protocols")
    report = dict(summary=summary(cases), cases=cases,
                  scripts={f.name:digest(f) for f in sorted(HERE.glob("*.py"))})
    write(args.out,report)
    print("Verified",len(cases),"scans",report["summary"]["voxels"],"voxels")
