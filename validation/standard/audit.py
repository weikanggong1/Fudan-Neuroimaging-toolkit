"""Verify each saved result and export paired wall times without local paths."""
import argparse
import csv
import json
from pathlib import Path
import statistics

import numpy as np
from .anatomy import digest
from .metrics import compare
from .prepare_data import SUBJECTS
from .run import EXTRA, PUBLIC_APIS

# A primary readout is only a table index. Detailed scores stay available.
READOUTS = {
    "fslmaths": ("smoothed_mean", "mae"), "flirt": ("warped", "r"),
    "mcflirt": ("warped", "r"), "fnirt": ("jacobian", "r"),
    "invwarp": ("displacement_mm", "mean_mm"), "convertwarp": ("displacement_mm", "mean_mm"),
    "applywarp": ("warped", "mae"), "mmorf": ("displacement_mm_foreground", "mean_mm"),
    "SynthStrip": ("mask", "dice"), "SynthSeg": ("segmentation", "dice"),
    "SynthSegPlus": ("combined", "dice"), "WMHSynthSeg": ("segmentation", "dice"),
    "SynthSR": ("image", "mae"), "SynthMorph": ("moved", "r"),
    "mri_robust_register": ("rigid_mm", "mean_mm"), "fslfast": ("pveseg", "dice"),
    "melodic": ("ica", "mean_abs_r"), "melodic_bids": ("ica", "mean_abs_r"),
    "dtifit": ("FA", "mae"), "bedpostx": ("f2", "r"),
    "probtrackx2": ("density", "r"), "dictionary_learning": ("dictionary", "mean_abs_r"),
    "dictionary_learning_streaming": ("dictionary", "mean_abs_r"),
}


def verify(folder, row, cache):
    if row["function"] in ("FNIT_probtrackx2", "FNIT_bedpostx"):
        from .tracking_gpu import verify_gpu
        verify_gpu(row)
    if row["function"] == "FNIT_eddy":
        from validation.eddy.gpu_reference import check_device
        check_device(row)
    if row["function"] == "FNIT_mmorf":
        from .mmorf_gpu import check_receipt
        check_receipt(row, row["gpu_uuid"], row["reference_s"])
        if digest(folder / "reference.log") != row["reference_log_sha256"]:
            raise ValueError("Changed MMORF GPU reference log")
    for key, score in row["metrics"].items():
        a, b = [folder / score[r+"_file"] for r in ("candidate", "reference")]
        if (a.samefile(b) or digest(a) != score["candidate_sha256"]
                or digest(b) != score["reference_sha256"]):
            raise ValueError(f"output changed in {folder} / {key}")
        if cache:
            name = row["function"]
            mask = None
            if name == "FNIT_dtifit":
                mask = cache / row["subject"] / "mask.nii"
            elif name in ("FNIT_melodic", "FNIT_melodic_bids"):
                mask = cache / row["subject"] / "bold_mask.nii"
            elif name == "FNIT_mmorf" and key.endswith("_foreground"):
                mask = folder / "ref/mask.nii"
            fresh = compare(a, b, score["kind"], mask)
            for metric, val in fresh.items():
                if isinstance(val, float):
                    if not np.isclose(val, score[metric], atol=1e-12, rtol=1e-9):
                        raise ValueError(f"score changed: {folder}, {key}, {metric}")
                elif metric == "signed_r":
                    if not np.allclose(val, score[metric], atol=1e-12, rtol=1e-9):
                        raise ValueError(f"component score changed: {folder}, {key}")
                elif val != score[metric]:
                    raise ValueError(f"metadata changed: {folder}, {key}, {metric}")
            score.update(fresh)


def _csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def collect(runs, out, cache=None, require_complete=False):
    accepted, failures = {}, []
    for root in runs:
        if not root.is_dir():
            raise FileNotFoundError(root)
        for path in sorted(root.glob("sub-*/FNIT_*/*/record.json")):
            row = json.loads(path.read_text())
            name, sub, rep = row["function"], row["subject"], row["repeat"]
            if (name not in PUBLIC_APIS or sub not in SUBJECTS
                    or path.parent != root / sub / name / str(rep)):
                raise ValueError(f"case binding mismatch: {path}")
            if row["status"] != "paired":
                failures.append((name, sub, rep, row["status"]))
                continue
            if (name, sub, rep) in accepted:
                raise ValueError(f"duplicate successful measurement: {path}")
            if not all(np.isfinite(row[k]) and row[k] > 0 for k in ("reference_s", "fnit_s")):
                raise ValueError(f"invalid timing: {path}")
            verify(path.parent, row, cache)
            accepted[name, sub, rep] = row
    if not accepted:
        raise ValueError("no verified records")
    expected = {n for n in PUBLIC_APIS if n not in EXTRA}
    missing = {(n, s) for n in expected for s in SUBJECTS} - {(n, s) for n, s, _ in accepted}
    if require_complete and missing:
        raise ValueError(f"incomplete standard cohort: {sorted(missing)}")
    details, scores, summary = [], [], []
    for (name, sub, rep), row in sorted(accepted.items()):
        separate = row.get("separate_host", False)
        data = dict(function=name, case=SUBJECTS.index(sub)+1, repeat=rep,
                    candidate=row["device"].split(":")[0], reference=row["reference"],
                    reference_device=row.get("reference_device", "unknown"),
                    separate_host=int(separate), fnit_s=row["fnit_s"], reference_s=row["reference_s"],
                    ratio=None if separate else row["reference_s"]/row["fnit_s"],
                    peak_allocated_bytes=row.get("allocated"), peak_reserved_bytes=row.get("reserved"),
                    converged=row.get("converged"))
        details.append(data)
        for output, items in row["metrics"].items():
            for metric, value in items.items():
                if isinstance(value, (int, float)):
                    scores.append(dict(function=name, case=data["case"], repeat=rep,
                                       output=output, metric=metric, value=value))
    for name in PUBLIC_APIS:
        records = [d for d in details if d["function"] == name]
        if not records:
            continue
        if len({(r["reference_device"], r["reference"], r["candidate"]) for r in records}) != 1:
            raise ValueError("Cannot aggregate different devices or reference programs")
        output, metric = READOUTS.get(name.removeprefix("FNIT_"), ("", ""))
        values = [r["value"] for r in scores if r["function"] == name
                  and r["output"] == output and r["metric"] == metric]
        def center(key):
            vals = [x[key] for x in records if x[key] is not None]
            return statistics.median(vals) if len(vals) == len(records) else None
        summary.append(dict(function=name, subjects=len({r["case"] for r in records}), n=len(records),
                            device=records[0]["candidate"], reference=records[0]["reference"],
                            reference_device=records[0]["reference_device"],
                            fnit_s=center("fnit_s"), reference_s=center("reference_s"),
                            median_ratio=center("ratio"), output=output, metric=metric,
                            scored=len(values), median=statistics.median(values) if values else None,
                            minimum=min(values) if values else None, maximum=max(values) if values else None))
    out.mkdir(parents=True, exist_ok=False)
    for label, table in (("results", summary), ("timings", details), ("scores", scores)):
        _csv(out / (label+".csv"), table)
    print(f"verified={len(accepted)}, failed_or_unavailable_attempts={len(failures)}, missing_pairs={len(missing)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, help="re-score outputs with the shared standard input masks")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    collect(args.runs, args.out, args.inputs, args.require_complete)
