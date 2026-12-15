"""Replay the complete FNIT file API against saved, byte-verified smoothwm references."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch

from fnit.recon_all.curvature_stats_python import write_curvature_stats


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    report = json.loads((args.reference / "report.json").read_text())
    if report["status"] != "complete" or not report["cases"]:
        raise ValueError("Expected completed benchmark_recon_full_curvature_stats output")
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for case in report["cases"]:
        h, index = case["hemisphere"], int(case["case_index"])
        if h not in ("lh", "rh"):
            raise ValueError("Invalid hemisphere")
        subject = args.reference / f"reference_{index}_{h}_0"
        inputs = [subject / "surf" / f"{h}.{name}" for name in ("smoothwm", "curv", "sulc")]
        if {p.name: sha(p) for p in inputs} != case["input_sha256"]:
            raise ValueError("The original inputs changed")
        expected = case["native_output_sha256"][0]
        if len(expected) != 9 or expected != case["native_output_sha256"][1]:
            raise ValueError("The reference runs are incomplete or inconsistent")
        for iteration in range(2):
            folder = args.output / f"{index}-{h}-{iteration}"
            torch.cuda.synchronize(args.device)
            start = time.perf_counter()
            trial = write_curvature_stats(
                subject_dir=subject, hemisphere=h, stats_file=folder / f"{h}.curv.stats",
                output_prefix=folder / f"{h}.smoothwm", device=args.device, angle_backend="source_libm")
            torch.cuda.synchronize(args.device)
            seconds = time.perf_counter() - start
            actual = {Path(p).name: sha(Path(p)) for p in trial["outputs"].values()}
            if actual != expected:
                raise ValueError("Reference file mismatch")
            rows.append(dict(case=index, hemisphere=h, seconds=seconds, equal_files=len(actual)))
            print(rows[-1], flush=True)
    (args.output / "report.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    from fnit.recon_all._command_pages import reconstruction_command_pages
    with reconstruction_command_pages():
        main()
