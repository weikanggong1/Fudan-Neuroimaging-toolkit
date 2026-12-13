"""Verify and score a paired raw 117-volume TBSS or MMORF result."""

from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
import argparse
import json
from validation.dmri_pipeline.public10_20261002 import compare_public10 as compare


def read(path):
    return json.loads(path.read_text())


def verify(ok, msg):
    if not ok:
        raise ValueError(msg)


def commandtime(path):
    start, end = map(float, (path / "start_end_s.txt").read_text().split())
    verify(end > start, "Invalid wall timer")
    return end - start


def file(path):
    return {"sha256": compare.file_hash(path)}


def verified_gpu(step):
    verify(
        step.get("gpu_samples", 0) > 0
        and step["sampled_process_gpu_memory_peak_mib"] > 0
        and step["gpu_uuid"].startswith("GPU-")
        and "H200" in step["gpu_name"]
        and step["seconds"] > 0
        and step["gpu_queue_seconds"] >= 0
        and step["pid"] > 0
        and step["returncode"] == 0,
        "No confirmed H200 execution",
    )
    return step["seconds"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--shared", required=True)
    ap.add_argument("--case", type=int, required=True)
    ap.add_argument("--branch", choices=("tbss", "mmorf"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    verify(not a.out.exists(), "Cannot overwrite results")
    root = a.root
    gpu = root / a.gpu
    ref = root / a.reference
    shared = root / a.shared
    name = "case%02d" % a.case
    inp = root / "input" / name
    raw = inp / "raw"
    templates = root / "templates"
    manifest = read(inp / "input_manifest.json")
    verify(
        manifest["case"] == name
        and manifest["shape"] == [120, 120, 68, 117]
        and manifest["decoded_acquired_values_preserved"],
        "Input binding failed",
    )
    for k, v in manifest["raw_files"].items():
        verify(compare.file_hash(raw / k) == v["sha256"], "Changed acquisition")
    for meta in read(templates / "manifest.json"):
        f = templates / meta["filename"]
        verify(
            compare.file_hash(f) == meta["sha256"] and f.stat().st_size == meta["size"],
            "Changed template",
        )
    cand = read(gpu / "report.json")
    verify(
        cand["status"] == "complete"
        and cand["case_id"] == name
        and cand["registration_backend"] == a.branch
        and cand["output_contract"]["passed"],
        "Missing candidate outputs",
    )
    verify(
        cand["parameters"]["eddy_gp_seed"] == 12345
        and cand["runtime"]["gpu_name"] == "NVIDIA H200"
        and not cand["runtime"]["autocast_enabled_after_run"],
        "Candidate settings",
    )
    verify(
        cand["memory"]["peak_allocated_bytes"] <= 20_000_000_000,
        "Device budget exceeded",
    )
    total = {
        "fnit_command_s": commandtime(gpu),
        "fnit_api_s": cand["timing"]["api_wall_seconds"],
    }
    reference = read(shared / "report.json")
    verify(
        reference["case_id"] == name
        and reference["status"] == "complete"
        and reference["registration_backend"] == "tbss"
        and reference["all_maps_saved_and_finite"]
        and reference["parameters"]["eddy_iterations"] == 8
        and reference["parameters"]["gp_seed"] == 12345
        and all(not s["returncode"] for s in reference["subprocess_steps"])
        and reference["FSL_binaries"]["eddy_cuda"]["sha256"]
        == "7776ee201ef3a9827b5ccb5c8b70159b26faef9605d179791390075735d6b29b",
        "Incomplete official reference",
    )
    steps = [s for s in reference["subprocess_steps"] if s["uses_gpu"]]
    verify(
        [s["step"] for s in steps] == ["independent_official_synthstrip", "eddy"]
        and steps[-1]["program"] == "eddy_cuda",
        "Invalid GPU protocol",
    )
    total["official_b0_synthstrip_gpu_s"], total["official_eddy_gpu_s"] = map(
        verified_gpu, steps
    )
    total["shared_queue_s"] = sum(s["gpu_queue_seconds"] for s in steps)
    verify(
        abs(total["shared_queue_s"] - reference["gpu_queue_seconds"]) < 1e-5,
        "Inconsistent queue time",
    )
    if a.branch == "tbss":
        roi = templates / "FMRIB58_FA_1mm.nii.gz"
        verify(ref.resolve() == shared.resolve(), "TBSS reference mix-up")
        total["mixed_command_s"] = commandtime(ref) - total["shared_queue_s"]
        total["mixed_processing_s"] = reference[
            "total_processing_seconds_excluding_gpu_queue"
        ]
        verify(total["mixed_command_s"] > 0, "Invalid mixed timing")
        total["command_speedup"] = total["mixed_command_s"] / total["fnit_command_s"]
    else:
        report = read(ref / "reference/mmorf/official_mmorf_report.json")
        verify(
            report["complete"]
            and all(not s["exit_code"] for s in report["subprocess_steps"])
            and report["binaries"]["mmorf"]["sha256"]
            == "91a0481ee0b4210d5466bb1f840aa8b1598d80a5f7436fa5d5a5c1f2ae93be06",
            "Incomplete official CUDA MMORF",
        )
        verify(
            all(
                (ref / "reference" / k).resolve()
                == (shared / "reference" / k).resolve()
                for k in ("topup", "eddy", "native")
            ),
            "Shared native inputs changed",
        )
        for k in compare.MAP_NAMES:
            verify(
                reference["outputs"]["native"][k]["sha256"]
                == report["inputs"]["native_maps"][k]["sha256"],
                "Differing reference fit output",
            )
        reference["input_files"]["T1w.nii.gz"] = report["inputs"]["T1"]
        reference["templates"].update(
            T1_reference=report["templates"]["T1"],
            tensor_reference=report["templates"]["tensor"],
        )
        verify(
            reference["templates"]["FA_reference"]["sha256"]
            == report["templates"]["FA"]["sha256"],
            "Differing FA template",
        )
        roi = templates / "MNI152_T1_1mm_brain.nii.gz"
        observed = [s for s in report["subprocess_steps"] if "gpu_samples" in s]
        verify(
            [s["name"] for s in observed] == ["synthstrip_T1", "mmorf"],
            "Unexpected CUDA stages",
        )
        total["official_t1_synthstrip_gpu_s"], total["official_mmorf_gpu_s"] = map(
            verified_gpu, observed
        )
        total["registration_queue_s"] = sum(s["gpu_queue_seconds"] for s in observed)
        total["mixed_registration_command_s"] = (
            commandtime(ref) - total["registration_queue_s"]
        )
        verify(
            total["mixed_registration_command_s"] >= total["official_mmorf_gpu_s"],
            "Invalid timing",
        )
        total["scope"] = (
            "Registration only. Shared native maps, no raw end-to-end ratio."
        )
        total["registration_receipt"] = compare.file_hash(
            ref / "reference/mmorf/official_mmorf_report.json"
        )
    binding = compare.paired_input_binding(cand, reference, a.branch)
    verify(binding["status"] == "matched", "Input/template mismatch")
    q = compare.compare_case(
        SimpleNamespace(
            case_id=name,
            candidate_dir=gpu / "result",
            reference_dir=ref / "reference",
            reference_roi=roi,
            fa_skeleton=templates / "FMRIB58_FA-skeleton_1mm.nii.gz",
            skeleton_threshold=2000,
            backend=a.branch,
            bvals=raw / "AP.bval",
        )
    )
    if a.branch == "tbss":
        for space, group in reference["outputs"].items():
            for k, v in group.items():
                target = compare.map_path(
                    ref / "reference", a.branch, space, k, reference=True
                )
                verify(
                    compare.file_hash(target) == v["sha256"], "Reference output changed"
                )
    else:
        for k, v in report["outputs"]["standard"].items():
            verify(
                compare.file_hash(ref / "reference/mmorf/standard" / (k + ".nii.gz"))
                == v["sha256"],
                "Reference MMORF output changed",
            )
    q.update(
        input_binding=binding,
        times=total,
        candidate_commit=cand["source_commit_supplied"],
        candidate_peak_allocated=cand["memory"]["peak_allocated_bytes"],
        candidate_receipt=compare.file_hash(gpu / "report.json"),
        raw_reference_receipt=compare.file_hash(shared / "report.json"),
    )
    with a.out.open("x") as fp:
        json.dump(q, fp, indent=2, allow_nan=False)
    print(
        a.branch,
        q["status"],
        q["map_geometry_and_finite_pairs_passed"],
        q["map_pairs_expected"],
        total,
    )
    verify(q["status"] == "complete", "Geometry or finite-value failure")


if __name__ == "__main__":
    main()
