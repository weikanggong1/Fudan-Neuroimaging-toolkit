"""Explicit CUDA mesh reconstruction behind the single-subject FNIT entry point."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

import torch

from .expected_outputs import paths
from .mesh_outputs import extended_paths, validate_outputs
from .profiling import StageProfiler, autocast_state, configure_cuda_allocator


def _check_extended(subject, mesh):
    """Check the independent engine receipt, every deliverable and both hemispheres."""
    required = extended_paths()
    if (len(required) != 261 or len(paths()) != 138 or not set(paths()).issubset(required)
            or mesh.get("profile") != "experimental-mesh-extended"
            or mesh.get("complete_recon_all") is not False):
        raise RuntimeError("Expected the extended mesh protocol and its standard 138-file subset")
    if (mesh.get("screen_pass") is not True or any(
            list(mesh["intersection_screen"][hemi + ".between"]["final"]) != [0, 0, 0, 0]
            for hemi in ("lh", "rh"))):
        raise RuntimeError("Residual mesh intersections or incomplete screen")
    validate_outputs(subject, mesh)
    missing = []
    for name in required:
        path = subject / name
        if not path.is_file() or not path.stat().st_size or not path.resolve().is_relative_to(subject):
            missing.append(name)
    if (missing or mesh.get("missing") != [] or mesh.get("all_paths_present") is not True
            or set(mesh.get("generated", ())) != set(required)):
        raise RuntimeError(f"Extended mesh output mismatch, missing or invalid files: {missing}")
    return {"profile": "single-t1-mesh-261", "expected": len(required), "present": len(required),
            "missing": [], "status": "passed"}


def run_mesh_profile(*, t1, subject_dir, weights_dir, assets_dir, device, threads,
                     native_bin_dir, profile_stages, cuda_allocator_cache, backend,
                     **stage_overrides):
    """Run the extended mesh once under the public thread budget and program guard."""
    from .native_free import _complete_output_validation

    if backend != "mesh" or native_bin_dir is not None or stage_overrides:
        raise ValueError("mesh does not accept native binaries or legacy stage options: "
                         + ", ".join(sorted(stage_overrides)))
    start = time.perf_counter()
    target = torch.device(device)
    if target.type != "cuda" or target.index is None or not torch.cuda.is_available():
        raise ValueError("mesh requires an available CUDA device with an explicit ordinal")
    if any(autocast_state(kind)["enabled"] for kind in ("cpu", "cuda")):
        raise ValueError("mesh requires caller autocast disabled")
    subject = Path(subject_dir).resolve()
    if subject.exists() and (not subject.is_dir() or any(subject.iterdir())):
        raise ValueError("subject_dir must be empty")
    t1, weights, assets = map(lambda p: Path(p).resolve(), (t1, weights_dir, assets_dir))
    if not t1.is_file() or not weights.is_dir() or not assets.is_dir():
        raise FileNotFoundError("T1, weights with atlases, and mesh assets must exist")
    # Match the standalone mesh allocator on a fresh process. Respect prior initialization.
    policy = cuda_allocator_cache
    if (policy == "auto" and not torch.cuda.is_initialized()
            and "PYTORCH_NO_CUDA_MEMORY_CACHING" not in os.environ):
        policy = "enabled"
    allocator = configure_cuda_allocator(str(target), policy)
    profiler = StageProfiler(device=str(target), synchronize=profile_stages, allocator=allocator)
    report = dict(backend=backend, profile="single-t1-mesh-261", device=str(target),
                  threads=int(threads), t1=str(t1), subject_dir=str(subject), stages=[],
                  cuda_allocator=allocator, native_programs_used=False, genetic_search=False,
                  numeric_validation={"status": "not_run", "reason": "reference_subject_not_provided"})
    receipt = subject / "fnit-native-free-run.json"

    def stage(name, function, *args, **kwargs):
        try:
            return profiler.run(name, function, *args, **kwargs)
        finally:
            report["stages"].append(profiler.last_row)

    try:
        from .mesh_recon_gpu import run_mesh_recon

        mesh = stage("mesh_extended", run_mesh_recon, t1, subject, assets,
                     weights_dir=weights, device=str(target), extended=True)
        report["mesh_report"] = str(subject / "mesh_report.json")
        if json.loads((subject / "mesh_report.json").read_text()) != json.loads(json.dumps(mesh, allow_nan=False)):
            raise RuntimeError("Mesh report differs from this reconstruction")
        report.update(input_sha256=mesh["input_sha256"], precision=mesh["precision"],
                      limitations=mesh["limitations"], verified_assets=mesh["verified_assets"],
                      mesh_stage_seconds=mesh["seconds"], peak_allocated_bytes=mesh["peak_allocated_bytes"],
                      peak_reserved_bytes=mesh["peak_reserved_bytes"])
        report["extended_output_validation"] = stage("extended_output_validation",
                                                       _check_extended, subject, mesh)
        # Keep the original status/138-count contract, including the numerical mesh gate.
        report.update(_complete_output_validation(subject, stage, mesh_device=str(target)))
        report["mesh_validation"]["method"] = "CUDA FP64 grid, original interval and coplanar checks"
        if (report["mesh_validation"]["status"] != "passed"
                or report["output_validation"]["status"] != "passed"):
            raise RuntimeError("Standard mesh or 138-file validation failed")
        report["extended_outputs"] = {name: str(subject / name) for name in extended_paths()}
        report["status"] = "complete"
    except Exception as error:
        report.update(status="failed", error=repr(error), total_seconds=time.perf_counter() - start,
                      failed_stage=report["stages"][-1]["name"] if report["stages"] else "mesh_setup")
        try:
            subject.mkdir(parents=True, exist_ok=True)
            with receipt.open("x") as stream:
                json.dump(report, stream, indent=2, allow_nan=False)
        except Exception as metadata_error:
            if hasattr(error, "add_note"):
                error.add_note(f"Unable to record mesh failure: {metadata_error!r}")
        raise
    report["total_seconds"] = time.perf_counter() - start
    return report
