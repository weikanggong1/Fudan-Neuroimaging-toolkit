"""用单幅 T1w 和校验过的固定模型在 CUDA 上生成 261 项表面、分区及统计文件。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import nibabel.freesurfer.io as fs
import numpy as np


def _edge_incidence(faces: np.ndarray, n_vertices: int) -> tuple[int, int]:
    """Count undirected edges and those incident to a number of faces other than two."""
    f = np.asarray(faces)
    if (f.ndim != 2 or f.shape[1] != 3 or not len(f) or f.dtype.kind not in "iu"
            or not 0 < n_vertices <= np.iinfo(np.int32).max
            or f.min() < 0 or f.max() >= n_vertices):
        raise ValueError("Invalid surface triangle indices")
    # Pack the ordered endpoint pair into a single int64 before sorting.
    # The index check above ensures a unique representation without overflow.
    f = f.astype(np.int64, copy=False)
    other = np.roll(f, -1, axis=1)
    keys = np.minimum(f, other) * n_vertices + np.maximum(f, other)
    _, counts = np.unique(keys, return_counts=True)
    return len(counts), int(np.count_nonzero(counts != 2))


def _validate_meshes(subject: Path, *, mesh_device: str) -> dict:
    """检查双侧网格闭合、球面拓扑和最终 white/pial 自相交。"""
    from .mesh_validation_grid import mark_mesh_intersections

    result = {}
    for hemi in ("lh", "rh"):
        surf = subject / "surf"
        meshes = {name: fs.read_geometry(str(surf / f"{hemi}.{name}"))
                  for name in ("orig", "white", "pial", "sphere.reg")}
        orig_vertices, orig_faces = meshes["orig"]
        ordered_faces = all(np.array_equal(orig_faces, faces)
                            for _, faces in meshes.values())
        finite = all(np.isfinite(vertices).all()
                     for vertices, _ in meshes.values())
        edge_count, unclosed_edges = _edge_incidence(orig_faces, len(orig_vertices))
        euler = len(orig_vertices) - edge_count + len(orig_faces)
        intersections = {name: mark_mesh_intersections(*meshes[name], device=mesh_device)[1]
                         for name in ("white", "pial")}
        passed = ordered_faces and finite and euler == 2 and unclosed_edges == 0 \
            and all(count == 0 for count in intersections.values())
        result[hemi] = {"vertices": len(orig_vertices),
                        "faces": len(orig_faces), "euler": int(euler),
                        "unclosed_edges": unclosed_edges,
                        "ordered_faces_preserved": ordered_faces,
                        "finite_coordinates": finite,
                        "intersecting_faces": intersections,
                        "status": "passed" if passed else "failed"}
    result["status"] = ("passed" if all(result[hemi]["status"] == "passed"
                                       for hemi in ("lh", "rh")) else "failed")
    return result


def _complete_output_validation(subject: Path, stage, *, mesh_device: str) -> dict:
    """独立执行双侧网格检查并核对 138 项标准输出。"""
    result = {"mesh_validation": stage("mesh_validation", _validate_meshes,
                                       subject, mesh_device=mesh_device)}
    from .expected_outputs import paths as expected_paths
    expected = expected_paths()
    present = {name: (subject / name).is_file() for name in expected}
    missing = [name for name, exists in present.items() if not exists]
    result["output_validation"] = {"profile": "single-t1-138", "expected": len(expected),
        "present": len(expected) - len(missing), "missing": missing,
        "status": "passed" if not missing else "failed"}
    result["outputs"] = {name: str(subject / name) for name in expected if present[name]}
    return result


def run_recon_all_python(t1: str | Path, subject_dir: str | Path,
                         weights_dir: str | Path, assets_dir: str | Path,
                         *, device: str = "cuda:0", threads: int = 4,
                         profile_stages: bool = False, cuda_allocator_cache: str = "auto",
                         backend: str = "mesh") -> dict:
    """用 FNIT 网格流程重建单人 T1w，返回输出清单、网格质控和计时报告。

    t1 是原始三维 T1w 文件。subject_dir 必须为空或尚未创建。weights_dir
    包含固定模型和图谱，assets_dir 包含网格网络权重与几何模板。device
    是 cuda:N，threads 限制 CPU 线程数。profile_stages 为真时逐阶段
    同步计时。cuda_allocator_cache 可选 auto、enabled 或 disabled。
    仅接受 mesh。该算法使用固定拓扑，和 FreeSurfer 有序遗传搜索存在差异。
    """
    tick = time.perf_counter()
    if backend != "mesh":
        raise ValueError("Only the FNIT CUDA mesh backend is available")
    from .mesh_profile import run_mesh_profile
    from ._command_pages import reconstruction_command_pages
    from .thread_budget import thread_budget
    from .execution_recipe import original_stage_guard

    report_path = Path(subject_dir) / "fnit-native-free-run.json"

    def report_version():
        """返回现有报告的 stat 版本；不存在或不可访问时不读取其内容。"""
        try:
            stat = report_path.stat()
            return stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
        except OSError:
            return None

    entry_version = report_version()
    report = budget = pipeline_error = program_guard = page_policy = None

    def record_public_timing(value: dict, wall: float) -> None:
        """更新本次公开入口的秒数/线程记录，最终元数据写出不计入 wall。"""
        value["page_policy"] = page_policy
        if budget is not None:
            value["thread_budget"] = budget
        if program_guard is not None:
            value['stage_program_boundary'] = program_guard
        timing = value.setdefault("timing", {})
        timing["total_scope"] = (
            "API entry through validation, thread restoration, loading, transfers "
            "and output writes; excludes final public metadata write")
        internal_seconds = value.get("total_seconds")
        if internal_seconds is None:
            timing["thread_setup_and_restore_seconds"] = None
            timing["thread_setup_and_restore_scope"] = (
                "unavailable: internal total_seconds was not finalized; "
                "public API wall includes thread setup/restoration")
        else:
            timing["thread_setup_and_restore_seconds"] = wall - internal_seconds
            timing["thread_setup_and_restore_scope"] = (
                "public-wrapper residual including thread setup/restoration and "
                "internal final report write/return overhead")
        value["total_seconds"] = wall

    try:
        with (original_stage_guard(enabled=True) as program_guard,
              reconstruction_command_pages() as page_policy,
              thread_budget(threads=threads) as budget):
            try:
                report = run_mesh_profile(
                    t1=t1, subject_dir=subject_dir, weights_dir=weights_dir, assets_dir=assets_dir,
                    device=device, threads=threads, profile_stages=profile_stages,
                    cuda_allocator_cache=cuda_allocator_cache)
                if program_guard is not None:
                    report['stage_program_boundary'] = program_guard
            except Exception as error:
                pipeline_error = error
                raise
    except Exception as error:
        wall = time.perf_counter() - tick
        original_error = pipeline_error if pipeline_error is not None else error
        restoration_error = error if pipeline_error is not None and error is not pipeline_error else None
        try:
            # 输入校验可能拒绝已有被试目录；不得把以前的报告改成本次失败。
            if report is None and report_version() != entry_version:
                report = json.loads(report_path.read_text())
            if isinstance(report, dict):
                record_public_timing(report, wall)
                report.update(status="failed", error=repr(original_error))
                quality = getattr(original_error, "diagnostics", None)
                if isinstance(quality, dict):
                    report["quality_failure"] = quality
                if pipeline_error is None:
                    report["failed_stage"] = "thread_budget_restore"
                else:
                    report.setdefault("failed_stage", "pipeline")
                if restoration_error is not None:
                    report["thread_budget_restoration_error"] = repr(restoration_error)
                report_path.write_text(json.dumps(report, indent=2))
        except Exception as metadata_error:
            if hasattr(original_error, "add_note"):
                original_error.add_note(f"Public failure metadata could not be saved: {metadata_error!r}")
        if original_error is not error:
            raise original_error.with_traceback(original_error.__traceback__) from error
        raise
    wall = time.perf_counter() - tick
    record_public_timing(report, wall)
    report_path.write_text(json.dumps(report, indent=2))
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("t1", type=Path)
    parser.add_argument("subject_dir", type=Path)
    parser.add_argument("--weights-dir", type=Path, required=True,
                        help="FNIT weights, including the atlas tree for --backend mesh")
    parser.add_argument("--assets-dir", type=Path, required=True,
                        help="Reconstruction assets or the four mesh resources for --backend mesh")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--backend", choices=("mesh",), default="mesh")
    parser.add_argument("--profile-stages", action="store_true",
                        help="record CUDA synchronization and parent/child CPU time")
    parser.add_argument("--cuda-allocator-cache", choices=("auto", "enabled", "disabled"),
                        default="auto")
    args = parser.parse_args(argv)
    report = run_recon_all_python(**vars(args))
    print(f"FNIT page policy: {report['page_policy']}", file=sys.stderr)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
