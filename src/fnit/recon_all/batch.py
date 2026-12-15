"""Multi-subject scheduler for the FNIT CUDA mesh pipeline."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import re
from pathlib import Path
import subprocess
import sys


def run_recon_all_python_batch(
    jobs: list[dict], weights_dir: str | Path, assets_dir: str | Path,
    *, devices: tuple[str, ...] = ("cuda:0",), threads: int = 4,
    profile_stages: bool = False, cuda_allocator_cache: str = "auto",
    backend: str = "mesh",
) -> list[dict]:
    """每张 GPU 串行处理分配到的任务，按原顺序返回单例报告。

    jobs 的每一项提供 t1 和独立的空 subject_dir。devices 是不同的
    cuda:N 设备，每个子进程独享一个设备。其余参数与单人入口一致。
    """
    if backend != "mesh":
        raise ValueError("Only the FNIT CUDA mesh backend is available")
    if not devices or any(not isinstance(d, str) or not re.fullmatch(r"cuda:(0|[1-9][0-9]*)", d)
                          for d in devices) or len(set(devices)) != len(devices):
        raise ValueError("devices must be distinct explicit cuda:N devices")
    if type(threads) is not int or threads < 1:
        raise ValueError("threads must be a positive integer")
    if cuda_allocator_cache not in {"auto", "enabled", "disabled"}:
        raise ValueError("invalid cuda_allocator_cache")
    weights, assets = Path(weights_dir).resolve(), Path(assets_dir).resolve()
    if not weights.is_dir() or not assets.is_dir():
        raise FileNotFoundError("weights_dir and assets_dir must exist")
    prepared = []
    for index, job in enumerate(jobs):
        if not isinstance(job, dict) or set(job) != {"t1", "subject_dir"}:
            raise ValueError(f"job {index} needs t1 and subject_dir")
        t1, subject = Path(job["t1"]).resolve(), Path(job["subject_dir"]).resolve()
        if not t1.is_file():
            raise FileNotFoundError(t1)
        if subject.exists() and (not subject.is_dir() or any(subject.iterdir())):
            raise ValueError(f"job {index} subject_dir must be empty")
        if any(subject == previous or subject.is_relative_to(previous)
               or previous.is_relative_to(subject) for _, previous in prepared):
            raise ValueError(f"job {index} subject_dir overlaps another job")
        prepared.append((t1, subject))

    def run_device(device: str, assignments: list[tuple[int, Path, Path]]):
        results = []
        for index, t1, subject in assignments:
            command = [sys.executable, "-m", "fnit.recon_all.native_free",
                       str(t1), str(subject), "--weights-dir", str(weights),
                       "--assets-dir", str(assets), "--device", device,
                       "--threads", str(threads), "--cuda-allocator-cache", cuda_allocator_cache]
            command += ["--backend", backend]
            if profile_stages:
                command.append("--profile-stages")
            completed = subprocess.run(command, capture_output=True, text=True)
            if completed.returncode:
                results.append((index, None, completed.stderr.strip()))
            else:
                results.append((index, json.loads(
                    (subject / "fnit-native-free-run.json").read_text()), None))
        return results

    assignments = [[] for _ in devices]
    for index, (t1, subject) in enumerate(prepared):
        assignments[index % len(devices)].append((index, t1, subject))
    reports, errors = [None] * len(prepared), []
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures = [pool.submit(run_device, device, assigned)
                   for device, assigned in zip(devices, assignments) if assigned]
        for future in futures:
            for index, report, error in future.result():
                reports[index] = report
                if error:
                    errors.append(f"job {index}: {error}")
    if errors:
        raise RuntimeError("batch reconstruction failed: " + "; ".join(errors))
    return reports
