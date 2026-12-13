"""Run one native validation process on a verified, reserved H200."""

import fcntl
import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path


def query(*args):
    return (
        subprocess.check_output(
            ["nvidia-smi", *args, "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        .strip()
        .splitlines()
    )


def devices():
    rows = query("--query-gpu=index,name,uuid,utilization.gpu,memory.free")
    return {
        i: (name, uuid, int(load), int(free))
        for i, name, uuid, load, free in (line.split(", ") for line in rows)
        if "H200" in name
    }


@contextmanager
def reserve(indices):
    """Use physical indices. Release the per-card lock during CPU-only work."""
    allowed = indices.split(",")
    if not all(i.isdecimal() for i in allowed):
        raise ValueError("Supply physical device numbers in FNIT_GPU_INDEX")
    started = time.perf_counter()
    while True:
        available = devices()
        if not set(allowed) <= set(available):
            raise RuntimeError("A requested H200 is unavailable")
        for i in allowed:
            name, uuid, busy, free = available[i]
            if busy >= 24 or free <= 32000:
                continue
            with Path(f"/tmp/fnit-gpu-{i}.lock").open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                time.sleep(1)
                _, current, busy, free = devices()[i]
                if uuid == current and busy < 24 and free > 32000:
                    yield dict(
                        gpu_index=i,
                        gpu_name=name,
                        gpu_uuid=uuid,
                        gpu_queue_seconds=time.perf_counter() - started,
                    )
                    return
        time.sleep(5)


def observe(command, cwd, env, log, receipt, *, timeout=None):
    """A visible device alone does not establish GPU execution."""
    start = time.perf_counter()
    peak, count = 0, 0
    with subprocess.Popen(
        command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT
    ) as child:
        try:
            while child.poll() is None:
                if timeout and time.perf_counter() - start > timeout:
                    raise subprocess.TimeoutExpired(command, timeout)
                for line in query("--query-compute-apps=pid,gpu_uuid,used_memory"):
                    pid, uuid, memory = line.split(", ")
                    if pid == str(child.pid):
                        if uuid != receipt["gpu_uuid"]:
                            raise RuntimeError("CUDA command used a different GPU")
                        count += 1
                        peak = max(peak, int(memory))
                try:
                    child.wait(timeout=0.25 if not count else 1)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
            receipt.update(
                seconds=time.perf_counter() - start,
                pid=child.pid,
                returncode=child.returncode,
                gpu_samples=count,
                sampled_process_gpu_memory_peak_mib=peak,
            )
    if child.returncode == 0 and not peak:
        raise RuntimeError("No GPU allocation observed for the native process")
    return child.returncode


def run_gpu(command, cwd, environment, log, receipt):
    with reserve(environment["FNIT_GPU_INDEX"]) as slot:
        receipt.update(slot)
        env = dict(environment, CUDA_VISIBLE_DEVICES=slot["gpu_uuid"])
        if Path(command[0]).name == "mri_synthstrip":
            if "-g" not in command:
                raise ValueError("SynthStrip must run on CUDA")
            command = [env["FNIT_FS_GPU_PYTHON"], *command]
            env["PYTHONPATH"] = env.get("FNIT_FS_GPU_PATH", "")
        else:
            env["LD_LIBRARY_PATH"] = (
                env["FNIT_FSL_GPU_LIBS"] + ":" + env.get("LD_LIBRARY_PATH", "")
            )
        return observe(command, cwd, env, log, receipt)
