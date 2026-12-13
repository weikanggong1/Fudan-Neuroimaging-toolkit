"""独立运行 FreeSurfer segment_subregions 并记录每条原版命令的时间。"""

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

STEMS = {
    "brainstem": ["brainstemSsLabels"],
    "thalamus": ["ThalamicNuclei"],
    "hippo-amygdala": ["lh.hippoAmygLabels", "rh.hippoAmygLabels"],
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(subjects, case, output, threads):
    home = Path(os.environ["FREESURFER_HOME"]).resolve(strict=True)
    program = home / "bin/segment_subregions"
    version = (home / "build-stamp.txt").read_text().strip()
    if "8.2.0" not in version or not program.samefile(shutil.which(program.name)):
        raise ValueError("请配置 FreeSurfer 8.2.0 的独立环境")
    inputs = {key: subjects / case / "mri" / f"{stem}.mgz"
              for key, stem in (("t1", "norm"), ("coarse_segmentation", "aseg"), ("wmparc", "wmparc"))}
    input_hashes = {key: digest(path) for key, path in inputs.items()}
    target = output / case
    target.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS=str(threads), ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=str(threads),
               MKL_NUM_THREADS=str(threads))
    trial = dict(case=case, host=platform.node(), version=version, input_sha256=input_hashes,
                 executable_sha256=digest(program), threads=threads,
                 affinity=sorted(os.sched_getaffinity(0)), jobs={})
    for structure, stems in STEMS.items():
        folder = target / structure
        folder.mkdir()
        print("start", case, structure, time.strftime("%FT%T%z"), flush=True)
        with tempfile.TemporaryDirectory(prefix="scratch-", dir=target) as scratch:
            cmd = [str(program), structure, "--cross", case, "--sd", str(subjects),
                   "--out-dir", str(folder), "--temp-dir", str(Path(scratch) / "working"),
                   "--threads", str(threads)]
            with (target / (structure + ".log")).open("w") as stream:
                start = time.perf_counter()
                rc = subprocess.run(cmd, cwd=target, env=env, stdout=stream, stderr=subprocess.STDOUT).returncode
                elapsed = time.perf_counter() - start
        job = dict(returncode=rc, seconds=elapsed, command=cmd)
        trial["jobs"][structure] = job
        (target / "progress.json").write_text(json.dumps(trial, indent=2) + "\n")
        if rc != 0 or not math.isfinite(elapsed) or elapsed <= 0:
            raise RuntimeError(f"FreeSurfer 失败，详见 {structure}.log")
        for stem in stems:
            for suffix in (".FSvoxelSpace.mgz", ".mgz"):
                if (folder / (stem + suffix)).stat().st_size == 0:
                    raise ValueError("原软件产生了空文件")
        job["output_sha256"] = {p.name: digest(p) for p in sorted(folder.iterdir()) if p.is_file()}
        print("done", case, structure, round(elapsed, 3), "s", flush=True)
    if input_hashes != {key: digest(path) for key, path in inputs.items()}:
        raise ValueError("原软件输入在执行过程中发生变化")
    trial["seconds"] = sum(job["seconds"] for job in trial["jobs"].values())
    partial = target / "native.tmp"
    partial.write_text(json.dumps(trial, indent=2, allow_nan=False) + "\n")
    partial.replace(target / "native.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--case", required=True, choices=[f"sub-{i:02d}" for i in range(1, 11)])
    cli.add_argument("--subjects", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--threads", type=int, default=4)
    args = cli.parse_args()
    measure(args.subjects.resolve(strict=True), args.case, args.out.resolve(), args.threads)
