"""在单张 CUDA 卡上测量 FNIT 子区分割，单次执行只处理一人和一种输入。"""

import argparse
import hashlib
import json
import logging
import os
import platform
import time
from pathlib import Path

import torch

from fnit import FNIT_fs_segment_subregions


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    if args.mode == "stage":
        source = args.subjects / args.case / "mri"
        inputs = {"t1": source / "norm.mgz", "coarse_segmentation": source / "aseg.mgz",
                  "wmparc": source / "wmparc.mgz"}
    else:
        inputs = {"t1": args.data / args.case / "ses-test" / "anat" / f"{args.case}_ses-test_T1w.nii.gz"}
    inputs_sha = {name: sha(path) for name, path in inputs.items()}
    if args.mode == "raw":
        inputs.update(synthseg_weights=args.weights, synthseg_parc_weights=args.weights)
    atlas_sha = {str(f.relative_to(args.atlas)): sha(f)
                 for f in sorted(args.atlas.rglob("*")) if f.is_file()}
    if not atlas_sha:
        raise ValueError("准备好的图谱目录为空")
    target = args.out / args.mode / args.case
    target.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.cuda.set_device(0)
    properties = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(min(1.0, 20e9 / properties.total_memory))
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = True
    torch.cuda.synchronize()
    started = time.perf_counter()
    result = FNIT_fs_segment_subregions(
        **inputs, atlas_root=args.atlas, device="cuda:0", threads=args.threads,
        optimization="fast", parallel_regions=False, save_highres=True,
        save_posteriors=False, output_dir=target,
    )
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    files = {str(f.relative_to(target)): sha(f) for f in sorted(target.rglob("*")) if f.is_file()}
    if len(result.structure_results) != 4 or len(result.label_metadata) != 110:
        raise ValueError("结构或标签数异常")
    record = dict(case=args.case, mode=args.mode, seconds=seconds, steps=result.timings,
                  host=platform.node(), gpu=properties.name, uuid=str(getattr(properties, "uuid", "")),
                  threads=args.threads, affinity=sorted(os.sched_getaffinity(0)),
                  torch=torch.__version__, cuda=torch.version.cuda, tf32=torch.backends.cuda.matmul.allow_tf32,
                  max_reserved_bytes=torch.cuda.max_memory_reserved(), input_sha256=inputs_sha,
                  output_sha256=files, atlas_sha256=atlas_sha)
    partial = target / "candidate.tmp"
    partial.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    partial.replace(target / "candidate.json")
    print(args.case, args.mode, round(seconds, 3), "s", flush=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--case", required=True, choices=[f"sub-{i:02d}" for i in range(1, 11)])
    cli.add_argument("--mode", required=True, choices=["stage", "raw"])
    cli.add_argument("--threads", type=int, default=4)
    for key in ("subjects", "data", "atlas", "weights", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    run(cli.parse_args())
