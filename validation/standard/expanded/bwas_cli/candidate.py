"""Time one FNIT group call, then replay it once to collect all upper triangle tests."""

import argparse
import csv
import gzip
import hashlib
import inspect
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from fnit import FNIT_bwas
from fnit.bwas import core
from reference_cli import sha
from scipy import stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    root, data = a.out.resolve(), a.data.resolve()
    os.umask(0o077)
    root.mkdir(parents=True, exist_ok=False)
    (mask,) = data.glob("*analysis_mask.nii.gz")
    hashes = [sha(data / "participants.tsv"), sha(mask)]
    with (data / "participants.tsv").open(encoding="utf-8-sig") as fp:
        people = list(csv.DictReader(fp, delimiter="\t"))
    if len(people) != 32:
        raise ValueError("Expected 32 participants")
    for row in people:
        sub = row["participant_id"]
        if not sub.startswith("sub-") or Path(sub).name != sub:
            raise ValueError("Unexpected participant ID")
        (bold,) = (data / sub).glob(
            "**/*_space-MNI152NLin6Asym_res-2_desc-clean_bold.nii.gz"
        )
        hashes.append(sha(bold))
    binding = hashlib.sha256("".join(hashes).encode()).hexdigest()
    args = dict(
        bids_root=data,
        participants_tsv=data / "participants.tsv",
        mask_file=mask,
        phenotype="case",
        covariates=("age", "sex"),
        cdt=3.0,
        device="cuda:0",
        num_workers=1,
    )
    if torch.cuda.device_count() != 1 or "H200" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Select one H200 using CUDA_VISIBLE_DEVICES")
    torch.cuda.set_device(0)
    torch.cuda.synchronize()
    start = perf_counter()
    ans = FNIT_bwas(**args, output_root=root / "candidate")
    torch.cuda.synchronize()
    api_s = perf_counter() - start
    meta = json.loads(ans.metadata.read_bytes())
    if (
        meta["VoxelCount"] != 512
        or meta["Device"] != "cuda:0"
        or not meta["PeakCUDAAllocatedBytes"]
    ):
        raise ValueError("Unexpected mask or device")
    summary = dict(
        api_s=api_s,
        device=torch.cuda.get_device_name(0),
        peak_allocated=meta["PeakCUDAAllocatedBytes"],
        versions=meta["RuntimeVersions"],
        precision=meta["Precision"],
        tf32=meta["TF32Enabled"],
        binding=binding,
        stages_s=meta["StageSeconds"],
        source_sha256=sha(Path(core.__file__)),
        node=platform.node(),
        subject_block=meta["SubjectBlockSize"],
        voxel_block=meta["VoxelBlockSize"],
    )
    print("FNIT group seconds", api_s, flush=True)
    # Only the untimed replay is instrumented. Read the production t tensor before thresholding.
    lines, first = inspect.getsourcelines(core.run_bwas)
    (line,) = [
        first + k
        for k, s in enumerate(lines)
        if "keep = torch.abs(t_gpu) > t_threshold" in s
    ]
    t = np.full((512, 512), np.nan, np.float64)

    def capture(frame, event, arg):
        if event == "line" and frame.f_lineno == line:
            vals = frame.f_locals
            a, b = vals["i"], vals["j"]
            tile = vals["t_gpu"].detach().cpu().numpy()
            t[a : a + tile.shape[0], b : b + tile.shape[1]] = tile
        return capture

    def trace(frame, event, arg):
        return capture if frame.f_code is core.run_bwas.__code__ else None

    sys.settrace(trace)
    try:
        repeat = FNIT_bwas(**args, output_root=root / "replay")
    finally:
        sys.settrace(None)
    with gzip.open(ans.edges, "rb") as left, gzip.open(repeat.edges, "rb") as right:
        same_edges = left.read() == right.read()
    if (
        not same_edges
        or sha(ans.clusters) != sha(repeat.clusters)
        or sha(ans.ma_map) != sha(repeat.ma_map)
    ):
        raise RuntimeError("The instrumented replay changed FNIT results")
    z = stats.norm.ppf(
        stats.t.cdf(t[np.triu_indices(512, 1)], meta["DegreesOfFreedom"] - 1)
    )
    if len(z) != 130816 or not np.isfinite(z).all():
        raise RuntimeError("Missing or invalid replay statistic")
    np.save(root / "replay_z.npy", z)
    (root / "candidate.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
