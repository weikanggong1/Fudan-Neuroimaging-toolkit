"""Regression check on the unchanged 52-frame, three-fibre EDDY crop."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

import torch

from fnit.bedpostx import core

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bedpostx/optimizations/20261213_h200"))
from benchmark import compare, digest, profile
from multishell import CONFIG, INPUTS, MAPS, SEEDS


def evaluate(root, out):
    frozen = json.loads(Path(__file__).resolve().parents[1].joinpath(
        "bedpostx/optimizations/20261213_h200/multishell.json").read_text())
    roi = root / "roi"
    if frozen["inputs"] != {k: digest(roi / k) for k in INPUTS}:
        raise ValueError("Expected frozen EDDY crop")
    references = [root / str(seed) for seed in SEEDS]
    for ref, folder in zip(frozen["reference"], references):
        if ref["maps"] != {k: digest(folder / f"mean_{k}samples.nii") for k in MAPS}:
            raise ValueError("Changed FSL control")
    out.mkdir(parents=True, exist_ok=False)
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(
        min(1., 19e9 / torch.cuda.get_device_properties(0).total_memory), 0)
    core.TorchBEDPOSTX(device="cuda:0", **dict(CONFIG, burnin=10, njumps=25))(roi, out / "warmup")
    report = dict(core=digest(core.__file__), script=digest(__file__), config=CONFIG,
                  inputs=frozen["inputs"], reference=frozen["reference"],
                  baseline=frozen["scores"], chains=[])
    for seed in SEEDS:
        run = out / str(seed)
        times = defaultdict(float)
        with profile(core, times):
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.perf_counter()
            core.TorchBEDPOSTX(device="cuda:0", **dict(CONFIG, seed=seed))(roi, run)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
        scores = {k: [compare(run / f"mean_{k}samples.nii.gz", folder / f"mean_{k}samples.nii")
                      for folder in references] for k in MAPS}
        report["chains"].append(dict(
            seed=seed, seconds=elapsed, init_s=times["initialization"],
            sampling_s=times["fit"] - times["initialization"],
            io_and_post_s=elapsed - times["fit"], peak_bytes=torch.cuda.max_memory_allocated(),
            scores=scores, outputs={p.name: digest(p) for p in run.glob("*.nii.gz")}))
        print(seed, elapsed, scores["f2"], flush=True)
    (out / "model2.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model2", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.model2, args.out)
