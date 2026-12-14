"""Replay the complete response stage from corrected DWI in both revisions on one GPU."""

import argparse
import os
import re
import time
from pathlib import Path

import fnit.connectome.pipeline as p
import fnit.connectome.response as current
import nibabel as nib
import numpy as np
import torch
from inputs import case, load, read, save, sha
from threshold_review import counts, module

parser = argparse.ArgumentParser()
parser.add_argument("--manifest", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--before", type=Path, required=True)
parser.add_argument("--report", type=Path, required=True)
parser.add_argument("--cases", type=int, nargs="+")
args = parser.parse_args()
if not __debug__:
    parser.error("Run without -O to keep all checks enabled")
torch.cuda.set_per_process_memory_fraction(
    min(0.95, 19e9 / torch.cuda.get_device_properties(0).total_memory), 0
)
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
dev = torch.device("cuda:0")
args.rows = read(args.manifest)
if args.cases and (
    len(args.cases) != len(set(args.cases))
    or any(i < 1 or i > len(args.rows) for i in args.cases)
):
    parser.error("Expected unique, one-based indices in the manifest")
before = module(args.before, "fnit.connectome.frozen")
assert p.estimate_mrtrix_dhollander is current.estimate_mrtrix_dhollander
assert (
    p.estimate_mrtrix_dhollander.__globals__["segment_mrtrix_dhollander"]
    is current.segment_mrtrix_dhollander
)
assert (
    current.segment_mrtrix_dhollander.__globals__["_mrtrix_optimal_threshold"]
    is current._mrtrix_optimal_threshold
)
assert (
    current.estimate_mrtrix_dhollander.__globals__["prepare_mrtrix_dhollander_sdm"]
    is current.prepare_mrtrix_dhollander_sdm
)
checksums = {
    k: sha(Path(m.__file__)) for k, m in [("before", before), ("after", current)]
}
print("modules", checksums)
R = args.output.resolve()


def tick():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.inference_mode()
def one(i):
    torch.cuda.reset_peak_memory_stats()
    s = case(i)
    opts, _ = load(args, i)
    dwi, aff = p._image(opts["dwi"], dev)
    b, g = p._gradients(opts["bvals"], opts["bvecs"], dwi.shape[-1], aff, dev)
    grad = torch.cat((g.double(), b.double()[:, None]), 1)
    _, _, shells, _ = p.mrtrix_shell_centres(grad)
    mask = p._scalar_on_grid(
        opts["brain_mask"], nib.load(opts["dwi"]), dev, binary=True
    )
    original = R / "reference" / s
    proof = read(original / "final.json")
    assert proof["binding"] == sha(R / "bindings" / s / "binding.json")
    log = (original / "response.log").read_text()
    expected = counts(log)
    expected["voxels_sfwm"] = int(
        re.search(r"WM: \d+ -> (\d+) \(single-fibre\)", log).group(1)
    )
    model = R / "pre" / s
    frozen = read(model / "final.json")
    assert proof["binding"] == frozen["binding"]
    row = dict(case=i, reference=expected)
    split = {}
    for label, fn in [
        ("before", before.estimate_mrtrix_dhollander),
        ("after", p.estimate_mrtrix_dhollander),
    ][:: 1 if i % 2 else -1]:
        start = tick()
        _, wm, gm, csf, ms = fn(dwi, grad, shells, mask)
        sec = tick() - start
        obs = {k: int(ms[k].sum()) for k in expected}
        split[label] = {
            k: ms[k].cpu().numpy()
            for k in list(expected) + ["safe_sdm", "safe_mask", "refined_sfwm"]
        }
        val = dict(
            counts=obs,
            count_abs_error=sum(abs(expected[k] - obs[k]) for k in expected),
            seconds=sec,
        )
        for kind, y in [("wm", wm), ("gm", gm), ("csf", csf)]:
            values = y.cpu().numpy().ravel()
            assert np.isfinite(values).all()
            f = original / (kind + ".txt")
            assert sha(f) == proof["artifacts"][f.name]
            delta = np.abs(values - np.loadtxt(f).ravel())
            val[kind + "_mae"] = float(delta.mean())
            val[kind + "_max_abs"] = float(delta.max())
            assert sha(model / (kind + ".txt")) == frozen["artifacts"][kind + ".txt"]
            val[kind + "_vs_frozen_max_abs"] = float(
                np.max(np.abs(values - np.loadtxt(model / (kind + ".txt")).ravel()))
            )
        row[label] = val
        del ms, wm, gm, csf
    row["mask_changes"] = {
        k: int(np.count_nonzero(v != split["after"][k]))
        for k, v in split["before"].items()
    }
    row["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    print(
        time.strftime("%T"),
        i,
        [
            (
                row[v]["count_abs_error"],
                row[v]["gm_max_abs"],
                row[v]["csf_max_abs"],
                row[v]["seconds"],
            )
            for v in ("before", "after")
        ],
        row["mask_changes"],
        flush=True,
    )
    return row


rows = []
for i in args.cases or range(1, len(args.rows) + 1):
    rows.append(one(i))
    torch.cuda.empty_cache()
save(
    args.report,
    dict(
        source=checksums,
        device=torch.cuda.get_device_name(),
        gpu_index=os.environ.get("CUDA_VISIBLE_DEVICES", "default"),
        cases=sorted(rows, key=lambda row: row["case"]),
    ),
)
