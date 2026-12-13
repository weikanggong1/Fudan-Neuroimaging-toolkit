"""Run independent single-shell chains for the frozen ten-case protocol."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bedpostx/optimizations/20261213_h200"))
from reference import PROTOCOLS, SEEDS, digest, identity, roi_path, run


def plan():
    # Keep both original seeds for every subject. Extend only the known
    # low-correlation subject, without selecting chains by their results.
    for index in range(1, 11):
        for seed in range(SEEDS[0], SEEDS[0] + (8 if index == 6 else 2)):
            yield index, seed


def fit(root, out, protocol, new):
    import torch
    from benchmark import fit as timed_fit
    from fnit.bedpostx import core

    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(
        min(1., 19e9 / torch.cuda.get_device_properties(0).total_memory), 0)
    burnin, jumps, interval = PROTOCOLS[protocol]
    config = dict(nfibres=2, model=1, burnin=burnin, njumps=jumps,
                  sample_every=interval, ard_weight=1., chunk_size=16384)
    out.mkdir(parents=True, exist_ok=False)
    (out / "meta.json").write_text(json.dumps(dict(
        core=digest(core.__file__), script=digest(__file__), torch=torch.__version__,
        gpu=torch.cuda.get_device_name(), config=config, protocol=protocol), indent=2))
    timed_fit(core, roi_path(root, 1), out / "warmup", dict(config, burnin=10, njumps=interval))
    for index, seed in plan():
        if not new and seed == SEEDS[0]:
            continue
        roi = roi_path(root, index)
        folder = out / f"{index:02d}" / str(seed)
        inputs = identity(roi)
        result = timed_fit(core, roi, folder, dict(config, seed=seed))
        record = dict(case=index, seed=seed, inputs=inputs, protocol=protocol, **result)
        (folder / "receipt.json").write_text(json.dumps(record, indent=2))
        print(protocol, index, seed, round(result["seconds"], 3), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--standard-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("reference", "baseline", "candidate"), required=True)
    parser.add_argument("--protocol", choices=PROTOCOLS, default="long")
    args = parser.parse_args()
    root, dest = args.standard_run.resolve(), args.out.resolve() / args.mode
    if args.mode == "reference":
        with ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(run, root, dest, args.protocol, i, seed)
                    for i, seed in plan() if seed not in SEEDS]
            for task in jobs:
                task.result()
    else:
        fit(root, dest / args.protocol, args.protocol, args.mode == "candidate")
