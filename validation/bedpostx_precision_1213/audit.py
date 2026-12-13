"""Audit repeatability on every voxel of the fixed ds000114 crops."""
import argparse
from itertools import combinations, product
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from repeat import PROTOCOLS, SEEDS, digest, identity, plan, roi_path


FROZEN = Path(__file__).resolve().parents[1] / "bedpostx/optimizations/20261213_h200"
SHAPE = (8, 8, 8)
TIMING = ("seconds", "init_s", "sampling_s", "io_and_post_s")


def scores(x, y):
    """Keep the published Pearson and absolute-error definitions, with no selection."""
    if x.shape != SHAPE or y.shape != SHAPE or not np.isfinite([x, y]).all():
        raise ValueError("Expected complete finite 8³ score maps")
    x, y = x.ravel(), y.ravel()
    delta = np.abs(x - y)
    r = float(np.corrcoef(x, y)[0, 1]) if np.ptp(x) and np.ptp(y) else None
    both = (x >= 0.1) & (y >= 0.1)
    # Additive contribution to the original r, with full-grid centering and
    # scaling. Do not refit the correlation on a selected subvolume.
    dx, dy = x - x.mean(), y - y.mean()
    contribution = (float(np.dot(dx[both], dy[both]) / (np.linalg.norm(dx) * np.linalg.norm(dy)))
                    if r is not None else None)
    return dict(r=r, mae=float(delta.mean()), rmse=float(np.sqrt(np.mean(delta**2))),
                p99=float(np.percentile(delta, 99)), max_abs=float(delta.max()),
                positive_both=int(((x > 0) & (y > 0)).sum()),
                support_both=int(both.sum()), support_r_contribution=contribution)


def support(image):
    return dict(positive=int((image > 0).sum()), supported=int((image >= 0.1).sum()),
                median=float(np.median(image)), mean=float(image.mean()),
                p90=float(np.percentile(image, 90)))


def pair_report(chains):
    """Exactly two chains per method, including the original first-chain score."""
    first, second = chains["fnit"][:2]
    ref1, ref2 = chains["fsl"][:2]
    both = (first + second) / 2
    controls = (ref1 + ref2) / 2
    return dict(original=scores(first, ref1), fsl_repeat=scores(ref1, ref2),
                fnit_repeat=scores(first, second), averaged=scores(both, controls),
                averaged_vs_first=scores(both, ref1))


def median_scores(rows):
    # Constant maps have undefined Pearson r. Do not silently omit their cases.
    return {key: (None if any(row[key] is None for row in rows)
                  else float(np.median([row[key] for row in rows]))) for key in rows[0]}


def extended(chains):
    """Describe all unique within-method pairs and all between-method pairs."""
    pairs = {}
    for method, maps in chains.items():
        pairs[method] = [scores(x, y) for x, y in combinations(maps, 2)]
    for method in sorted(chains.keys() - {"fsl"}):
        pairs[method + "_fsl"] = [scores(x, y) for x, y in product(chains[method], chains["fsl"])]
    means = {key: values.mean(0) for key, values in chains.items()}
    return dict(
        n_chains=len(chains["fsl"]),
        pair_summary={key: dict(n=len(rows), median=median_scores(rows),
                               r=[row["r"] for row in rows]) for key, rows in pairs.items()},
        averaged=scores(means["fnit"], means["fsl"]),
        candidate_averaged=(scores(means["candidate"], means["fsl"])
                            if "candidate" in means else None),
        averaged_support={key: support(image) for key, image in means.items()},
        all_draw_means={key: support(images) for key, images in chains.items()},
        support_frequency={key: np.bincount((images >= 0.1).sum(0).ravel(),
                                            minlength=len(images) + 1).tolist()
                           for key, images in chains.items()})


def read_json(path):
    return json.loads(path.read_text())


def checked_map(folder, name, expected, grid):
    path = folder / name
    if digest(path) != expected:
        raise ValueError(f"Changed posterior: {path}")
    image = nib.load(path)
    if image.shape != SHAPE or not np.allclose(image.affine, grid, rtol=0, atol=1e-3):
        raise ValueError("Posterior grid differs from input")
    values = image.get_fdata()
    if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
        raise ValueError("Invalid posterior fraction")
    return values


def collect(args, protocol, original, index):
    case = f"{index:02d}"
    roi = roi_path(args.standard_run, index)
    inputs = identity(roi)
    grid = nib.load(roi / "data.nii.gz").affine
    mask = nib.load(roi / "nodif_brain_mask.nii.gz")
    frozen = original["cases"][index - 1]
    if (frozen["case"] != index or frozen["inputs"] != inputs or not (mask.get_fdata() > 0).all()
            or not np.allclose(mask.affine, grid, rtol=0, atol=1e-4)):
        raise ValueError("Different ROI, mask or case")
    chains = dict(fnit=[], fsl=[])
    if (args.out / "candidate" / protocol).is_dir():
        chains["candidate"] = []
    records = []
    for i, seed in plan():
        if i != index:
            continue
        record = dict(seed=seed)
        for method in chains:
            ctl = method == "fsl"
            if ctl:
                base = args.reference if seed in SEEDS else args.out / "reference"
                folder = base / protocol / case / str(seed)
            elif method == "fnit" and seed == SEEDS[0]:
                folder = args.original / protocol / case / "candidate"
            else:
                source = "baseline" if method == "fnit" else "candidate"
                folder = args.out / source / protocol / case / str(seed)
            if method == "fnit" and seed == SEEDS[0]:
                rec = dict(**frozen["candidate"], outputs=frozen["output_sha256"])
            else:
                rec = read_json(folder / "receipt.json")
                if (rec["case"], rec["seed"], rec["protocol"], rec["inputs"]) != (
                        index, seed, protocol, inputs):
                    raise ValueError("Mismatched case, seed, protocol or input")
            if ctl:
                b, j, t = PROTOCOLS[protocol]
                expected = {"--nospat", "--nf=2", "--model=1", "--fudge=1.0",
                            f"--burnin={b}", f"--njumps={j}", f"--sampleevery={t}", f"--seed={seed}"}
                if (not expected.issubset(rec["argv"])
                        or rec["executable"] != frozen["reference"][0]["executable"]):
                    raise ValueError("Mismatched xfibres protocol or binary")
                name = "mean_f2samples.nii"
                sha = rec["maps"]["f2"]
                if seed in SEEDS and sha != frozen["reference"][SEEDS.index(seed)]["maps"]["f2"]:
                    raise ValueError("Changed published control")
                timing = dict(seconds=rec["reference_s"])
            else:
                config = dict(original["metadata"]["config"], seed=seed)
                if read_json(folder / "run.json")["config"] != config:
                    raise ValueError("Mismatched FNIT protocol")
                name = "mean_f2samples.nii.gz"
                sha = rec["outputs"][name]
                timing = {key: rec[key] for key in (*TIMING, "peak_bytes")}
            if not timing["seconds"] > 0:
                raise ValueError("Missing runtime")
            values = checked_map(folder, name, sha, grid)
            chains[method].append(values)
            record[method] = dict(**support(values), **timing, sha256=sha)
        records.append(record)
    return records, {key: np.stack(images) for key, images in chains.items()}


def review(args, protocol):
    published = read_json(args.reports / f"{protocol}.json")
    sources = ["baseline"]
    if (args.out / "candidate" / protocol).is_dir():
        sources.append("candidate")
    metadata = {key: read_json(args.out / key / protocol / "meta.json") for key in sources}
    if metadata["baseline"]["core"] != published["metadata"]["candidate_core"]:
        raise ValueError("Baseline source differs from the published implementation")
    if any(row["script"] != digest(Path(__file__).with_name("repeat.py"))
           or row["protocol"] != protocol for row in metadata.values()):
        raise ValueError("Unexpected validation script or protocol")
    result = []
    for index in range(1, 11):
        records, chains = collect(args, protocol, published, index)
        metrics = pair_report(chains)
        for key, name in (("original", "fnit"), ("fsl_repeat", "fsl_repeat")):
            frozen = published["cases"][index - 1]["scores"]["f2"][name]
            if any(abs(metrics[key][k] - v) > 1e-10 for k, v in frozen.items()):
                raise ValueError("Original full-grid scores do not match")
        if "candidate" in chains:
            metrics["tensor_start"] = scores(chains["candidate"][0], chains["fsl"][0])
        timing = {name: {key: sum(r[name][key] for r in records[:2])
                         for key in (("seconds",) if name == "fsl" else TIMING)}
                  for name in chains}
        row = dict(case=index, metrics=metrics, runs=records, two_chain_sums=timing,
                   averaged_support={k: support(v[:2].mean(0)) for k, v in chains.items()})
        if index == 6:
            row["extended"] = extended(chains)
        result.append(row)
    median = {k: median_scores([r["metrics"][k] for r in result]) for k in result[0]["metrics"]}
    times = {k: median_scores([r["two_chain_sums"][k] for r in result])
             for k in result[0]["two_chain_sums"]}
    timing_ratio = float(np.median([r["two_chain_sums"]["fsl"]["seconds"] /
                                    r["two_chain_sums"]["fnit"]["seconds"] for r in result]))
    return dict(protocol=protocol, metadata=metadata, n_cases=len(result), voxels_per_case=512,
                median=median, median_two_chain_sums=times, paired_time_ratio=timing_ratio,
                shared_support={k: sum(r["metrics"][k]["support_both"] for r in result)
                                for k in median}, cases=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=FROZEN)
    for flag in ("standard-run", "out", "original", "reference", "report"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    report = {key: review(args, key) for key in PROTOCOLS}
    with args.report.open("x") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
        stream.write("\n")
