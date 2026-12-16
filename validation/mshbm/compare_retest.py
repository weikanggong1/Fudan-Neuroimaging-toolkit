"""Compare two pipelines on two separate acquisition days for one participant.

Input: four already cleaned, frame-matched [T, 59412] float32 .npy arrays in
HCP_40 fsLR cortical order. Fit each scan separately, including both halves of
that scan only. See docs/recon_all/SPHERE_MSHBM.md for the cleaning protocol.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score, cohen_kappa_score

from fnit.mshbm import FNIT_mshbm, load_assets


def compare(first, second):
    """Zero is missing, including when both maps are missing at a vertex."""
    x, y = np.asarray(first), np.asarray(second)
    if x.shape != y.shape or x.ndim != 1 or not x.size:
        raise ValueError("Need two nonempty maps on the same cortical grid")
    for labels in (x, y):
        if labels.dtype.kind not in "iu" or labels.min() < 0 or labels.max() > 17:
            raise ValueError("Expected fixed integer network IDs 0 through 17")
    valid = (x > 0) & (y > 0)
    matched = valid & (x == y)
    denominators = np.bincount(x.astype(np.int64), minlength=18)[1:]
    denominators += np.bincount(y.astype(np.int64), minlength=18)[1:]
    intersection = np.bincount(x[matched].astype(np.int64), minlength=18)[1:]
    available = denominators > 0
    if valid.sum() < 2 or np.unique(np.concatenate([x[valid], y[valid]])).size < 2:
        raise ValueError("Insufficient labeled overlap for ARI and kappa")
    return dict(agreement=float(matched.mean()),
                mean_dice=float(np.mean(2 * intersection[available] / denominators[available])),
                ari=float(adjusted_rand_score(x[valid], y[valid])),
                kappa=float(cohen_kappa_score(x[valid], y[valid])),
                networks=int(available.sum()), labeled=int(valid.sum()))


def score_maps(official_a, official_b, fnit_a, fnit_b):
    """Average the two directions within participant before group analysis."""
    def average(first, second):
        return {k: (first[k] + second[k]) / 2 for k in ("agreement", "mean_dice", "ari", "kappa")}

    same = [compare(official_a, fnit_a), compare(official_b, fnit_b)]
    cross = [compare(official_a, fnit_b), compare(official_b, fnit_a)]
    return dict(official_retest=compare(official_a, official_b),
                fnit_retest=compare(fnit_a, fnit_b),
                same_day=average(*same), cross_day=average(*cross),
                same_day_pairs=same, cross_day_pairs=cross)


def _read(path):
    data = np.load(path, allow_pickle=False, mmap_mode="r")
    if (data.ndim != 2 or data.shape[1] != 59412 or len(data) < 60
            or data.dtype != np.float32 or not np.isfinite(data).all()):
        raise ValueError("Expected a finite float32 array with shape [T >= 60, 59412]")
    return data


def evaluate(official, fnit):
    """Paths must be in the same day order, with identical retained frames per day."""
    if len(official) != 2 or len(fnit) != 2:
        raise ValueError("Provide exactly two scans per pipeline")
    series = [_read(path) for path in (*official, *fnit)]
    if any(series[i].shape != series[i + 2].shape for i in range(2)):
        raise ValueError("Paired scans must have the same frames")
    hashes = [hashlib.sha256(np.ascontiguousarray(x)).digest() for x in series]
    if set(hashes[::2]) & set(hashes[1::2]):
        raise ValueError("The same time series was supplied for different days")
    assets = load_assets()
    maps = []
    for data in series:
        labels, history = FNIT_mshbm(data, assets, input_kind="timeseries", w=200., c=50.)
        cost = np.array([step["cost"] for step in history])
        if (len(cost) < 2 or not np.isfinite(cost).all()
                or abs(cost[-1] - cost[-2]) > 1e-4 * max(abs(cost[-2]), 1)):
            raise ValueError("MS-HBM did not converge")
        cortex = labels[assets["cortex_mask"]].copy()
        cortex[np.ptp(data, axis=0) == 0] = 0
        maps.append(cortex)
    return dict(frames=[len(x) for x in series[:2]], vertices=59412, **score_maps(*maps))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", type=Path, nargs=2, required=True, metavar=("A", "B"))
    parser.add_argument("--fnit", type=Path, nargs=2, required=True, metavar=("A", "B"))
    args = parser.parse_args()
    print(json.dumps(evaluate(args.official, args.fnit), indent=2, allow_nan=False))
