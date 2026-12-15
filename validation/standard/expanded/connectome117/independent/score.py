"""Compare independent iFOD2 runs from two roots containing caseNN/final.json.

The 3,486 undirected non-self edges, union of supported edges, shared edges,
and 84 self-edges are scored separately. Bias = FNIT minus reference. There is
no assumed correspondence or ordering of streamlines between the two runs.
"""

import argparse
import json
import math
import re
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from statistics import median

import numpy as np

KEYS = ("count", "sift2_fbc", "mean_length", "mean_fa")
CASES = tuple(range(1, 11))
UPPER = np.triu_indices(84, k=1)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_case(root, number, seed=0):
    folder = root / f"case{number:02d}"
    doc = json.loads((folder / "final.json").read_bytes())
    require(type(doc["case"]) is int and doc["case"] == number, "wrong case")
    require(doc["seeds"] == 10000 and doc["seed"] == seed, "seed protocol")
    tracks = doc["track_count"]
    require(type(tracks) is int and 0 < tracks <= doc["seeds"], "accepted tracks")
    if seed == 0:
        require(0 < doc["steps"]["track"] < doc["seconds"] < math.inf, "invalid clock")
    else:
        require(0 < doc["steps"]["track"] < math.inf, "invalid tracking clock")
    matrices = {}
    for key in KEYS:
        name = key + ".csv"
        data = (folder / name).read_bytes()
        require(sha256(data).hexdigest() == doc["artifacts"][name], f"checksum {name}")
        a = np.loadtxt(BytesIO(data), delimiter=",")
        require(
            a.shape == (84, 84) and np.array_equal(a, a.T), f"shape/symmetry {name}"
        )
        require(np.isfinite(a).all() and (a >= 0).all(), f"invalid values {name}")
        matrices[key] = a
    count, weights = matrices["count"], matrices["sift2_fbc"]
    require(np.array_equal(count, np.rint(count)), "fractional streamline count")
    require(0 < np.triu(count).sum() <= tracks, "assigned tracks")
    require(not weights[count == 0].any(), "weight without tracks")
    for key in ("mean_fa", "mean_length"):
        require(not matrices[key][weights == 0].any(), f"{key} without weight")
    return doc, matrices


def statistics(x, y):
    """x = FNIT, y = reference, with identical edge indices in both arrays."""
    delta = x - y
    r = None
    if x.size and np.ptp(x) > 0 and np.ptp(y) > 0:
        r = float(np.corrcoef(x, y)[0, 1])
    return {
        "n": int(x.size),
        "r": r,
        "mae": float(np.abs(delta).mean()) if x.size else None,
        "bias": float(delta.mean()) if x.size else None,
        "fnit_mean": float(x.mean()) if x.size else None,
        "original_mean": float(y.mean()) if y.size else None,
    }


def edge_scores(candidate, original, name):
    x, y = candidate[name][UPPER], original[name][UPPER]
    # A weighted mean can legitimately be zero even though the edge exists.
    support = "count" if name == "count" else "sift2_fbc"
    a = candidate[support][UPPER] > 0
    b = original[support][UPPER] > 0
    common, union = a & b, a | b
    size = int(a.sum() + b.sum())
    return {
        "fnit_active": int(a.sum()),
        "original_active": int(b.sum()),
        "support_dice": 2 * int(common.sum()) / size if size else None,
        "all_offdiag": statistics(x, y),
        "nonzero_union": statistics(x[union], y[union]),
        "common": statistics(x[common], y[common]),
        "diagonal": statistics(candidate[name].diagonal(), original[name].diagonal()),
    }


def timing(candidate, original):
    return {
        "fnit_seconds": candidate,
        "original_seconds": original,
        "speedup": original / candidate,
    }


def pair(candidate, original, number):
    ref, y = read_case(original, number)
    fnit, x = read_case(candidate, number)
    for key in ("binding", "host"):
        require(ref[key] and ref[key] == fnit[key], f"unmatched {key}")
    require(fnit["max_allocated_bytes"] > 0 and fnit["gpu"], "GPU receipt")
    # Publish a single digest even when the private receipt uses file paths.
    source = fnit["source_sha256"]
    digests = list(source.values()) if isinstance(source, dict) else [source]
    require(
        digests and all(re.fullmatch(r"[a-fA-F0-9]{64}", v) for v in digests),
        "source digest",
    )
    if isinstance(source, dict):
        source = sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
    result = {
        "times": {
            "complete": timing(fnit["seconds"], ref["seconds"]),
            "track": timing(fnit["steps"]["track"], ref["steps"]["track"]),
        },
        "peak_allocated_bytes": fnit["max_allocated_bytes"],
        "fnit_tracks": fnit["track_count"],
        "original_tracks": ref["track_count"],
        "fnit_assigned": int(np.triu(x["count"]).sum()),
        "original_assigned": int(np.triu(y["count"]).sum()),
        "metrics": {key: edge_scores(x, y, key) for key in KEYS},
    }
    return ref["binding"], source, result


def medians(values):
    """Keep summaries undefined if any subject's statistic is undefined."""
    if isinstance(values[0], dict):
        return {key: medians([v[key] for v in values]) for key in values[0]}
    return None if None in values else median(values)


def score(original, candidate, cases=CASES):
    require(
        cases and len(set(cases)) == len(cases) and set(cases) <= set(CASES),
        "case list",
    )
    require(not original.samefile(candidate), "duplicate roots")
    rows, bindings, sources = [], set(), set()
    for number in cases:
        try:
            binding, source, result = pair(candidate, original, number)
            require(binding not in bindings, "duplicate input binding")
            bindings.add(binding)
            sources.add(source)
            require(len(sources) == 1, "mixed FNIT source")
            rows.append(result)
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"case{number:02d}: {error}") from error
    totals = {
        key: sum(row[key] for row in rows)
        for key in (
            "fnit_tracks",
            "original_tracks",
            "fnit_assigned",
            "original_assigned",
        )
    }
    return {
        "fnit_end_to_end_n": len(rows),
        "source_sha256": sources.pop(),
        "seeds_per_subject": 10000,
        "seed": 0,
        "off_diagonal_edges_per_subject": len(UPPER[0]),
        "peak_allocated_bytes": max(row["peak_allocated_bytes"] for row in rows),
        "faster_cases": sum(row["times"]["complete"]["speedup"] > 1 for row in rows),
        "totals": totals,
        "median": medians(rows),
        "measured": [dict(case=i, **row) for i, row in zip(cases, rows)],
    }


def details(report, reference, candidate, repeat):
    """Add clocks and random-seed control only for fully verified live runs."""
    for row in report["measured"]:
        i = row["case"]
        ref, original = read_case(reference, i)
        fnit, _ = read_case(candidate, i)
        rep, alternate = read_case(repeat, i, seed=1)
        for k in ("host", "binding"):
            require(rep[k] == ref[k], "repeat input mismatch")
        require(
            rep["artifacts"]["tracks.tck"] != ref["artifacts"]["tracks.tck"],
            "identical repeat",
        )
        require(
            fnit["tracking"]["backend"] == "fnit-torch-ifod2-act" and fnit["tf32"],
            "wrong engine",
        )
        require(
            fnit["gpu"] == "NVIDIA H200" and fnit["max_allocated_bytes"] <= 19e9,
            "device policy",
        )
        for key in (
            "step_size",
            "min_dist",
            "max_dist",
            "max_angle",
            "samples_per_step",
            "fod_power",
            "threshold",
        ):
            value = fnit["tracking"]["tck_header"][key]
            require(
                np.isclose(
                    value,
                    dict(
                        step_size=1,
                        min_dist=4,
                        max_dist=250,
                        max_angle=45,
                        samples_per_step=3,
                        fod_power=0.5,
                        threshold=0.1,
                    )[key],
                ),
                "protocol mismatch",
            )
        row["repeat"] = {key: edge_scores(alternate, original, key) for key in KEYS}
        row["repeat_tracks"] = rep["track_count"]
        row["repeat_assigned"] = int(np.triu(alternate["count"]).sum())
        row["seconds"] = dict(
            fnit=fnit["steps"], reference=ref["steps"], reference_repeat=rep["steps"]
        )
        row["fnit_api_seconds"] = fnit["api"]
        row["mean_length_mm"] = fnit["length_mm"]
        for item in (fnit, ref):
            require(
                all(0 < v < math.inf for v in item["steps"].values()),
                "invalid stage time",
            )
            require(
                sum(item["steps"].values()) <= item["seconds"] + 1.0e-5,
                "overlapping clocks",
            )
    for field in (
        "seconds",
        "repeat",
        "repeat_tracks",
        "repeat_assigned",
        "fnit_api_seconds",
        "mean_length_mm",
    ):
        report["median"][field] = medians([r[field] for r in report["measured"]])
    report["totals"]["repeat_tracks"] = sum(
        r["repeat_tracks"] for r in report["measured"]
    )
    report["repeat_seed"] = 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cases", type=int, nargs="+", default=CASES)
    parser.add_argument("--repeat", type=Path)
    args = parser.parse_args()
    report = score(args.original, args.candidate, args.cases)
    if args.repeat:
        details(report, args.original, args.candidate, args.repeat)
    content = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(content)
    print(f"{report['fnit_end_to_end_n']} paired independent tractograms")
    for key, clock in report["median"]["times"].items():
        print(
            f"{key}: FNIT {clock['fnit_seconds']:.3f} s, MRtrix3 {clock['original_seconds']:.3f} s, paired {clock['speedup']:.3f}x"
        )
    for key, values in report["median"]["metrics"].items():
        print(
            key,
            "all r",
            values["all_offdiag"]["r"],
            "union r",
            values["nonzero_union"]["r"],
            "support Dice",
            values["support_dice"],
            "shared MAE",
            values["common"]["mae"],
        )


if __name__ == "__main__":
    main()
