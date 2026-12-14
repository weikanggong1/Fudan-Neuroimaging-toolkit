"""Verify public, aggregate-only receipts. Requires only the Python standard library."""

import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import median


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same_summary(actual, values):
    if isinstance(actual, dict):
        require(all(set(v) == set(actual) for v in values), "summary keys")
        for k, entry in actual.items():
            same_summary(entry, [v[k] for v in values])
    elif isinstance(actual, list):
        require(all(len(v) == len(actual) for v in values), "array lengths")
        for k, entry in enumerate(actual):
            same_summary(entry, [v[k] for v in values])
    elif actual is None:
        require(None in values, "unexpected null summary")
    else:
        require(
            isfinite(actual)
            and isclose(actual, median(values), rel_tol=1e-12, abs_tol=1e-15),
            "incorrect median",
        )


def check_stats(d):
    require(d["n"] > 0 and 0 <= d["different"] <= d["n"], "invalid support")
    require(d["nonfinite_mismatch"] == 0 and d["nan_both"] >= 0, "nonfinite mismatch")
    require(0 <= d["mae"] <= d["max_abs"] + 1e-14, "invalid MAE")
    require(d["r"] is None or -1.0000001 <= d["r"] <= 1.0000001, "invalid Pearson r")


def check_timing(result):
    for item in result["times"].values():
        candidate, reference = item["fnit_seconds"], item["original_seconds"]
        require(candidate > 0 and reference > 0, "invalid clock")
        require(
            isclose(item["speedup"], reference / candidate, rel_tol=1e-12),
            "incorrect paired ratio",
        )
    require(0 < result["peak_reserved_bytes"] <= 20_000_000_000, "peak memory")


def verify(report, expected):
    rows = report["measured"]
    require(report["fnit_end_to_end_n"] == 0, "This report excludes FNIT tracking")
    require(
        len(rows) == report["pre_n"] == report["post_n"] == expected, "missing results"
    )
    require(len(set(r["case"] for r in rows)) == len(rows), "duplicates")
    for row in rows:
        require(
            row["gradient_max_abs"] < 1e-8 and row["gradient_header_max_abs"] < 1e-8,
            "gradient drift",
        )
        require(0.65 < row["input_overlap"] <= 1, "input grid")
        require(
            row["reference_seconds"] > row["reference_tracking_seconds"] > 0,
            "tracking clock",
        )
        pre, post = row["pre"], row["post"]
        check_timing(pre)
        check_timing(post)
        for name in (
            "fa",
            "five_dwi",
            "gmwmi_dwi",
            "wm_raw",
            "wm_norm",
            "wm_response",
            "gm_response",
            "csf_response",
        ):
            check_stats(pre["metrics"][name])
        require(
            pre["metrics"]["wm_norm"]["n"]
            == pre["metrics"]["wm_raw"]["n"]
            == 45 * (pre["metrics"]["fa"]["n"] + pre["metrics"]["fa"]["nan_both"]),
            "SH coefficient count",
        )
        count = row["reference_tracks"]
        require(
            0 < count <= 10000
            and post["reference_tracks"] == post["fnit_tracks"] == count,
            "tractogram length",
        )
        require(all(0 < n <= count for n in post["assigned"]), "assigned endpoints")
        for name in ("weights", "sample"):
            d = post["metrics"][name]
            check_stats(d)
            require(d["n"] == count, "per-track vector length")
        for name in ("count", "sift2_fbc", "mean_length", "mean_fa"):
            d = post["metrics"][name]
            for key in ("all_offdiag", "nonzero_union", "common", "diagonal"):
                check_stats(d[key])
            require(
                d["all_offdiag"]["n"] == 3486 and d["diagonal"]["n"] == 84,
                "atlas shape",
            )
            require(d["common"]["n"] <= d["nonzero_union"]["n"] <= 3486, "edge counts")
            require(
                isclose(
                    d["support_dice"],
                    2 * d["common"]["n"] / (d["common"]["n"] + d["nonzero_union"]["n"]),
                ),
                "support Dice",
            )
    for k in ("pre", "post", "reference_seconds", "reference_tracking_seconds"):
        same_summary(report["median_" + k], [r[k] for r in rows])
    print(
        f"{len(rows)} paired cases. {sum(r['reference_tracks'] for r in rows)} shared streamlines. FNIT end-to-end: excluded."
    )
    for stage, key in (("pre", "prefix"), ("post", "suffix")):
        t = report["median_" + stage]["times"][key]
        print(
            f"{stage}: FNIT {t['fnit_seconds']:.4f} s, MRtrix {t['original_seconds']:.4f} s, paired median {t['speedup']:.4f}x"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "path", type=Path, nargs="?", default=Path(__file__).with_name("results.json")
    )
    parser.add_argument("--expected", type=int, default=10)
    args = parser.parse_args()
    verify(json.loads(args.path.read_text(encoding="utf-8")), args.expected)
