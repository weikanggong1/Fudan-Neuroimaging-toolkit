"""Relate the full-run measurements to identical tracking before FOD compaction."""

import argparse
import json
from pathlib import Path
from score import read_case, require, medians, KEYS


def compare(before, after, numbers):
    rows = []
    sources = set()
    for i in numbers:
        old, x = read_case(before, i)
        new, y = read_case(after, i)
        for f in ("binding", "host", "gpu", "torch", "tf32", "tracking"):
            require(old[f] == new[f], f"unmatched {f}")
        for f in ("pipeline.py", "response.py"):
            require(
                old["source_sha256"][f] == new["source_sha256"][f], f"unmatched {f}"
            )
        require(old["tracking"]["backend"] == "fnit-torch-ifod2-act", "not PyTorch")
        sources.add((old["source_sha256"]["fod.py"], new["source_sha256"]["fod.py"]))
        require(
            len(sources) == 1 and next(iter(sources))[0] != next(iter(sources))[1],
            "unverified sources",
        )
        row = dict(
            case=i,
            old_seconds=old["seconds"],
            new_seconds=new["seconds"],
            old_fit=old["steps"]["fod"],
            new_fit=new["steps"]["fod"],
            fit_gain=old["steps"]["fod"] / new["steps"]["fod"],
            gain=old["seconds"] / new["seconds"],
            before_tracks=old["track_count"],
            after_tracks=new["track_count"],
            changes={
                key: dict(
                    max_abs=float(abs(x[key] - y[key]).max()),
                    mae=float(abs(x[key] - y[key]).mean()),
                    changed_elements=int((x[key] != y[key]).sum()),
                )
                for key in KEYS
            },
        )
        rows.append(row)
    old_sha, new_sha = sources.pop()
    return dict(
        previous_fod_sha256=old_sha,
        final_fod_sha256=new_sha,
        n=len(rows),
        median=medians([{k: v for k, v in row.items() if k != "case"} for row in rows]),
        measured=rows,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    report = compare(args.before, args.after, range(1, 11))
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
