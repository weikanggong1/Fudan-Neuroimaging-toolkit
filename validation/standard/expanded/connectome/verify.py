"""Verify the public summary or independently rescore every saved file pair."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_files(row, ref, fnit):
    import numpy as np

    case = "sub-%02d" % row["case"]
    ref, fnit = ref / case, fnit / case
    assert (ref / "shared.tck").is_file()
    for folder, digests in [(ref, row["inputs"]["fixture"]), (fnit, row["outputs"])]:
        for filename, digest in digests.items():
            assert sha(folder / filename) == digest, filename
    commands = json.loads((ref / "calls.json").read_text())
    for name, call in commands.items():
        assert call["returncode"] == 0 and call["seconds"] == row["reference_s"][name]
    for name, err in row["error"].items():
        sample = name == "sample"
        filename = name + (".txt" if sample else ".csv")
        a, b = [
            np.loadtxt(folder / filename, delimiter=None if sample else ",")
            for folder in (ref, fnit)
        ]
        if sample:
            assert a.shape == b.shape == (row["accepted"],)
        else:
            assert a.shape == b.shape == (84, 84)
            assert np.array_equal(a, a.T) and np.array_equal(b, b.T)
            a, b = a[np.triu_indices(84)], b[np.triu_indices(84)]
        assert np.isfinite(a).all() and np.isfinite(b).all()
        assert (a != b).sum() == err["different"]
        active = (a != 0) | (b != 0)
        assert active.sum() == err["n_used"]
        if name == "count":
            assert a.sum() == row["assigned_ref"] and b.sum() == row["assigned_fnit"]
        delta = abs(a - b)
        assert delta.max() == err["max_abs"]
        assert np.isclose(delta.mean(), err["mae"], rtol=1e-12, atol=1e-15)
        assert np.isclose(
            delta[active].mean(), err["active_mae"], rtol=1e-12, atol=1e-15
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    assert bool(args.reference) == bool(args.candidate)
    results = json.loads(args.receipt.read_text())
    rows = results["cases"]
    assert [r["case"] for r in rows] == list(range(1, 11))
    for field in ("t1_hash", "dwi_hash"):
        assert len({r["inputs"][field] for r in rows}) == 10
    if args.source:
        for name, digest in results["sources"].items():
            assert sha(args.source / name) == digest
    for r in rows:
        assert r["error"]["count"]["n"] == 3570
        assert r["assigned_ref"] == r["assigned_fnit"] <= r["accepted"] <= 4096
        assert r["error"]["count"]["different"] == 0
        assert r["ratio"] == r["reference_s"]["total"] / r["fnit_s"]["total"]
        if args.reference:
            verify_files(r, args.reference, args.candidate)
    print(
        "accepted",
        sum(r["accepted"] for r in rows),
        "assigned",
        sum(r["assigned_ref"] for r in rows),
    )
    for k in ("sample", "matrix", "total"):
        pairs = [(r["reference_s"][k], r["fnit_s"][k]) for r in rows]
        print(
            k,
            median(p[0] for p in pairs),
            median(p[1] for p in pairs),
            median(a / b for a, b in pairs),
            sum(a > b for a, b in pairs),
        )
    for k in ("sample", "count", "mean_length", "mean_fa"):
        values = [r["error"][k] for r in rows]
        print(
            k,
            sum(v["n"] for v in values),
            sum(v["n_used"] for v in values),
            max(v["max_abs"] for v in values),
            median(v["active_mae"] for v in values),
        )


if __name__ == "__main__":
    main()
