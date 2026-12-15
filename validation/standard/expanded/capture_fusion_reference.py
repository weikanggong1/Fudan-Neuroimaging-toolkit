"""Record a small sample of real MSMSulc graph calls with an externally built baseline.

Run as a dedicated benchmark process. This instrumented pass is never timed
as an end-to-end result. No MRI or graph data are included in the package.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from threading import Lock
from unittest.mock import patch

from .msm import load_inputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prepared", required=True, type=Path)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    from fnit import FNIT_newmsm
    from fnit.msm import MSMSulcInputs, _fastpd_native
    from .surface_native import CONFIG
    from ..anatomy import digest

    if not (args.prepared / "prepared.json").is_file():
        p.error("Supply the subject directory containing prepared.json")
    if digest(args.config) != CONFIG:
        p.error("Need the pinned MSMSulcStrainFinalconf")
    inputs = {h: MSMSulcInputs(**{k: Path(v) for k, v in row.items()})
              for h, row in load_inputs(args.prepared).items()}
    args.output.mkdir(parents=True, exist_ok=False)
    original = _fastpd_native.optimize
    count = Counter()
    lock = Lock()
    kept = []
    samples = {1, 2, 3, 9, 17, 45, 89, 156, 207, 310, 501, 914}

    def record(faces, costs, n):
        result = original(faces, costs, n)
        with lock:
            count[n] += 1
            if count[n] in samples:
                kept.append((f"{n}_{count[n]}", faces, costs, result))
        return result

    with patch.object(_fastpd_native, "optimize", record):
        FNIT_newmsm(method="msmsulc", inputs=inputs, output_dir=args.output / "spheres",
                    config=args.config, parallel=True, cpu_threads=2, device="cuda:0",
                    qc_policy="report")
    if not kept:
        raise RuntimeError("No fusion calls observed")
    for name, faces, costs, labels in kept:
        for suffix, data in (("faces", faces), ("cost", costs), ("answer", labels)):
            (args.output / f"{name}.{suffix}").write_bytes(data)
    print(f"{len(kept)} sampled graphs from {sum(count.values())} calls")


if __name__ == "__main__":
    main()
