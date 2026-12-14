"""Export anonymized per-subject stage clocks from the paired run and the official log."""

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path

OFFICIAL = {
    "registration": 2,
    "_msmsulc0": 1,
    "_msmsulc1": 1,
    "mcflirt": 1,
    "fast": 1,
    "bbregister": 1,
    "volume_to_surface": 2,
    "metric_dilate": 2,
    "gen_cifti": 1,
}
VOLUME = (
    "bold_reference",
    "epi_synthstrip",
    "t1_synthstrip",
    "fast",
    "t1_to_mni_affine",
    "t1_to_mni_nonlinear",
    "feat_core",
    "bbr_refinement",
    "pica_aroma_confounds",
    "mni_resampling",
    "single_pass_preproc",
)
SURFACE = (
    "native_surface_preparation",
    "msmsulc_preparation_and_registration",
    "hemisphere_projection",
    "L_ribbon",
    "R_ribbon",
    "L_dilate",
    "R_dilate",
    "L_resample",
    "R_resample",
    "cifti",
)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def node_times(text):
    pairs = re.findall(r'\[Node\] Finished "([^"]+)", elapsed time ([0-9.]+)s', text)
    nodes = {}
    for name, count in OFFICIAL.items():
        values = [float(t) for label, t in pairs if label == name]
        check(
            len(values) == count,
            f"Expected {count} executions of {name}, saw {len(values)}",
        )
        nodes[name] = values
    return nodes


def measure(root, folder, subject, sequence, tag):
    check(re.fullmatch(r"sequence[0-9]+", sequence), "invalid batch")
    check(re.fullmatch("ref" + subject[-2:] + r"[a-z]?", tag), "unexpected reference")
    runs = root / "runs/finish2226"
    result = json.loads((folder / sequence / tag / "paired.json").read_bytes())
    check(
        (result["subject"], result["sequence"], result["reference_tag"])
        == (subject, sequence, tag),
        "pair identity",
    )
    cand = (runs / "fmri" / sequence / subject / "candidate.json").read_bytes()
    log = (root / "logs/finish2226/fprep" / (tag + ".log")).read_bytes()
    check(
        hashlib.sha256(cand).hexdigest() == result["sha256"]["candidate_receipt"],
        "FNIT record changed",
    )
    accepted = result["reference_acceptance"]
    check(
        accepted["accepted"]
        and hashlib.sha256(log).hexdigest() == accepted["log_sha256"],
        "reference log changed",
    )
    record = json.loads(cand)
    check(
        record["subject"] == subject and record["reconstruction"] == "provided",
        "candidate mismatch",
    )
    nodes = node_times(log.decode("utf-8", errors="replace"))
    times = {"fnit_" + k: record["volume_stages"][k] for k in VOLUME}
    times.update({"fnit_" + k: record["stages"][k] for k in SURFACE})
    for k in ("fast", "mcflirt", "bbregister", "gen_cifti"):
        times["official_" + k] = nodes[k][0]
    times["official_registration_sum"] = sum(nodes["registration"])
    times["official_msmsulc_max"] = max(nodes["_msmsulc0"][0], nodes["_msmsulc1"][0])
    for k in ("volume_to_surface", "metric_dilate"):
        times["official_" + k + "_max"] = max(nodes[k])
    for k in ("dilate", "ribbon"):
        times["fnit_" + k + "_max"] = max(times["fnit_L_" + k], times["fnit_R_" + k])
    check(
        all(math.isfinite(t) and t >= 0 for t in times.values()),
        "incorrect stage clock",
    )
    return {"subject": subject, **times}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--scores", required=True, type=Path)
    cli.add_argument(
        "--manifest", type=Path, default=Path(__file__).with_name("pairs.json")
    )
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    manifest = args.manifest.read_bytes()
    status = json.loads((args.scores / "status.json").read_bytes())
    check(
        hashlib.sha256(manifest).hexdigest() == status["manifest_sha256"],
        "manifest mismatch",
    )
    check(status["counts"]["paired"] == 10, "require ten accepted pairs")
    mapping = json.loads(manifest)
    check(set(mapping) == {f"sub-{i:02d}" for i in range(1, 11)}, "subject list")
    rows = [
        measure(args.root, args.scores, sub, *mapping[sub]) for sub in sorted(mapping)
    ]
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
