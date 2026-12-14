"""Verify paired H200 outputs, optionally linking scores from a frozen case."""
import argparse
import hashlib
import json
import math
from pathlib import Path


FILES = {"highres/brainstem.nii.gz", "highres/thalamus.nii.gz",
         "highres/hippo-amygdala-left.nii.gz", "highres/hippo-amygdala-right.nii.gz",
         "labels.tsv", "subregions_native.nii.gz", "volumes.tsv"}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(root, archived):
    record = load(root / "candidate.json")
    require(record["case"] == "sub-%02d" % archived["case"] and
            record["mode"] == archived["mode"], "Different subject or protocol")
    require(record["input_sha256"] == archived["inputs"] and
            record["atlas_sha256"] == archived["atlas_sha256"], "Input or atlas mismatch")
    seconds = record["seconds"]
    require(record["tf32"] and record["threads"] == 4 and record["gpu"] == "NVIDIA H200"
            and math.isfinite(seconds) and seconds > 0, "Unexpected execution settings")
    require(0 < record["max_reserved_bytes"] <= 20_000_000_000, "Memory cap exceeded")
    for file in FILES | {"report.json"}:
        require(digest(root / file) == record["output_sha256"][file], f"Bad digest for {file}")
    report = load(root / "report.json")
    require(len(report["volumes"]) == 110 and len(report["fit_min_jacobians"]) == 4
            and all(value > 0 for value in report["fit_min_jacobians"].values()),
            "Incomplete or invalid output")
    # A score may be reused only for identical label volumes and tables.
    require(all(record["output_sha256"][f] == archived["output_sha256"][f] for f in FILES),
            "Changed labels or tables require independent native and high-resolution scoring")
    return record, report


def compare(old, new, archive=None):
    require(old.resolve() != new.resolve(), "Two independent result directories required")
    candidate = load(new / "candidate.json")
    case = int(candidate["case"].removeprefix("sub-"))
    if archive is not None:
        saved, = [row for row in load(archive)["cases"]
                  if row["case"] == case and row["mode"] == candidate["mode"]]
    else:
        first = load(old / "candidate.json")
        saved = dict(case=case, mode=candidate["mode"], inputs=first["input_sha256"],
                     atlas_sha256=first["atlas_sha256"], output_sha256=first["output_sha256"])
    a, x = check(old, saved)
    b, y = check(new, saved)
    for key in ("host", "torch", "cuda", "affinity"):
        require(a[key] == b[key], f"Different {key}")
    for key in ("fit_min_jacobians", "volumes"):
        require(x[key] == y[key], f"Changed {key}")
    result = {"case": case, "mode": saved["mode"], "same_device": a["uuid"] == b["uuid"],
              "matched_files": len(FILES), "baseline_s": a["seconds"], "candidate_s": b["seconds"],
              "paired_ratio": a["seconds"] / b["seconds"],
              "baseline_reserved_bytes": a["max_reserved_bytes"],
              "candidate_reserved_bytes": b["max_reserved_bytes"]}
    if archive is not None:
        result.update(archive_sha256=digest(archive), native_archive=saved["native"]["summary"],
                      hr_archive=saved["hr"]["summary"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    for name in ("old", "new", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    result = compare(args.old, args.new, args.archive)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, allow_nan=False))
