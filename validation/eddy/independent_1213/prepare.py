"""Reconstruct four fixed ds003138 acquisitions and verify the 52-volume protocol."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
from validation.dmri_pipeline.public10_20261002.download_cohort import obtain
from validation.standard.anatomy import digest
from validation.standard.prepare_advanced_dwi import _prepare

from validation.standard import anatomy

HERE = Path(__file__).resolve().parent
VALIDATION = Path(anatomy.__file__).resolve().parents[1]
COHORT = HERE / "cohort.json"
FROZEN = HERE / "frozen.json"
NAMES = ("dwi.nii", "mask.nii", "bvec", "bval", "index.txt", "acqparams.txt")


def read(path):
    return json.loads(path.read_text())


def require(condition, error):
    if not condition:
        raise ValueError(error)


def protocol():
    cohort, frozen = read(COHORT), read(FROZEN)
    require(
        digest(COHORT) == frozen["source"]
        and cohort["dataset"] == "ds003138"
        and cohort["version"] == "1.0.1"
        and cohort["license"] == "CC0",
        "Wrong input manifest",
    )
    prior = read(VALIDATION / "dmri_pipeline/public10_20261002/dataset_manifest.json")
    prior114 = (VALIDATION / "standard/ds000114.sha256").read_text().splitlines()
    rows = [line.split() for line in prior114 if line.endswith(".nii.gz")]
    originals = set(prior["subjects"]) | {name.split("/")[0] for _, name in rows}
    require(
        len(originals) == 20 and not originals.intersection(cohort["subjects"]),
        "Shared public participant ID",
    )
    require(
        prior["git_commit"] == cohort["git_commit"]
        and cohort["original"] == prior["subjects"]
        and len(set(cohort["subjects"])) == 4
        and len(cohort["files"]) == 80
        and cohort["subjects"][:2] == cohort["development"]
        and cohort["subjects"][2:] == cohort["holdout"],
        "Changed independent split",
    )
    old_md5 = {
        r["content_digest"] for r in prior["files"] if r["path"].endswith(".nii.gz")
    }
    old_sha = {sha for sha, _ in rows}
    images = [r for r in cohort["files"] if r["path"].endswith(".nii.gz")]
    require(
        len(old_md5) == 70
        and len(old_sha) == 30
        and len(images) == len({r["sha256"] for r in images}) == 28
        and all(
            r["sha256"] not in old_sha
            and r["content_digest_algorithm"] == "md5"
            and r["content_digest"] not in old_md5
            for r in images
        ),
        "Duplicate image",
    )
    for i, case in enumerate(frozen["cases"], 1):
        require(
            case["case"] == i
            and case["subject"] == cohort["subjects"][i - 1]
            and case["split"] == ("development" if i <= 2 else "holdout"),
            "Changed case or split",
        )
    require(len(frozen["cases"]) == 4, "Expected four cases")
    return cohort, frozen


def verify_data(case, data):
    require(
        all(digest(data / name) == sha for name, sha in case["sha256"].items()),
        "Prepared data differs from the pre-run input hashes",
    )
    dwi, mask = (nib.load(data / f) for f in ("dwi.nii", "mask.nii"))
    require(
        dwi.shape == (120, 120, 68, 52)
        and dwi.shape[:3] == mask.shape
        and np.allclose(dwi.affine, mask.affine, rtol=0, atol=1e-4),
        "DWI or mask grid mismatch",
    )
    b = np.loadtxt(data / "bval").ravel()
    g = np.loadtxt(data / "bvec")
    require(
        np.array_equal(b, np.r_[0, np.full(20, 1000), 0, np.full(30, 2000)])
        and g.shape == (3, 52)
        and np.allclose(np.linalg.norm(g, axis=0), b > 0, rtol=0, atol=2e-6),
        "Incorrect directions or b values",
    )
    require(
        np.array_equal(
            np.loadtxt(data / "acqparams.txt"),
            [[0, -1, 0, 0.126134], [0, 1, 0, 0.126134]],
        )
        and np.array_equal(np.loadtxt(data / "index.txt").ravel(), np.ones(52)),
        "Wrong phase encoding, total readout time or index",
    )


def prepare(root, index):
    cohort, frozen = protocol()
    case = frozen["cases"][index - 1]
    data = root / "input" / str(index)
    if data.exists():
        raise FileExistsError(data)
    subject = case["subject"]
    rows = [r for r in cohort["files"] if r["path"].startswith(subject + "/ses-1/")]
    require(len(rows) == 20, "Incomplete acquisition")
    raw = root / "raw"

    def download(row):
        result = obtain(row, raw)
        require(result["sha256"] == row["sha256"], "Unexpected original SHA-256")

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download, rows))
    data.mkdir(parents=True)
    _prepare(raw, data, subject)
    t1 = raw / subject / "ses-1/anat" / f"{subject}_ses-1_T1w.nii.gz"
    (data / "T1w.nii.gz").symlink_to(t1.resolve())
    verify_data(case, data)
    with (data / "provenance.json").open("x") as stream:
        json.dump(
            {
                "dataset": cohort["dataset"],
                "version": cohort["version"],
                "visit": "ses-1",
                "case": index,
                "subject": subject,
                "split": case["split"],
                "sha256": case["sha256"],
                "sources": rows,
                "manifest": digest(COHORT),
            },
            stream,
            indent=2,
        )
    print(index, case["split"], data, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument(
        "--cases", type=int, nargs="+", choices=range(1, 5), default=[1, 2, 3, 4]
    )
    args = parser.parse_args()
    if len(set(args.cases)) != len(args.cases):
        parser.error("Duplicate case selection")
    for i in args.cases:
        prepare(args.runs.resolve(), i)


if __name__ == "__main__":
    main()
