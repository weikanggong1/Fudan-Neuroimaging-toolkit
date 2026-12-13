"""Prepare a fixed case and bind previously obtained templates to the release catalog."""
import argparse
import json
from pathlib import Path

from validation.dmri_pipeline.public10_20261002 import download_cohort, prepare_inputs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--standard", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--catalog", type=Path, default=Path("src/fnit/_release_asset_catalog.json"))
    ap.add_argument("--case", type=int, choices=range(1, 11), required=True)
    args = ap.parse_args()
    catalog = json.loads(args.catalog.read_text())
    if catalog["release"] != "assets-v1":
        raise ValueError("Unexpected release")
    templates = args.root / "templates"
    templates.mkdir(parents=True, exist_ok=True)
    names = {"FMRIB58_FA_1mm.nii.gz", "FMRIB58_FA-skeleton_1mm.nii.gz",
             "MNI152_T1_1mm_brain.nii.gz", "FSL_HCP1065_tensor_1mm.nii.gz"}
    standard = [r for r in catalog["assets"] if r.get("status") == "published"
                and r.get("group") == "standard" and r.get("filename") in names]
    weights, = [r for r in catalog["assets"] if r.get("status") == "published"
                and r.get("group") == "weights" and r["name"] == "synthstrip.1.pt"]
    if len(standard) != 4:
        raise ValueError("Missing template metadata")
    for row in [*standard, weights]:
        name = row.get("filename", row["name"])
        path = (args.weights if row == weights else args.standard / name).resolve(strict=True)
        if path.stat().st_size != row["size"] or prepare_inputs.digest(path) != row["sha256"]:
            raise ValueError("Incorrect asset " + name)
        link = templates / name
        if not link.exists():
            link.symlink_to(path)
        if not link.samefile(path):
            raise ValueError("Different resource path")
    note = templates / "manifest.json"
    if not note.exists():
        with note.open("x") as f:
            json.dump(standard, f, indent=2)
    if json.loads(note.read_text()) != standard:
        raise ValueError("Existing template manifest differs")
    manifest = json.loads(Path(download_cohort.__file__).with_name("dataset_manifest.json").read_text())
    if (manifest["dataset"], manifest["version"], manifest["license"]) != ("ds003138", "1.0.1", "CC0"):
        raise ValueError("Unexpected dataset")
    subject = manifest["subjects"][args.case-1]
    bids = args.root / "bids"
    for row in manifest["files"]:
        if row["path"].startswith(subject + "/ses-1/"):
            download_cohort.obtain(row, bids)
    meta = prepare_inputs.prepare(manifest, bids, args.root / "input", args.case)
    if meta["shape"] != [120, 120, 68, 117]:
        raise ValueError("Unexpected 117-volume protocol")
    print(meta["case"], meta["shape"])


if __name__ == "__main__":
    main()
