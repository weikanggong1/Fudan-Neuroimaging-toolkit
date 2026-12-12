"""Fetch or verify the fixed OpenNeuro ds000114 v1.0.2 benchmark cohort.

Use the ses-test scans only. SHA-256 hashes of all 30 images were recorded
after checking sizes and MD5E keys from the tagged Git annex snapshot.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import shutil
import tempfile
import time
from urllib.request import urlopen


COMMIT = "6299834614e9ae7df1e2fc5922545331b5c7f022"
METADATA = f"https://raw.githubusercontent.com/OpenNeuroDatasets/ds000114/{COMMIT}"
IMAGES = "https://s3.amazonaws.com/openneuro.org/ds000114"
SUBJECTS = tuple(f"sub-{i:02d}" for i in range(1, 11))
SHARED = ("dataset_description.json", "dwi.bval", "dwi.bvec",
          "task-fingerfootlips_bold.json", "task-fingerfootlips_events.tsv")
HASHES = {name: sha for sha, name in (
    line.split() for line in Path(__file__).with_name("ds000114.sha256").read_text().splitlines()
)}


def _files(subject: str):
    """Map local paths to original files, expanding BIDS inherited metadata."""
    if subject not in SUBJECTS:
        raise ValueError(f"Unknown subject: {subject}")
    prefix = f"{subject}/ses-test"
    for folder, suffix in (("anat", "T1w"), ("dwi", "dwi"), ("func", "task-fingerfootlips_bold")):
        image = f"{prefix}/{folder}/{subject}_ses-test_{suffix}.nii.gz"
        yield image, image
    for name in SHARED[1:]:
        folder = "dwi" if name.startswith("dwi.") else "func"
        yield f"{prefix}/{folder}/{subject}_ses-test_{name}", name


def _check(path: Path, source: str) -> None:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            sha.update(block)
    if sha.hexdigest() != HASHES[source]:
        raise ValueError(f"SHA-256 mismatch: {path}")


def verify_subject(data: Path, subject: str) -> None:
    """Verify all seven subject files offline before running a benchmark."""
    for filename, source in _files(subject):
        _check(Path(data) / filename, source)


def verify_fixed(data: Path, subject: str) -> None:
    other = "sub-02" if subject == "sub-01" else "sub-01"
    filename, source = next(_files(other))
    _check(Path(data) / filename, source)


def _download(url: str, path: Path) -> None:
    for attempt in range(3):
        try:
            with urlopen(url, timeout=120) as src, path.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=2**20)
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def _prepare(root: Path, name: str, source: str, verify_only: bool) -> None:
    target = root / name
    if target.exists() or verify_only:
        _check(target, source)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        staged = Path(directory) / target.name
        if name == source:
            base = METADATA if source in SHARED else IMAGES
            _download(f"{base}/{source}", staged)
        else:
            shutil.copyfile(root / source, staged)
        _check(staged, source)
        staged.replace(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Dataset root outside the repository")
    parser.add_argument("--subject", choices=SUBJECTS, help="Select one subject (default: all ten)")
    parser.add_argument("--with-fixed", action="store_true", help="Include the registration target T1w")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=3)
    parser.add_argument("--verify-only", action="store_true", help="No downloads or writes")
    args = parser.parse_args()
    subjects = [args.subject] if args.subject else SUBJECTS
    if args.subject and args.with_fixed:
        other = "sub-02" if args.subject == "sub-01" else "sub-01"
        _prepare(args.data, *next(_files(other)), args.verify_only)
    for name in SHARED:
        _prepare(args.data, name, name, args.verify_only)

    def process(subject):
        for name, source in _files(subject):
            _prepare(args.data, name, source, args.verify_only)
        print(f"{subject} verified", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(process, subjects))
    print(f"ds000114 v1.0.2: {len(subjects)} subjects, {3 * len(subjects)} scans verified")


if __name__ == "__main__":
    main()
