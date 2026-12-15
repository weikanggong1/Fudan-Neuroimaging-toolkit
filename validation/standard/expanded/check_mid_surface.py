"""Audit the provided ds000114 cortical meshes, with no reconstruction or native binaries.

Run as a dedicated CLI process. Only the existing-geometry preparation API is
timed. The corresponding-vertex average is a diagnostic, never an FNIT output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from nibabel.freesurfer.io import read_geometry

from fnit.fmri import surface_reconstruction as adapter
from validation.standard.prepare_data import HASHES, SUBJECTS


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def distances(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("expected finite per-vertex distances")
    return {
        "vertices": values.size,
        "unequal": int(np.count_nonzero(values)),
        "rms_mm": float(np.sqrt(np.mean(values**2))),
        "p95_mm": float(np.percentile(values, 95)),
        "maximum_mm": float(values.max()),
    }


def midpoint_error(white, pial, graymid):
    if (
        white.ndim != 2
        or white.shape[1] != 3
        or white.shape != pial.shape
        or pial.shape != graymid.shape
    ):
        raise ValueError("paired coordinates must have identical [N,3] shapes")
    midpoint = 0.5 * (white.astype(np.float64) + pial.astype(np.float64))
    return np.linalg.norm(midpoint - graymid, axis=1)


@contextmanager
def isolated():
    """Block command discovery, process launches, licence reads and file writes during the API call."""
    attempts = []
    active = True

    def reject(event):
        attempts.append(event)
        raise RuntimeError("unexpected operation during provided geometry reuse: " + event)

    def audit(event, args):
        if not active:
            return
        if event in {
            "subprocess.Popen",
            "os.system",
            "os.exec",
            "os.posix_spawn",
            "os.fork",
            "os.spawn",
            "os.mkdir",
            "os.rename",
            "os.remove",
        }:
            reject(event)
        if event == "open":
            path, _, flags = args
            if flags & (os.O_CREAT | os.O_TRUNC | os.O_WRONLY | os.O_RDWR):
                reject("write")
            if not isinstance(path, int) and Path(os.fsdecode(path)).name.lower() in {
                "license.txt",
                ".license",
                "license",
                "fs_license",
            }:
                reject("licence read")

    # CPython audit hooks cannot be unregistered. Deactivate on every exit,
    # including exceptions. Only this standalone benchmark installs a hook.
    with patch.dict(os.environ, PATH=""):
        for variable in (
            "FS_LICENSE",
            "FREESURFER_HOME",
            "SUBJECTS_DIR",
            "FNIT_RECON_ALL_BIN_DIR",
            "FSLDIR",
            "MRTRIX_HOME",
        ):
            os.environ.pop(variable, None)
        with patch("shutil.which", side_effect=lambda *a, **kw: reject("which")):
            try:
                sys.addaudithook(audit)
                yield attempts
                if attempts:
                    raise RuntimeError(f"blocked operations: {attempts}")
            finally:
                active = False


def score(root, subject):
    anatomical = root / "runs/expanded_1213/surfaces" / subject
    manifest = root / "runs/msmref2301/v2/surface" / subject / "reference.json"
    bound = json.loads(manifest.read_text())["inputs"]
    relative = f"{subject}/ses-test/anat/{subject}_ses-test_T1w.nii.gz"
    source = root / "data/standard_v1" / relative
    if sha(source) != HASHES[relative]:
        raise ValueError(f"{subject}: T1w does not match ds000114")
    for hemi in ("lh", "rh"):
        if not (anatomical / "surf" / f"{hemi}.graymid").is_file():
            raise FileNotFoundError(f"{subject}: missing {hemi}.graymid")
    with isolated() as attempts:
        licence_environment = "FS_LICENSE" in os.environ
        start = perf_counter()
        result = adapter.prepare_surface_reconstruction(
            source,
            Path(os.devnull) / "unused",
            backend="provided",
            recon_all=anatomical,
            device="cpu",
        )
        elapsed = perf_counter() - start
    meta = result.metadata
    if (
        not result.reused
        or result.subject_dir != anatomical.resolve()
        or result.backend != "provided"
        or meta["commands"]
        or meta["status"] != "complete"
    ):
        raise ValueError(f"{subject}: unexpected reconstruction")
    request = meta["request"]
    files = request["provided"]["files"]
    if (
        len(files) != 16
        or request["source_sha256"] != HASHES[relative]
        or sha(source) != HASHES[relative]
    ):
        raise ValueError(f"{subject}: source identity changed or incomplete reconstruction")
    for filename, entry in files.items():
        path = anatomical / filename
        key = path.name.replace(".midthickness", ".graymid")
        if entry["sha256"] != sha(path) or (key != "001.mgz" and entry["sha256"] != bound[key]):
            raise ValueError(f"{subject}: geometry mismatch for {filename}")
    rows, errors = [], []
    for hemi in ("lh", "rh"):
        paths = [anatomical / "surf" / f"{hemi}.{k}" for k in ("white", "pial", "graymid")]
        white, pial, middle = [read_geometry(str(p))[0] for p in paths]
        err = midpoint_error(white, pial, middle)
        errors.append(err)
        rows.append(
            {
                "hemisphere": hemi,
                "graymid_sha256": bound[paths[-1].name],
                "midpoint_error": distances(err),
            }
        )
    return {
        "subject": subject,
        "reuse_seconds": elapsed,
        "checked_files": len(files),
        "command_attempts": len(attempts),
        "licence_environment": licence_environment,
        "reference_sha256": sha(manifest),
        "hemispheres": rows,
    }, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="FNIT benchmark root")
    parser.add_argument("--subject", choices=SUBJECTS, help="one subject, default all ten")
    args = parser.parse_args()
    subjects = [args.subject] if args.subject else SUBJECTS
    records, errors = [], []
    for subject in subjects:
        record, distances_by_side = score(args.root.resolve(), subject)
        records.append(record)
        errors.extend(distances_by_side)
    print(
        json.dumps(
            {
                "scope": "provided anatomy input checks and reuse only, no surface generation",
                "cohort": "OpenNeuro ds000114 v1.0.2 ses-test",
                "count": len(records),
                "hemispheres": len(errors),
                "adapter_sha256": sha(adapter.__file__),
                "driver_sha256": sha(__file__),
                "command_attempts": sum(row["command_attempts"] for row in records),
                "licence_environment": any(row["licence_environment"] for row in records),
                "median_reuse_seconds": float(np.median([x["reuse_seconds"] for x in records])),
                "midpoint_error": distances(np.concatenate(errors)),
                "records": records,
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
