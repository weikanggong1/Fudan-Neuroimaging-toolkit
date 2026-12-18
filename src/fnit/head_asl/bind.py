"""Bind UIH timing and volume roles to a converted visit without assuming calibration."""
import argparse
import csv
import json
import os
from pathlib import Path
import tempfile

import nibabel as nb
import numpy as np

from fnit.head_qsm.units import digest, sidecar


def _one(files, name):
    if len(files) != 1:
        raise ValueError("Expected one matching ASL " + name)
    return files[0]


def _agree(left, right):
    if isinstance(left, str) or isinstance(right, str):
        return left == right
    try:
        return np.allclose(left, right, rtol=0, atol=1e-6)
    except (ValueError, TypeError):
        return False


def _bind(audit, extra, session):
    mode = audit.get("mode")
    if mode not in ("paired", "scanner"):
        raise ValueError("Expected an ASL acquisition")
    files = []
    updates = {}
    scan = extra / "scanner"
    series = audit["series"]

    def check(image, meta, role=None):
        obj = nb.load(image)
        json_path = sidecar(image)
        original = json.loads(json_path.read_text(encoding="utf-8-sig"))
        if not isinstance(original, dict):
            raise ValueError("Invalid ASL metadata")
        if role:
            seq = series[role]
            if str(original.get("SeriesNumber", "")) != str(seq["series_number"]):
                raise ValueError("ASL series number mismatch for " + role)
            if (len(obj.shape) not in (3, 4) or obj.shape[2] != seq["slices"]
                    or (obj.shape[3] if obj.ndim == 4 else 1) != seq["volumes"]):
                raise ValueError("ASL volume count or slice count mismatch for " + role)
        for key, value in meta.items():
            if key in original and not _agree(original[key], value):
                raise ValueError("ASL metadata conflict in " + image.name + " for " + key)
        if "RepetitionTime" in original and "RepetitionTimePreparation" in meta:
            if not _agree(original["RepetitionTime"], meta["RepetitionTimePreparation"]):
                raise ValueError("Inconsistent ASL repetition time")
        files.append(image)
        updated = {**meta, **original}
        if original != updated:
            updates[json_path] = updated
        return obj

    if mode == "paired":
        roots = [extra / "perf_pending"]
        if session is not None:
            roots.append(Path(session) / "perf")
        image = _one([p for root in roots for p in root.glob("*_asl.nii.gz")], "time series")
        prefix = image.name.removesuffix("asl.nii.gz")
        context = image.with_name(prefix + "aslcontext.tsv")
        with context.open(encoding="utf-8-sig", newline="") as stream:
            records = [r["volume_type"] for r in csv.DictReader(stream, delimiter="\t")]
        if records != audit["context"]:
            raise ValueError("DICOM roles do not match aslcontext.tsv")
        files.append(context)
        asl = check(image, audit["asl"])
        if (asl.ndim != 4 or asl.shape[3] != len(records)
                or any(asl.shape[2] != series[k]["slices"] for k in ("label", "control"))):
            raise ValueError("Inconsistent ASL series grid")
        m0 = check(image.with_name(prefix + "m0scan.nii.gz"), audit["m0"], "m0scan")
        if m0.shape[:3] != asl.shape[:3] or not np.allclose(m0.affine, asl.affine, atol=.001, rtol=0):
            raise ValueError("Inconsistent ASL M0 grid")
    else:
        check(_one(list(scan.glob("*_ASLM0.nii.gz")), "M0"), audit["m0"], "m0scan")
        check(_one(list(scan.glob("*_ASLsubtraction.nii.gz")), "subtraction"), audit["asl"], "deltam")
    for kind, end in [("cbf", "ASLcbf"), ("deltam", "ASLsub")]:
        if kind == "deltam" and mode == "scanner":
            continue
        candidates = list(scan.glob("*_" + end + ".nii.gz"))
        if kind == "deltam":
            candidates.extend(scan.glob("*_ASLsubtraction.nii.gz"))
        if candidates:
            if kind not in series:
                raise ValueError("Missing DICOM counterpart for " + kind)
            check(_one(candidates, kind), {}, kind)
    if len({p.name for p in files}) != len(files):
        raise ValueError("Ambiguous ASL file names")
    return {p.name: digest(p) for p in files}, updates


def _write(target, content):
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=target.parent, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(content, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    try:
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def bind_asl(audit, extra, session=None, *, check_only=False):
    """Annotate matching ASL/M0 sidecars and record the DICOM evidence with image hashes."""
    extra = Path(extra)
    path = extra / "asl_dicom.json"
    if audit["mode"] == "missing":
        if path.exists() or any((extra / "perf_pending").glob("*_asl.nii.gz")) or any(
                (extra / "scanner").glob("*_ASL*.nii.gz")) or (
                session is not None and any((Path(session) / "perf").glob("*_asl.nii.gz"))):
            raise ValueError("Existing ASL inputs without matching DICOM")
        return audit
    hashes, updates = _bind(audit, extra, session)
    if "images_sha256" in audit and audit["images_sha256"] != hashes:
        raise ValueError("ASL images changed during verification")
    report = {**audit, "images_sha256": hashes}
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != report:
        raise ValueError("Existing ASL audit conflicts with the new input")
    if not check_only:
        if path.is_symlink() or any(p.is_symlink() for p in updates):
            raise ValueError("Cannot replace linked ASL sidecars")
        for side, data in updates.items():
            _write(side, data)
        if not path.exists():
            _write(path, report)
    return report


def verify_audit(extra, session=None):
    """Recheck an optional bound audit. Unbound legacy visits have no new evidence."""
    if extra is None:
        return None
    extra = Path(extra)
    path = extra / "asl_dicom.json"
    if not path.is_file():
        return None
    audit = json.loads(path.read_text(encoding="utf-8"))
    hashes, changes = _bind(audit, extra, session)
    if changes or audit.get("images_sha256") != hashes:
        raise ValueError("ASL audit no longer matches the visit")
    return audit


def main():
    from . import audit_directory
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dicom-dir", required=True, type=Path)
    parser.add_argument("--extra", required=True, type=Path)
    parser.add_argument("--session-dir", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    report = bind_asl(audit_directory(args.dicom_dir, workers=args.workers), args.extra,
                      args.session_dir, check_only=args.check_only)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
