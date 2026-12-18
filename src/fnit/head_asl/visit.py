"""DICOM-to-BIDS post-conversion hook for a single HEAD visit."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re

from fnit.head_qsm import convert_uih_qsm
from . import audit_asl
from .bind import bind_asl
from .pixels import verify_pixels


def annotate_visit(dicom_dir, bids, subject, session="01", *, supplemental=None,
                   series_number=None, check_only=False, workers=4):
    """Inspect a visit directory or inventory. Only annotate after cross-checking both modalities."""
    import pydicom
    from pydicom.errors import InvalidDicomError

    if not isinstance(workers, int) or not 1 <= workers <= 16:
        raise ValueError("Use 1 through 16 header reader threads")
    root = Path(bids).resolve(strict=True)
    sub = "sub-" + str(subject).removeprefix("sub-")
    ses = "ses-" + str(session).removeprefix("ses-")
    if not re.fullmatch(r"sub-[a-zA-Z0-9]+", sub) or not re.fullmatch(r"ses-[a-zA-Z0-9]+", ses):
        raise ValueError("Invalid visit labels")
    raw = root / sub / ses
    if not raw.is_dir():
        raise ValueError("Run the initial DICOM conversion and BIDS grouping first")
    parent = Path(supplemental).resolve() if supplemental else root.parent / "supplemental"
    extra = parent / sub / ses
    if root in extra.resolve().parents or parent not in extra.resolve().parents:
        raise ValueError("Keep supplemental data outside raw BIDS")

    def header(path):
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=[
                "ImageType", "ProtocolName", "SeriesDescription", "Manufacturer", "SequenceName", 0x0065_102D])
        except InvalidDicomError:
            return None
        kinds = {str(v).upper() for v in ds.get("ImageType", [])}
        if "QSM" in kinds:
            return "qsm"
        if str(ds.get("SequenceName", "")).lower() == "asl" or str(getattr(ds.get(0x0065_102D), "value", "")).lower().startswith("asl_"):
            return "asl"
        if kinds.intersection({"M0", "CTRL", "TAG", "SUB", "CBF"}) or any(
                "ASL" in str(ds.get(k, "")).upper() for k in ("ProtocolName", "SeriesDescription")):
            return "asl"
        return None

    if isinstance(dicom_dir, (str, Path)):
        paths = sorted(p for p in Path(dicom_dir).rglob("*") if p.is_file())
    else:
        paths = [Path(p) for p in dicom_dir]
    if not paths:
        raise ValueError("Empty DICOM inventory")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        groups = list(pool.map(header, paths))
    qsm = [p for p, group in zip(paths, groups) if group == "qsm"]
    asl = [p for p, group in zip(paths, groups) if group == "asl"]
    audit = audit_asl(pydicom.dcmread(p, stop_before_pixels=True) for p in asl)
    verified = bind_asl(audit, extra, raw, check_only=True)
    verify_pixels(asl, verified, extra, raw)
    if qsm:
        result = convert_uih_qsm(qsm, root, sub, ses, supplemental=parent,
                                 series_number=series_number, check_only=check_only)
    else:
        if series_number is not None or any((extra / "scanner").glob("*_QSM.*")):
            raise ValueError("Missing source QSM series")
        result = {"status": "missing"}
    evidence = bind_asl(verified, extra, raw, check_only=check_only)
    return {"qsm": result, "asl": evidence}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dicom-dir", type=Path, required=True)
    parser.add_argument("--bids", type=Path, required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--session", default="01")
    parser.add_argument("--supplemental", type=Path)
    parser.add_argument("--series-number", type=int, help="Select one QSM series by its number")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--check-only", action="store_true")
    report = annotate_visit(**vars(parser.parse_args()))
    print("QSM", report["qsm"].get("Units", "missing"), "ASL", report["asl"]["mode"])


if __name__ == "__main__":
    main()
