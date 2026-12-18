"""Conservative UIH 3D ASL metadata extraction from single-frame MR images.

Only the known roles from the ASLType integer are interpreted. No arbitrary
deserialization or export of images, UIDs, dates, wall times or free text.
"""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from itertools import islice
import math
import os
from pathlib import Path
import re
import struct


# Binary ASLType describes reconstruction roles, not the labeling method.
_ROLES = {"M0": ("m0scan", 0), "TAG": ("label", 1), "CTRL": ("control", 2),
          "SUB": ("deltam", 3), "CBF": ("cbf", 4)}
_MARKER = re.compile(r"asl_(M0|TAG|CTRL|SUB|CBF)(?:_PLD([0-9]+(?:[.][0-9]+)?))?", re.I)
_OBSERVED = (0x1074, 0x1075, 0x1081, 0x1082, 0x1083, 0x1084, 0x1085, 0x1088)


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _number(x, positive=False):
    try:
        v = float(x)
    except (ValueError, TypeError, OverflowError):
        raise ValueError("Invalid ASL numeric field") from None
    _check(math.isfinite(v) and (not positive or v > 0), "Invalid ASL numeric field")
    return v


def _private(ds, element):
    tag = (0x0065, element)
    return ds[tag].value if tag in ds else None


def _integer(blob, key):
    """Read an exact little-endian int64 scalar, never deserialize objects."""
    name = struct.pack("<Q", len(key)) + key
    pattern = name + struct.pack("<Q", 5) + b"int64" + struct.pack("<QQ", 1, 8)
    _check(isinstance(blob, bytes) and blob.count(name) == 1 and pattern in blob,
           "Missing or ambiguous UIH ASL scalar " + key.decode("ascii"))
    start = blob.index(pattern) + len(pattern)
    _check(start + 8 <= len(blob), "Truncated UIH ASL header")
    return struct.unpack_from("<q", blob, start)[0]


def _candidate(ds):
    if str(ds.get("Manufacturer", "")).upper().strip() != "UIH":
        return False
    return (str(ds.get("SequenceName", "")).lower().strip() == "asl"
            or str(_private(ds, 0x102D)).lower().startswith("asl_")
            or str(ds.get("SeriesDescription", "")).lower().startswith("asl_"))


def parse_asl_slice(ds):
    """Return technical fields from one pydicom Dataset, or None for unrelated images."""
    if not _candidate(ds):
        return None
    _check(ds.get("Modality") == "MR" and ds.get("MRAcquisitionType") == "3D"
           and int(ds.get("NumberOfFrames", 1)) == 1, "Expected single-frame 3D ASL")
    _check(_private(ds, 0x0010) == "Image Private Header", "Unknown image private creator")
    marker = _MARKER.fullmatch(str(_private(ds, 0x102D)))
    _check(marker, "Unknown UIH ASL context or PLD format")
    key = marker[1].upper()
    image_type = ds.get("ImageType", [])
    if isinstance(image_type, str):
        image_type = image_type.split("\\")
    _check(image_type and {str(t).upper() for t in image_type}.intersection(_ROLES) == {key},
           "Inconsistent ASL ImageType and private context")
    role, code = _ROLES[key]
    blob = _private(ds, 0x1073)
    _check(_integer(blob, b"ASLType") == code, "Conflicting ASLType role")
    if ds.get("SamplesPerPixel") == 3 and ds.get("PhotometricInterpretation") == "RGB":
        _check(role == "cbf", "Unexpected color ASL image")
        role = "rgb_cbf"
    else:
        _check(ds.get("SamplesPerPixel") == 1 and ds.get("PhotometricInterpretation") == "MONOCHROME2",
               "Expected monochrome ASL or RGB CBF")
    if "ASLContext" in ds:
        _check(str(ds.ASLContext).upper() == {"label": "LABEL", "control": "CONTROL",
               "m0scan": "M_ZERO_SCAN"}.get(role), "Conflicting DICOM ASL context")
    _check((role == "m0scan") == (marker[2] is None), "Inconsistent M0 or ASL delay")
    pld = None if role == "m0scan" else _number(marker[2]) / 1000
    if pld is not None and "InversionTime" in ds:
        _check(math.isclose(_number(ds.InversionTime) / 1000, pld, abs_tol=1e-6),
               "Private PLD disagrees with InversionTime")
    duration = None
    if role in ("label", "control") and "ASLPulseTrainDuration" in ds:
        duration = _number(ds.ASLPulseTrainDuration, True) / 1000
    # Retain unmapped numbers as technical evidence only. No guessed efficiency,
    # M0 gain, blood T1, background suppression, labeling scheme or CBF units.
    observed = {f"0065,{n:04X}": _number(_private(ds, n)) for n in _OBSERVED
                if _private(ds, n) is not None}
    if duration is not None and "0065,1074" in observed:
        _check(math.isclose(duration, observed["0065,1074"], abs_tol=1e-6),
               "Conflicting ASL labeling duration")
    _check(not any(k in ds for k in ("RealWorldValueMappingSequence", "ModalityLUTSequence",
                                      "MeasurementUnitsCodeSequence", "PixelValueTransformationSequence"))
           and _number(ds.get("RescaleSlope", 1)) == 1 and _number(ds.get("RescaleIntercept", 0)) == 0
           and (0x0061, 0x1112) not in ds and _private(ds, 0x1053) is None,
           "Additional ASL units or rescaling need review")
    direction = _private(ds, 0x1005)
    if direction not in {"A->P", "P->A", "L->R", "R->L", "H->F", "F->H"}:
        direction = None
    tr = _number(ds.get("RepetitionTime"), True) / 1000
    te = _number(ds.get("EchoTime"), True) / 1000
    _check(te < tr and (pld is None or pld + (duration or 0) <= tr), "Inconsistent ASL timing")
    return dict(role=role, uih_asl_type=code, pld_s=pld, labeling_duration_s=duration,
                tr_s=tr, te_s=te,
                field_t=_number(ds.get("MagneticFieldStrength"), True),
                rows=int(ds.Rows), columns=int(ds.Columns),
                instance=int(ds.InstanceNumber), slice_index=_integer(blob, b"Slice.index"),
                slab_index=_integer(blob, b"SliceIndexInSlab"),
                averages=_number(ds.get("NumberOfAverages"), True),
                scanner_direction=direction, private_numeric=observed)


def _seconds(tm):
    t = re.fullmatch(r"([0-9]{2})([0-9]{2})([0-9]{2}(?:[.][0-9]+)?)", str(tm))
    _check(t and int(t[1]) < 24 and int(t[2]) < 60 and float(t[3]) < 60,
           "Missing or invalid ASL acquisition time")
    return 3600 * int(t[1]) + 60 * int(t[2]) + float(t[3])


def _series(rows):
    rows.sort(key=lambda row: row["instance"])
    header = rows[0]
    common = ("role", "series_uid", "series_number", "uih_asl_type", "tr_s", "te_s", "field_t",
              "rows", "columns", "orientation", "spacing", "labeling_duration_s", "scanner_direction",
              "private_numeric")
    _check(all(all(r[key] == header[key] for key in common) for r in rows),
           "Multiple or inconsistent UIH series for the same ASL role")
    positions = {r["position"] for r in rows}
    count = len(positions)
    _check(count > 0 and len(rows) % count == 0, "Incomplete ASL volume")
    _check(all(r["instance"] == i + 1 and r["slice_index"] == i for i, r in enumerate(rows)),
           "Missing or reordered ASL instances")
    grid = tuple(r["position"] for r in rows[:count])
    order = tuple(r["slab_index"] for r in rows[:count])
    _check(set(grid) == positions and sorted(order) == list(range(count)), "Invalid ASL slab")
    blocks = []
    for i in range(0, len(rows), count):
        group = rows[i:i + count]
        _check(tuple(r["position"] for r in group) == grid
               and tuple(r["slab_index"] for r in group) == order
               and len({(r["time"], r["pld_s"], r["averages"]) for r in group}) == 1,
               "Inconsistent ASL volume positions or timing")
        blocks.append((group[0]["time"], 1 + i // count, header["role"], group[0]["pld_s"]))
    details = {k: header[k] for k in common if k not in ("series_uid", "orientation", "spacing")}
    details.update(instances=len(rows), slices=count, volumes=len(blocks),
                   delays_s=[r[-1] for r in blocks if r[-1] is not None],
                   number_of_averages=[r["averages"] for r in rows[::count]])
    return details, blocks, (header["orientation"], header["spacing"], grid, header["rows"], header["columns"])


def _timing(info):
    return dict(RepetitionTimePreparation=info["tr_s"], EchoTime=info["te_s"],
                MagneticFieldStrength=info["field_t"], MRAcquisitionType="3D")


def audit_asl(datasets):
    """Check one study. The input may include non-ASL pydicom datasets.

    Repeated acquisition timestamps in the same role are ordered by instance
    number. Ties between control and label volumes are rejected.
    """
    groups, seen, studies = defaultdict(list), set(), set()
    for ds in datasets:
        row = parse_asl_slice(ds)
        if row is None:
            continue
        sop = ds.get("SOPInstanceUID")
        _check(sop and sop not in seen and ds.get("StudyInstanceUID") and ds.get("SeriesInstanceUID"),
               "Missing or duplicate ASL identifier")
        seen.add(sop)
        studies.add(ds.StudyInstanceUID)
        row.update(series_uid=ds.SeriesInstanceUID, series_number=int(ds.SeriesNumber),
                   position=tuple(map(_number, ds.ImagePositionPatient)),
                   orientation=tuple(map(_number, ds.ImageOrientationPatient)),
                   spacing=tuple(map(_number, ds.PixelSpacing)),
                   time=_seconds(ds.get("AcquisitionTime")) if row["role"] in ("control", "label") else None)
        _check(len(row["position"]) == 3 and len(row["orientation"]) == 6
               and len(row["spacing"]) == 2 and min(row["spacing"]) > 0
               and min(row["rows"], row["columns"]) > 0, "Invalid ASL geometry")
        groups[row["role"]].append(row)
    audit = dict(mode="missing", series={}, asl={}, m0={}, context=[], source_volumes=[],
                 missing=[], calibration_missing=[], cbf_units_confirmed=False, calibrated=False)
    if not groups:
        return audit
    _check(len(studies) == 1, "Mixed ASL studies")
    series, blocks, grids = audit["series"], {}, {}
    for role in sorted(groups):
        series[role], blocks[role], grids[role] = _series(groups[role])
    _check(len({s["field_t"] for s in series.values()}) == 1, "Mixed ASL field strengths")
    _check(len({rows[0]["series_uid"] for rows in groups.values()}) == len(series),
           "ASL roles must come from distinct DICOM series")
    _check(len({s["series_number"] for s in series.values()}) == len(series), "Repeated ASL series number")
    if "m0scan" in series:
        _check(series["m0scan"]["volumes"] == 1, "Multiple ASL M0 volumes")
        audit["m0"] = _timing(series["m0scan"])
    if "control" in series or "label" in series:
        _check("control" in series and "label" in series, "Incomplete ASL control and label series")
        ctrl, tag = series["control"], series["label"]
        _check(grids["control"] == grids["label"] and _timing(ctrl) == _timing(tag)
               and ctrl["labeling_duration_s"] == tag["labeling_duration_s"]
               and ctrl["scanner_direction"] == tag["scanner_direction"]
               and ctrl["private_numeric"] == tag["private_numeric"]
               and ctrl["delays_s"] == tag["delays_s"], "ASL pairs disagree")
        if "m0scan" in series:
            _check(grids["control"] == grids["m0scan"], "ASL and M0 acquisition grids differ")
        for role in ("control", "label"):
            times = [b[0] for b in blocks[role]]
            _check(times == sorted(times), "ASL instance ordering conflicts with acquisition times")
        _check(not {t[0] for t in blocks["control"]}.intersection(t[0] for t in blocks["label"]),
               "Ambiguous ordering of ASL control and label")
        order = sorted(blocks["control"] + blocks["label"])
        meta = _timing(ctrl)
        meta["TotalAcquiredPairs"] = ctrl["volumes"]
        if ctrl["labeling_duration_s"] is not None:
            meta["LabelingDuration"] = ctrl["labeling_duration_s"]
        audit["mode"] = "paired"
    else:
        _check("deltam" in series, "No ASL pairs or subtraction series")
        meta, order = _timing(series["deltam"]), blocks["deltam"]
        audit["mode"] = "scanner"
    if "m0scan" in series:
        meta["M0Type"] = "Separate"
    delays = [v[3] for v in order]
    meta["PostLabelingDelay"] = delays[0] if len(set(delays)) == 1 else delays
    audit["asl"] = meta
    audit["context"] = [v[2] for v in order]
    audit["source_volumes"] = [dict(role=r, source_volume_1based=i, delay_s=p,
                                    block_start_s=None if t is None else round(t - order[0][0], 6))
                               for t, i, r, p in order]
    audit["missing"] = [k for k in ("ArterialSpinLabelingType", "BackgroundSuppression",
                                    "LabelingDuration", "M0Type") if k not in meta]
    audit["calibration_missing"] = audit["missing"] + [
        "EffectiveLabelingEfficiency", "M0RelativeGain", "TissueT1", "BloodT1"]
    if "TotalAcquiredPairs" not in meta:
        # NumberOfAverages in a vendor subtraction is not a measured pair count.
        audit["missing"].append("TotalAcquiredPairs")
    return audit


def bids_metadata(audit):
    """Return only the observed BIDS fields. This is not a complete ASL protocol."""
    return deepcopy(audit["asl"])


def audit_directory(dicom_dir, workers=4):
    """Scan a single visit directory or a sequence of DICOM paths without reading pixels."""
    import pydicom
    from pydicom.errors import InvalidDicomError
    _check(isinstance(workers, int) and 1 <= workers <= 16, "Expected 1 to 16 reader threads")
    if isinstance(dicom_dir, (str, os.PathLike)):
        folder = Path(dicom_dir)
        if not folder.is_dir():
            raise NotADirectoryError(folder)
        paths = iter(p for p in folder.rglob("*") if p.is_file() and not p.is_symlink())
    else:
        paths = iter(dicom_dir)

    def read(path):
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=[
                "Manufacturer", "SequenceName", "SeriesDescription", 0x0065_102D])
        except InvalidDicomError:
            return None
        if _candidate(ds):
            return pydicom.dcmread(path, stop_before_pixels=True)
        return None

    def filtered(pool):
        while True:
            batch = list(islice(paths, workers * 8))
            if not batch:
                break
            for ds in pool.map(read, batch):
                if ds is not None:
                    yield ds

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return audit_asl(filtered(pool))
