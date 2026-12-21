"""Validate United Imaging (UIH) private fields on a converted HEAD visit.

The scanner, volume order and voxel grid must agree with the proposed sidecar.
Source data stay read-only. No private data blocks or absolute times are emitted.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import math
from pathlib import Path
import re
import shutil
import tempfile
from time import perf_counter
import warnings

import nibabel as nb
import numpy as np
import pydicom
from pydicom.errors import InvalidDicomError
from pydicom.filereader import read_partial


_VENDOR = {"UIH", "UNITED IMAGING", "UNITED IMAGING HEALTHCARE"}
_CORE = ("SeriesNumber", "SeriesInstanceUID", "StudyInstanceUID", "SOPInstanceUID",
         "ImageType", "Manufacturer", "Modality", "InstanceNumber", "EchoTime")
_INDEX_TAGS = [pydicom.datadict.tag_for_keyword(k) for k in _CORE]
# Do not copy identifying DICOM metadata from a staging JSON. This does not
# anonymize the source NIfTI, user-provided labels or other protocol fields.
_SENSITIVE = {
    "AcquisitionDate", "AcquisitionTime", "AcquisitionDateTime", "StudyDate",
    "SeriesDate", "StudyTime", "SeriesTime", "StationName", "StudyDescription",
    "ProcedureStepDescription", "InstitutionName", "InstitutionAddress",
    "InstitutionalDepartmentName", "DeviceSerialNumber", "ReferringPhysicianName",
    "OperatorsName", "AccessionNumber", "StudyID", "PatientName", "PatientID",
    "PatientSex", "PatientAge", "PatientBirthDate", "PatientWeight", "PatientSize",
    "AcquisitionDateTimeDICOM", "PatientAddress", "PatientComments",
}


class _Pending(Exception):
    """Insufficient evidence. Do not infer or merge unverified fields."""


def _require(condition, reason):
    if not condition:
        raise _Pending(reason)


def _single(values, reason):
    values = set(values)
    _require(len(values) == 1 and None not in values, reason)
    return next(iter(values))


def _tag(ds, tag, default=None):
    return ds[tag].value if tag in ds else default


def _types(value):
    if isinstance(value, str):
        value = value.split("\\")
    return tuple(str(k).strip().upper() for k in value or ())


def _vendor(value):
    return str(value).strip().upper() in _VENDOR


_PHASE_ROLES = {"P": "phase", "LOCALP": "LocalPhase", "DELTAP": "DeltaP"}


def _phase(files, ni, image, entry, meta, dest):
    """Verify a classic UIH GRE phase echo and scale only a fresh destination."""
    from .dicom import _series as route
    from fnit.head_qsm.units import digest

    role = entry["kind"]
    _require(ni.ndim == 3 and len(files) == ni.shape[2], "Incomplete UIH phase echo")
    if "ImageSHA256" in meta and meta["ImageSHA256"] != digest(image):
        raise ValueError("Phase image and sidecar hashes differ")
    planes = [pydicom.dcmread(path) for path in files]
    storage = []
    for d in planes:
        _require(_tag(d, 0x00650010) == "Image Private Header", "Unknown UIH phase creator")
        _require(route(dict(ProtocolName=d.ProtocolName, SeriesDescription=d.SeriesDescription))
                 == _PHASE_ROLES[role] and _types(d.ImageType)[2] == role,
                 "Unknown UIH phase acquisition")
        _require((d.Columns, d.Rows) == ni.shape[:2] and d.PixelRepresentation == 1
                 and d.BitsAllocated == d.BitsStored == 16 and d.SamplesPerPixel == 1
                 and d.PhotometricInterpretation == "MONOCHROME2"
                 and int(d.get("NumberOfFrames", 1)) == 1, "Unsupported UIH phase storage")
        _require(float(d.get("RescaleSlope", 1)) == 1 and float(d.get("RescaleIntercept", 0)) == 0
                 and "RealWorldValueMappingSequence" not in d and "ModalityLUTSequence" not in d,
                 "Unsupported DICOM phase rescale")
        value = _tag(d, 0x00651053)
        _require(value is not None and np.shape(value) == (3,), "Missing UIH phase scale")
        storage.append(tuple(map(float, value)))
    scale, offset, digits = _single(storage, "Inconsistent UIH phase storage within an echo")
    _require(math.isclose(scale, math.pi / 1800, rel_tol=1e-6) and offset == 0 and digits == 4,
             "Unverified UIH phase scale")
    _single(((tuple(d.ImageOrientationPatient), tuple(d.PixelSpacing)) for d in planes),
            "Mixed UIH phase geometry")
    signs, layers = _layout(planes[0], ni, [d.ImagePositionPatient for d in planes])
    raw = np.empty(ni.shape, np.int16)
    for d, layer in zip(planes, layers):
        raw[:, :, layer] = d.pixel_array.T[::signs[0], ::signs[1]]
    if raw.min() < -1800 or raw.max() > 1800:
        raise ValueError("Phase pixels exceed the verified signed range")
    # Compare scaled proxy values to both representations. A converter may
    # already have applied the private slope via NIfTI scl_slope.
    data = np.asanyarray(ni.dataobj)
    rad = raw.astype(np.float32) * np.float32(scale)
    unit = meta.get("Units", "arbitrary")
    if unit not in ("arbitrary", "rad") or ("units" in meta and meta["units"] != unit):
        raise ValueError("Conflicting phase units")
    if np.array_equal(data, raw) and unit != "rad":
        convert = True
    elif np.allclose(data, rad, rtol=1e-6, atol=1e-7):
        convert = False
    else:
        raise ValueError("Phase voxels or units differ from UIH DICOM")
    fields = dict(Units="rad", UnitsConfirmed=True, VerifiedVoxelCount=int(raw.size),
                  DICOMSliceCount=len(files), UnitSource="UIH DICOM (0065,1053)",
                  UIHPhase=dict(Type=role, StoredToRad=scale, Intercept=offset, Digits=int(digits)))
    if "units" in meta:
        fields["units"] = "rad"
    result = _merge(meta, fields, entry, replace=("Units", "units"))
    entry.update(voxels_checked=int(raw.size), echo_s=meta["EchoTime"], units="rad",
                 source=["0065,1053", "0018,0081", "0020,0032/0037"],
                 stored_to_rad=scale, convert_on_write=convert)
    if dest is not None and convert:
        dest.parent.mkdir(parents=True, exist_ok=True)
        out = nb.Nifti1Image(rad, ni.affine, ni.header.copy())
        out.set_data_dtype(np.float32)
        out.header.set_slope_inter(1., 0.)
        out.header["cal_min"], out.header["cal_max"] = 0., 0.
        nb.save(out, dest)
    result["ImageSHA256"] = digest(dest if dest is not None and convert else image)
    return result

def _classify(kinds):
    if "QSM" in kinds:
        return "QSM"
    if "VFRAME" in kinds:
        return "EPI"
    if "CTRL" in kinds or "TAG" in kinds:
        return "ASL"
    if "SUB" in kinds or "CBF" in kinds:
        return "perfusion-derived"
    if len(kinds) >= 3 and kinds[2] in _PHASE_ROLES:
        return kinds[2]
    return None


def _header(path):
    try:
        # Every index field belongs to groups 0008, 0018 or 0020. Skip the large
        # private payloads. A selected series is then read in full for validation.
        with path.open("rb") as stream:
            d = read_partial(stream, stop_when=lambda tag, vr, size: tag.group > 0x0020,
                             specific_tags=_INDEX_TAGS)
    except InvalidDicomError:
        return None
    if d.get("Modality") != "MR" or not _vendor(d.get("Manufacturer")):
        return None
    kind = _classify(_types(d.get("ImageType")))
    return (str(d.get("StudyInstanceUID", "")), int(d.get("SeriesNumber") or 0),
            str(d.get("SeriesInstanceUID", "")), str(d.get("SOPInstanceUID", "")),
            int(d.get("InstanceNumber") or 0), kind, path, d.get("EchoTime"))


def _index(folder, workers):
    grouped = defaultdict(list)
    studies, count = set(), 0
    paths = [p for p in folder.rglob("*") if p.is_file()]
    def scan():
        if workers == 1:
            yield from map(_header, paths)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                yield from pool.map(_header, paths)
    for record in scan():
        if record is None:
            continue
        study, n, uid, sop, instance, kind, path, *timing = record
        count += 1
        studies.add(study)
        grouped[n].append((instance, uid, sop, kind, *timing, path))
    if len(studies) > 1 or "" in studies:
        raise ValueError("Use one UIH MR study with a valid StudyInstanceUID")
    for rows in grouped.values():
        rows.sort(key=lambda item: item[0])
    return grouped, count


def _series(rows):
    uid = _single((r[1] for r in rows), "SeriesNumber ambiguous across SeriesInstanceUIDs")
    kind = _single((r[3] for r in rows), "Mixed or unsupported ImageType")
    _require(uid and all(r[2] for r in rows) and len({r[2] for r in rows}) == len(rows),
             "Missing or repeated DICOM identifiers")
    _require(len(set(r[0] for r in rows)) == len(rows), "Repeated InstanceNumber")
    return uid, kind, [r[-1] for r in rows]


def _seconds(value):
    """DICOM TM to seconds since midnight, including sub-second precision."""
    s = str(value)
    if not re.fullmatch(r"\d{6}(?:\.\d{1,6})?", s):
        raise _Pending("Incomplete slice clock")
    h, m, sec = int(s[:2]), int(s[2:4]), float(s[4:])
    _require(h < 24 and m < 60 and sec < 60, "Invalid slice clock")
    return h * 3600 + m * 60 + sec


def _relative(times):
    times = np.asarray(times, float)
    offset = (times - times[0] + 43200) % 86400 - 43200
    return np.round(offset - np.min(offset), 6)


def _layout(d, ni, positions):
    """Map classic UIH or mosaic planes to a non-resampled NIfTI grid."""
    _require(ni.ndim in (3, 4) and np.isfinite(ni.affine).all(), "Invalid target grid")
    orientation = np.asarray(d.ImageOrientationPatient, float).reshape(2, 3)
    spacing = np.asarray(d.PixelSpacing, float)[::-1]
    inverse = np.linalg.inv(ni.affine)
    transform = inverse[:3, :3] * [-1, -1, 1]
    axes = (orientation * spacing[:, None]) @ transform.T
    coords = np.asarray(positions, float) @ transform.T + inverse[:3, 3]
    signs = np.sign(np.diag(axes[:, :2]))
    _require(np.allclose(axes, np.diag(signs) @ np.eye(2, 3), atol=.002, rtol=0)
             and np.all(abs(signs) == 1), "Unsupported voxel permutation or resampling")
    origin = np.where(signs > 0, 0, np.array(ni.shape[:2]) - 1)
    _require(np.allclose(coords[:, :2], origin, atol=.005, rtol=0)
             and np.allclose(coords[:, 2], np.rint(coords[:, 2]), atol=.005, rtol=0),
             "Non-coincident slice positions")
    layers = np.rint(coords[:, 2]).astype(int)
    _require(np.array_equal(np.sort(layers), np.arange(ni.shape[2])), "Missing or duplicate slices")
    return tuple(signs.astype(int)), layers


def _merge(meta, fields, entry, replace=()):
    """Validate *all* fields before writing, without silent partial updates."""
    added, verified, corrected = [], [], []
    merged = dict(meta)
    for key, value in fields.items():
        if key not in meta:
            merged[key] = value
            added.append(key)
            continue
        old = meta[key]
        same = old == value
        if not same and isinstance(value, (float, int, list)):
            try:
                same = (np.shape(old) == np.shape(value) and
                        np.allclose(np.asarray(old, float), value, rtol=1e-5,
                                    atol=.016 if key == "SliceTiming" else 1e-8))
            except (TypeError, ValueError):
                same = False
        if same:
            verified.append(key)
        elif key in replace:
            merged[key] = value
            corrected.append(key)
        else:
            raise ValueError("Conflicting sidecar field " + key)
    entry.update(added=added, verified=verified, corrected=corrected)
    return merged


def _readout(d, ni, signs):
    """UIH EPI bandwidth uses the acquisition matrix, not the recon grid."""
    _require(_tag(d, 0x00190010) == "EPI Private Header", "Unrecognized EPI creator")
    phase = {"ROW": 0, "COL": 1}.get(str(d.get("InPlanePhaseEncodingDirection")))
    flip = str(_tag(d, 0x00651058))
    _require(phase is not None and flip in {"0", "1"}, "Unknown EPI axis or polarity")
    band = float(_tag(d, 0x00191028) or 0)
    acquired = int(d.AcquisitionMatrix[phase + 2])
    recon = int(ni.shape[phase])
    _require(math.isfinite(band) and band > 0 and acquired > 1 and recon > 1,
             "Invalid acquired matrix or bandwidth")
    spacing = 1 / (band * acquired)
    if "EffectiveEchoTime" in d:
        _require(math.isclose(spacing, float(d.EffectiveEchoTime) / 1000, rel_tol=1e-5),
                 "EPI bandwidth and alternate timing disagree")
    sign = signs[phase] * (-1 if flip == "1" else 1)
    return dict(PhaseEncodingDirection="ij"[phase] + ("-" if sign < 0 else ""),
                AcquisitionMatrixPE=acquired, ReconMatrixPE=recon,
                BandwidthPerPixelPhaseEncode=band, EffectiveEchoSpacing=round(spacing, 12),
                TotalReadoutTime=round((recon - 1) * spacing, 12))

def _epi(files, ni, image, entry, meta):
    _require(ni.ndim in (3, 4) and len(files) == (ni.shape[3] if ni.ndim == 4 else 1),
             "DICOM and NIfTI volume counts differ")
    nx, ny, nz = ni.shape[:3]
    grid = np.asanyarray(ni.dataobj)
    parameters, bvalues, timing, accelerations = [], [], [], []
    state = Counter()
    for index, path in enumerate(files):
        d = pydicom.dcmread(path)
        _require(_tag(d, 0x00650010) == "Image Private Header", "Unknown UIH private creator")
        frames = _tag(d, 0x00651051) or []
        _require(int(_tag(d, 0x00651050) or 0) == len(frames) == nz, "Invalid VFrame slice count")
        signs, layers = _layout(d, ni, [v.ImagePositionPatient for v in frames])
        _require(d.Columns % nx == 0 and d.Rows % ny == 0 and
                 d.Rows * d.Columns >= nx * ny * nz, "Unsupported mosaic tiling")
        tiles = d.pixel_array.reshape(d.Rows // ny, ny, d.Columns // nx, nx)
        mosaic = tiles.transpose(0, 2, 3, 1).reshape(-1, nx, ny)[:nz, ::signs[0], ::signs[1]]
        target = grid[..., index] if ni.ndim == 4 else grid
        if not np.array_equal(mosaic, target.transpose(2, 0, 1)[layers]):
            raise ValueError("EPI voxel values or volume order differ from DICOM")
        fields = _readout(d, ni, signs)
        tr = float(d.RepetitionTime) / 1000
        fields["RepetitionTime"] = tr
        parameters.append(fields)
        t = np.empty(nz)
        t[layers] = _relative([_seconds(v.AcquisitionTime) for v in frames])
        _require(max(t) < tr and max(t) > 0, "Slice clocks incompatible with TR")
        timing.append(t)
        accelerations.append(str(_tag(d, 0x0065100D, "")).strip())
        bvalues.append(_tag(d, 0x00651009))
        flags = {str(_tag(v, 0x0065100C, "")).strip().lower() for v in frames}
        if len(flags) == 1 and flags <= {"rest", "active"}:
            state[flags.pop()] += 1
    fields = parameters[0]
    _require(all(p == fields for p in parameters), "Mixed EPI acquisition parameters")
    direction = meta.get("SliceEncodingDirection", "k")
    _require(direction in ("k", "k-"), "Unsupported slice direction")
    delta = float(np.ptp(timing, axis=0).max())
    if delta <= .00201:
        t = np.round(np.median(timing, axis=0), 6)
        fields["SliceTiming"] = t[::-1 if direction == "k-" else 1].tolist()
        if "SliceTiming" in meta and np.shape(meta["SliceTiming"]) == t.shape:
            err = np.asarray(meta["SliceTiming"], float) - fields["SliceTiming"]
            entry["max_slice_timing_difference_s"] = round(float(abs(err).max()), 7)
    else:
        entry.setdefault("pending", []).append("Variable slice timing across volumes")
    entry["max_slice_time_spread_s"] = round(delta, 7)
    acc = _single(accelerations, "Mixed accelerations")
    factor = re.fullmatch(r"F(\*MB)?:\s*(\d+(?:\.\d+)?)(?:\*(\d+))?S", acc)
    if factor and bool(factor[1]) == bool(factor[3]) and float(factor[2]) >= 1:
        fields["ParallelReductionFactorInPlane"] = float(factor[2])
        if factor[3]:
            mb = int(factor[3])
            if all(set(Counter(t).values()) == {mb} for t in timing):
                fields["MultibandAccelerationFactor"] = mb
            else:
                entry.setdefault("pending", []).append("Multiband groups differ from timing")
    if any(x is not None for x in bvalues):
        _require(all(x is not None and np.isfinite(float(x)) and float(x) >= 0 for x in bvalues),
                 "Incomplete private b values")
        b = np.asarray(bvalues, float)
        bfile = image.with_suffix("").with_suffix(".bval") if image.name.endswith(".nii.gz") else image.with_suffix(".bval")
        entry["b_values"] = dict(Counter(str(round(x, 3)) for x in b))
        if bfile.is_file():
            seen = np.loadtxt(bfile, ndmin=1).ravel()
            if seen.shape != b.shape or not np.allclose(seen, b, rtol=0, atol=.51):
                raise ValueError("B-values or gradient volume order differ from UIH (0065,1009)")
            entry["b_values_checked"] = len(seen)
    if state:
        entry["scanner_state_counts"] = dict(state)
        entry["scanner_state_source"] = "0065,1051/0065,100C"
    entry.update(voxels_checked=int(grid.size), volumes=len(files),
                 phase=fields["PhaseEncodingDirection"], readout_s=fields["TotalReadoutTime"],
                 source=["0065,1050/1051", "0065,1058", "0019,1028", "0018,1310/1312",
                         "0020,0032/0037", "0065,100D"])
    return _merge(meta, fields, entry)


def _asl(files, ni):
    """Return volumes in original instance order. Never expose an absolute clock."""
    nx, ny, nz = ni.shape[:3]
    _require(ni.ndim == 4 and len(files) % nz == 0, "Incomplete ASL series")
    volumes = []
    for start in range(0, len(files), nz):
        planes = [pydicom.dcmread(p) for p in files[start:start + nz]]
        attrs = []
        for d in planes:
            _require(_tag(d, 0x00650010) == "Image Private Header", "Unknown UIH private creator")
            name = str(_tag(d, 0x0065102D, ""))
            model = re.fullmatch(r"(?:.*_)?(Ctrl|Tag)_PLD(\d+(?:\.\d+)?)", name, flags=re.I)
            _require(model is not None, "Missing UIH ASL control/tag or explicit PLD")
            kind = model[1].upper()
            _require(kind in _types(d.ImageType) and float(model[2]) == float(d.InversionTime),
                     "ASL role or PLD inconsistent with public DICOM fields")
            duration = float(d.ASLPulseTrainDuration) / 1000
            delay = float(model[2]) / 1000
            tr = float(d.RepetitionTime) / 1000
            _require(delay >= 0 and duration > 0 and delay + duration < tr, "Invalid ASL timing")
            clock = str(d.AcquisitionDateTime)
            _require(re.fullmatch(r"\d{14}(?:\.\d{1,6})?", clock), "Incomplete ASL clock")
            days = datetime.strptime(clock[:8], "%Y%m%d").toordinal()
            stamp = days * 86_400_000_000 + round(_seconds(clock[8:]) * 1_000_000)
            attrs.append(("control" if kind == "CTRL" else "label", delay, duration, tr,
                          stamp, tuple(d.ImageOrientationPatient), tuple(d.PixelSpacing)))
        role, delay, duration, tr, stamp, _, _ = _single(attrs, "Mixed ASL volume metadata")
        signs, layers = _layout(planes[0], ni, [d.ImagePositionPatient for d in planes])
        data = np.empty((nx, ny, nz), dtype=planes[0].pixel_array.dtype)
        for d, k in zip(planes, layers):
            _require((d.Columns, d.Rows) == (nx, ny), "ASL dimensions differ")
            data[:, :, k] = d.pixel_array.T[::signs[0], ::signs[1]]
        volumes.append((stamp, role, delay, duration, tr, data))
    return volumes


def _perfusion(grouped, selected, ni, image, entry, meta, cache):
    series = sorted(n for n, rows in grouped.items() if any(r[3] == "ASL" for r in rows))
    _require(len(series) == 2, "Need one unambiguous ASL control/label pair")
    grid_id = (tuple(series), ni.shape[:3], ni.affine.tobytes())
    if grid_id not in cache:
        cache[grid_id] = {n: _asl(_series(grouped[n])[2], ni) for n in series}
    volumes = cache[grid_id]
    roles = [_single((v[1] for v in s), "Mixed ASL role") for s in volumes.values()]
    _require(set(roles) == {"control", "label"}, "No distinct control and label series")
    full = sorted(sum(volumes.values(), []), key=lambda v: v[0])
    _require(full[-1][0] - full[0][0] < 86_400_000_000, "ASL series separated by a day or more")
    _require(all(a[0] != b[0] or (a[1], a[2]) == (b[1], b[2]) for a, b in zip(full, full[1:])),
             "Tied ASL timestamps across roles or delays")
    _require(Counter(v[2] for v in full if v[1] == "control") ==
             Counter(v[2] for v in full if v[1] == "label"), "Different control and label delays")
    fields = dict(LabelingDuration=_single((v[3] for v in full), "Mixed ASL label duration"),
                  RepetitionTimePreparation=_single((v[4] for v in full), "Mixed ASL TR"))
    replace = ()
    if selected is not None:
        _require(selected in volumes, "ASL SeriesNumber mismatch")
        source = volumes[selected]
        fields.update(UIHASLContext=source[0][1],
                      UIHASLVolumeOnsets=[(v[0] - full[0][0]) / 1_000_000 for v in source])
        # Affected dcm2niix versions copy ASLPulseTrainDuration as a single
        # PostLabelingDelay. Correct only this documented-in-report collision.
        if (meta.get("PostLabelingDelay") == fields["LabelingDuration"]
                and str(meta.get("ConversionSoftware", "")).lower() == "dcm2niix"):
            replace = ("PostLabelingDelay",)
    else:
        source = full
        context = image.with_name(image.name.split("_asl.nii")[0] + "_aslcontext.tsv")
        _require(context.is_file(), "Missing ASL context")
        if context.read_text(encoding="utf-8-sig").splitlines() != ["volume_type"] + [v[1] for v in full]:
            raise ValueError("ASL context differs from UIH acquisition order")
        fields["TotalAcquiredPairs"] = len(full) // 2
    fields["PostLabelingDelay"] = [v[2] for v in source]
    _require(ni.ndim == 4 and ni.shape[3] == len(source), "ASL number of volumes differs")
    grid = np.asanyarray(ni.dataobj)
    if not all(np.array_equal(v[5], grid[..., i]) for i, v in enumerate(source)):
        raise ValueError("ASL voxel values or volume order differ from DICOM")
    entry.update(voxels_checked=int(grid.size), volumes=len(source),
                 delays_s=sorted(set(fields["PostLabelingDelay"])),
                 source=["0065,102D", "0018,0082/9258/0080", "0008,0008/002A", "0020,0013"],
                 pending=[k for k in ("ArterialSpinLabelingType", "BackgroundSuppression") if k not in meta])
    return _merge(meta, fields, entry, replace)

def _patch(grouped, image, meta, report, flat, cache, dest=None):
    """Quarantine unsupported timing in flat, uncurated converter sidecars."""
    if not _vendor(meta.get("Manufacturer")):
        return meta
    previous = len(report)
    out = _decode(grouped, image, meta, report, flat, cache, dest)
    sequence = str(meta.get("SequenceName", "")).lower()
    scanning = re.split(r"[/\\]", str(meta.get("ScanningSequence", "")).upper())
    if len(report) == previous:
        if not (sequence.startswith(("epi", "asl")) or "EP" in scanning or
                image.name.endswith(("_sbref.nii", "_sbref.nii.gz"))):
            return out
        n = meta.get("SeriesNumber")
        report.append(dict(series=n if type(n) is int else None,
                           kind="ASL-other" if sequence.startswith("asl") else "EPI-other",
                           status="pending", reason="No supported VFrame readout evidence"))
    entry = report[-1]
    if entry["kind"] == "QSM" or entry["kind"] in _PHASE_ROLES:
        return out
    unresolved = set()
    if entry["kind"] != "EPI" or entry["status"] != "verified":
        unresolved.update(("TotalReadoutTime", "EffectiveEchoSpacing"))
    if entry["kind"] == "EPI" and entry["status"] != "verified":
        unresolved.update(("PhaseEncodingDirection", "SliceTiming"))
    if entry["kind"] == "ASL" and entry["status"] != "verified":
        unresolved.update(("PostLabelingDelay", "LabelingDuration", "RepetitionTimePreparation"))
    if unresolved:
        entry["pending"] = sorted(set(entry.get("pending", [])) | unresolved)
        # Curated BIDS may contain independent measurements. Do not discard them.
        if flat:
            entry["withheld"] = sorted(unresolved.intersection(out))
            out = {k: v for k, v in out.items() if k not in unresolved}
    return out


def _decode(grouped, image, meta, report, flat, cache, dest=None):
    if not _vendor(meta.get("Manufacturer")):
        return meta
    n = meta.get("SeriesNumber")
    wanted = _classify(_types(meta.get("ImageType")))
    if wanted in _PHASE_ROLES:
        from .dicom import _series as route
        if route(meta) != _PHASE_ROLES[wanted]:
            return meta
    combined = (not flat and n is None and image.name.endswith(("_asl.nii", "_asl.nii.gz")))
    if not wanted and not combined:
        return meta
    entry = dict(series=n if type(n) is int else None, kind=wanted or "ASL")
    report.append(entry)
    start = perf_counter()
    try:
        if combined:
            entry["series"] = sorted(k for k, rows in grouped.items() if rows[0][3] == "ASL")
        else:
            _require(type(n) is int and n in grouped, "No matching series number")
            rows = grouped[n]
            if wanted in _PHASE_ROLES:
                _single((row[1] for row in rows), "Ambiguous phase series")
                _require(all(row[3] == wanted and row[4] is not None for row in rows),
                         "Missing phase role or echo time")
                te = float(meta["EchoTime"])
                _require(np.isfinite(te) and 0 < te < 1, "Invalid phase echo time")
                rows = [row for row in rows if abs(float(row[4]) / 1000 - te) <= 1.e-7]
                _require(rows, "No matching phase echo")
            uid, kind, files = _series(rows)
            _require(kind == wanted, "DICOM and sidecar ImageType differ")
            if "SeriesInstanceUID" in meta and str(meta["SeriesInstanceUID"]) != uid:
                raise ValueError("SeriesInstanceUID mismatch")
        ni = nb.load(image)
        if wanted == "QSM":
            # The shared implementation checks both stored ppb tags, creators,
            # scaling, pixel coverage and image SHA-256. No second rescaling.
            from fnit.head_qsm import annotate_uih_qsm
            payload = annotate_uih_qsm(image, files, series_number=n, check_only=True)
            result = _merge(meta, payload, entry)
            entry.update(voxels_checked=payload["VerifiedVoxelCount"], units=payload["Units"],
                         source=["0061,1112", "0065,1073", "0065,1053"])
        elif wanted in _PHASE_ROLES:
            result = _phase(files, ni, image, entry, meta, dest)
        elif wanted == "EPI":
            result = _epi(files, ni, image, entry, meta)
        elif wanted == "ASL" or combined:
            result = _perfusion(grouped, n, ni, image, entry, meta, cache)
        else:
            raise _Pending("Derived image alone does not establish ASL control/label timing")
        entry["status"] = "verified"
        return result
    except _Pending as exc:
        entry.update(status="pending", reason=str(exc))
        return meta
    except (AttributeError, KeyError):
        entry.update(status="pending", reason="Missing required source field")
        return meta
    finally:
        entry["seconds"] = round(perf_counter() - start, 4)


def _label(key, label):
    value = key + "-" + str(label).removeprefix(key + "-")
    if label is None or not re.fullmatch(key + "-[a-zA-Z0-9]+", value):
        raise ValueError("Invalid BIDS " + key + " label")
    return value


def _safe_json(obj):
    return {k: v for k, v in obj.items() if k not in _SENSITIVE and not k.endswith("UID")}


def _dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8")


def _visit(root, relative, grouped, report, stage, flat):
    paths = root.iterdir() if flat else root.rglob("*")
    files = sorted(f for f in paths if f.is_file() and
                   f.name.endswith((".nii", ".nii.gz", ".json", ".bval", ".bvec", ".tsv", ".tsv.gz")))
    found, cache, written = 0, {}, set()
    for f in files:
        dest = stage / relative / f.relative_to(root) if stage else None
        if f.suffix == ".json":
            images = [f.with_suffix(ext) for ext in (".nii.gz", ".nii") if f.with_suffix(ext).is_file()]
            if len(images) > 1:
                raise ValueError("Ambiguous NIfTI extension for a sidecar")
            obj = json.loads(f.read_text(encoding="utf-8-sig"))
            if not isinstance(obj, dict):
                raise ValueError("Image metadata must be a JSON object")
            if images:
                found += 1
                target = dest.with_name(images[0].name) if dest else None
                obj = _patch(grouped, images[0], obj, report, flat, cache, target)
                if target and target.exists():
                    written.add(images[0])
            if dest:
                _dump(dest, _safe_json(obj))
        elif dest and f not in written:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, dest)
    return found


def merge_uih_sidecars(dicom_root, bids, subject=None, session=None, *,
                       supplemental=None, output_dir=None, workers=1, flat=False):
    """Verify a single study and optionally write an independent staged visit.

    Pass flat=True for one dcm2niix output directory, otherwise supply the BIDS
    root, subject and optional session. output_dir=None is check-only. The
    result contains counts and non-identifying evidence, not source headers.
    """
    if type(workers) is not int or not 1 <= workers <= 8:
        raise ValueError("workers must be an integer from 1 to 8")
    raw = Path(dicom_root).resolve(strict=True)
    base = Path(bids).resolve(strict=True)
    if flat:
        if supplemental is not None:
            raise ValueError("Supplemental files are only supported for BIDS input")
        trees = [(base, Path("converted"))]
    else:
        visit = Path(_label("sub", subject))
        if session is not None:
            visit /= _label("ses", session)
        elif any((base / visit).glob("ses-*")):
            raise ValueError("Select one BIDS session")
        trees = [(base / visit, Path("bids") / visit)]
        if supplemental is not None:
            other = Path(supplemental).resolve(strict=True)
            trees.append((other / visit, Path("supplemental") / visit))
    if not raw.is_dir() or not all(root.is_dir() for root, _ in trees):
        raise NotADirectoryError("Expected one DICOM study and one converted visit")
    dest = None
    if output_dir is not None:
        dest = Path(output_dir).absolute()
        if dest.exists() or dest.is_symlink():
            raise FileExistsError("Use an unused output directory")
        if any(dest.resolve().is_relative_to(root.resolve()) for root in [raw, base, *(r for r, _ in trees)]):
            raise ValueError("Keep output separate from the source trees")
    start = perf_counter()
    # pydicom warnings on invalid, nonessential private payloads can quote
    # raw header text. Only typed, checked fields contribute to our report.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", module=r"pydicom(\..*)?")
        grouped, count = _index(raw, workers)
        result = dict(mode="flat" if flat else "BIDS", uih_instances=count,
                      uih_series=len(grouped), index_seconds=round(perf_counter() - start, 4),
                      records=[])
        def process(stage):
            result["sidecars"] = sum(_visit(root, rel, grouped, result["records"], stage, flat)
                                     for root, rel in trees)
            if result["sidecars"] == 0:
                raise ValueError("No NIfTI/JSON pairs in selected input")
            result["seconds"] = round(perf_counter() - start, 4)
        if dest is None:
            process(None)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=dest.parent) as temporary:
                stage = Path(temporary) / "visit"
                process(stage)
                _dump(stage / "uih_audit.json", result)
                if dest.exists() or dest.is_symlink():
                    raise FileExistsError("Output directory appeared during validation")
                stage.rename(dest)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dicom-root", required=True)
    parser.add_argument("--bids", required=True, help="BIDS root, or conversion directory with --flat")
    parser.add_argument("--subject")
    parser.add_argument("--session")
    parser.add_argument("--supplemental")
    parser.add_argument("--output-dir", help="Must not exist. Leave out for verification only")
    parser.add_argument("--workers", default=1, type=int)
    parser.add_argument("--flat", action="store_true")
    args = parser.parse_args(argv)
    print(json.dumps(merge_uih_sidecars(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
