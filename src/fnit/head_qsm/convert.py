"""Read a UIH QSM series on the BIDS MEGRE grid or verify a converter's output."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import tempfile

import nibabel as nb
import numpy as np

from .uih_tags import parse_uih
from .units import digest, sidecar


def _series(dicom_dir, number):
    import pydicom
    from pydicom.errors import InvalidDicomError

    def identify(path):
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=[
                "ImageType", "SeriesNumber", "SeriesInstanceUID", "Manufacturer"])
        except InvalidDicomError:
            return None
        kinds = ds.get("ImageType", [])
        if isinstance(kinds, str):
            kinds = kinds.split("\\")
        if len(kinds) < 3 or str(kinds[2]).strip().upper() != "QSM":
            return None
        if number is not None and str(ds.get("SeriesNumber", "")) != str(number):
            return None
        if not ds.get("SeriesInstanceUID"):
            raise ValueError("Missing series identifier in a QSM slice")
        return str(ds.SeriesInstanceUID), path

    if isinstance(dicom_dir, (str, os.PathLike)):
        folder = Path(dicom_dir)
        if not folder.is_dir():
            raise NotADirectoryError(folder)
        paths = sorted(p for p in folder.rglob("*") if p.is_file())
    else:
        paths = [Path(p) for p in dicom_dir]
    if not paths:
        raise ValueError("Empty DICOM input")
    grouped = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for item in pool.map(identify, paths):
            if item:
                grouped.setdefault(item[0], []).append(item[1])
    if not grouped:
        if number is not None:
            raise ValueError("Selected QSM series was not found")
        return []
    if len(grouped) != 1:
        raise ValueError("Multiple QSM series. Supply one series directory or --series-number.")
    return next(iter(grouped.values()))


def _decode(files, grid):
    import pydicom

    if grid.ndim != 3 or not np.isfinite(grid.affine).all() or min(grid.shape) < 1:
        raise ValueError("Expected a 3D target with a finite affine")
    volume = np.empty(grid.shape, dtype=np.int16)
    inverse = np.linalg.inv(grid.affine)
    common = None
    layers, instances = set(), set()
    for path in files:
        ds = pydicom.dcmread(path)
        fields = parse_uih(ds)
        if (int(ds.get("NumberOfFrames", 1)) != 1 or ds.SamplesPerPixel != 1
                or ds.PhotometricInterpretation != "MONOCHROME2"):
            raise ValueError("Only single-frame monochrome QSM is supported")
        if not ds.get("SOPInstanceUID") or ds.SOPInstanceUID in instances:
            raise ValueError("Missing or duplicate QSM instance")
        instances.add(ds.SOPInstanceUID)
        # PixelSpacing is [row, column]. DICOM directions describe columns first.
        basis = np.asarray(ds.ImageOrientationPatient, dtype=float).reshape(2, 3)
        steps = basis * np.asarray(ds.PixelSpacing, dtype=float)[::-1, None]
        vectors = np.vstack([steps, np.asarray(ds.ImagePositionPatient, dtype=float)])
        ras = np.column_stack([vectors * [-1, -1, 1], [0, 0, 1]])
        ijk = (inverse @ ras.T)[:3]
        if not np.isfinite(ijk).all() or not np.allclose(ijk, np.rint(ijk), atol=.002, rtol=0):
            raise ValueError("QSM slice and NIfTI grid are not coincident")
        mat = np.rint(ijk).astype(int)
        steps = np.abs(mat[:, :2])
        if not (np.all(steps.sum(0) == 1) and np.all(steps.sum(1) <= 1)):
            raise ValueError("Invalid QSM voxel directions")
        axis = int(np.argmin(steps.sum(1)))
        k = int(mat[axis, 2])
        if k in layers or not 0 <= k < grid.shape[axis]:
            raise ValueError("Duplicate or misplaced QSM slice")
        layers.add(k)
        identity = (fields, str(ds.SeriesInstanceUID), str(ds.StudyInstanceUID),
                    str(ds.get("FrameOfReferenceUID", "")), int(ds.SeriesNumber),
                    str(ds.get("ManufacturerModelName", "")), str(ds.get("SoftwareVersions", "")),
                    tuple(mat[:, :2].ravel()), ds.Rows, ds.Columns)
        if common is None:
            common = identity
        elif common != identity:
            raise ValueError("Inconsistent QSM series, units or geometry")
        # A signed permutation and a full FOV ensure one-to-one pixel coverage.
        if ds.Rows * ds.Columns * grid.shape[axis] != volume.size:
            raise ValueError("QSM in-plane dimensions do not cover the target")
        row, col = np.ogrid[:ds.Rows, :ds.Columns]
        at = tuple(v[0] * col + v[1] * row + v[2] for v in mat)
        if any(m.min() < 0 or m.max() >= size for m, size in zip(at, grid.shape)):
            raise ValueError("QSM pixel outside target FOV")
        pixels = ds.pixel_array
        if pixels.dtype.kind != "i" or pixels.dtype.itemsize != 2 or pixels.shape != (ds.Rows, ds.Columns):
            raise ValueError("Invalid QSM pixel representation")
        volume[at] = pixels
    if len(layers) != grid.shape[axis]:
        raise ValueError("Incomplete QSM slab")
    return volume, dict(Manufacturer="UIH", SeriesNumber=common[4], Units="ppb", UnitsConfirmed=True,
                        UnitSource="UIH DICOM (0061,1112) and (0065,1073)",
                        UIHStorage=common[0], ScaleToPPB=1.0, SignInverted=False,
                        PhysicalPolarityConfirmed=False, DICOMSliceCount=len(files),
                        VerifiedVoxelCount=int(volume.size), QSMUnitVersion=1)


def _store(image, meta, previous, check_only):
    path = sidecar(image)
    if path.is_symlink():
        raise ValueError("Cannot replace a symbolic-link sidecar")
    obj = json.loads(previous.decode("utf-8-sig")) if previous is not None else {}
    if not isinstance(obj, dict):
        raise ValueError("Invalid scanner sidecar")
    for key in ("SeriesNumber", "Manufacturer", "Units", "ImageSHA256", "UIHStorage",
                "ScaleToPPB", "SignInverted", "PhysicalPolarityConfirmed"):
        if key in obj and obj[key] != meta[key]:
            raise ValueError("Conflicting scanner metadata: " + key)
    if "units" in obj and obj["units"] != "ppb":
        raise ValueError("Conflicting scanner units")
    merged = {**obj, **meta}
    if not check_only and (previous is None or merged != obj):
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            temp.write((json.dumps(merged, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode())
        temp = Path(temp.name)
        try:
            if (path.read_bytes() if path.exists() else None) != previous or digest(image) != meta["ImageSHA256"]:
                raise ValueError("QSM files changed during verification")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    return meta


def _verify_existing(image, files, check_only):
    path = sidecar(image)
    previous = path.read_bytes() if path.is_file() else None
    signature = digest(image)
    grid = nb.load(image)
    volume, meta = _decode(files, grid)
    # Compare loaded values, including the converter's NIfTI slope and intercept.
    if not np.array_equal(volume, grid.get_fdata(dtype=np.float64)) or signature != digest(image):
        raise ValueError("NIfTI differs from stored QSM pixels. Check scaling, sign and geometry.")
    meta["ImageSHA256"] = signature
    return _store(image, meta, previous, check_only)


def annotate_uih_qsm(nifti, dicom_dir, *, series_number=None, check_only=False):
    """Verify a converted QSM volume and atomically augment its JSON, preserving the image."""
    image = Path(nifti)
    files = _series(dicom_dir, series_number)
    if not files:
        raise ValueError("No source QSM for the supplied NIfTI")
    return _verify_existing(image, files, check_only)


def convert_uih_qsm(dicom_dir, bids, subject, session="01", *, supplemental=None,
                    series_number=None, check_only=False):
    """Add a scanner QSM map beside a raw BIDS visit. Never overwrite existing pixels."""
    root = Path(bids).resolve(strict=True)
    sub = "sub-" + str(subject).removeprefix("sub-")
    ses = "ses-" + str(session).removeprefix("ses-")
    if not re.fullmatch(r"sub-[a-zA-Z0-9]+", sub) or not re.fullmatch(r"ses-[a-zA-Z0-9]+", ses):
        raise ValueError("Invalid subject or session label")
    extra = Path(supplemental).resolve() if supplemental else root.parent / "supplemental"
    name = sub + "_" + ses
    dest = extra / sub / ses / "scanner" / (name + "_QSM.nii.gz")
    if root == extra or root in dest.resolve().parents or extra not in dest.resolve().parents:
        raise ValueError("Keep reconstructed QSM in the separate supplemental tree")
    files = _series(dicom_dir, series_number)
    if not files:
        if dest.exists() or sidecar(dest).exists():
            raise ValueError("Existing scanner QSM without matching DICOM input")
        return dict(status="missing", reason="No QSM series")
    anat = root / sub / ses / "anat"
    ref = sorted(p for p in anat.glob(name + "_*part-mag_MEGRE.nii*")
                 if re.search(r"_echo-0*1_", p.name) and p.name.endswith((".nii", ".nii.gz")))
    if len(ref) != 1:
        raise ValueError("Expected one first magnitude echo in the BIDS visit")
    grid = nb.load(ref[0])
    if dest.exists():
        obj = nb.load(dest)
        if obj.shape != grid.shape or not np.allclose(obj.affine, grid.affine, atol=.001, rtol=0):
            raise ValueError("Existing QSM is not on this visit's MEGRE grid")
        return _verify_existing(dest, files, check_only)
    if sidecar(dest).exists() or dest.is_symlink() or sidecar(dest).is_symlink():
        raise ValueError("Orphaned QSM sidecar or symbolic link")
    volume, meta = _decode(files, grid)
    if check_only:
        return meta
    dest.parent.mkdir(parents=True, exist_ok=True)
    # No patient, study or private header payloads are copied into BIDS.
    with tempfile.TemporaryDirectory(dir=dest.parent) as folder:
        temp = Path(folder) / dest.name
        obj = nb.Nifti1Image(volume, grid.affine)
        obj.header.set_xyzt_units("mm")
        obj.set_qform(grid.affine, 1)
        obj.set_sform(grid.affine, 1)
        nb.save(obj, temp)
        check = nb.load(temp)
        if not np.array_equal(np.asarray(check.dataobj), volume):
            raise ValueError("QSM image readback failed")
        meta["ImageSHA256"] = digest(temp)
        os.link(temp, dest)
        try:
            return _store(dest, meta, None, False)
        except BaseException:
            if temp.samefile(dest):
                dest.unlink()
            raise
