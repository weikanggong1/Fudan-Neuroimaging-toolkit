"""Numerical unit contract shared by both HEAD workflows."""
import hashlib
import json
from pathlib import Path

import nibabel as nb
import numpy as np


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sidecar(path):
    """Keep the sidecar next to the staged image, including staged symlinks."""
    path = Path(path)
    for suffix in (".nii.gz", ".nii"):
        if path.name.endswith(suffix):
            return path.with_name(path.name[:-len(suffix)] + ".json")
    raise ValueError("Expected a .nii or .nii.gz QSM volume")


def load_ppb(path):
    """Read declared image units after NIfTI scaling and return float32 ppb and provenance."""
    path = Path(path)
    meta = sidecar(path)
    if not meta.is_file():
        raise ValueError("Missing QSM sidecar. Run python -m fnit.head_qsm on the original DICOM.")
    data = json.loads(meta.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("Expected a QSM JSON object")
    unit = str(data.get("Units", "")).strip().lower()
    if unit not in ("ppb", "ppm") or data.get("UnitsConfirmed", True) is not True:
        raise ValueError("Unverified QSM units. Run python -m fnit.head_qsm with original DICOM.")
    if "units" in data and str(data["units"]).strip().lower() != unit:
        raise ValueError("Conflicting QSM units")
    sha = digest(path)
    if "ImageSHA256" in data and data["ImageSHA256"] != sha:
        raise ValueError("QSM image does not match the unit sidecar")
    source = data.get("UnitSource", "NIfTI sidecar Units")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Invalid QSM unit source")
    if "UIHStorage" in data:
        uih = data["UIHStorage"]
        if (not isinstance(uih, dict) or unit != "ppb" or uih.get("unit") != unit
                or uih.get("to_ppb") != 1 or uih.get("store_scale") != 1000
                or uih.get("intercept") != 0 or data.get("ImageSHA256") != sha
                or uih.get("signed") is not True or uih.get("digits") != 4
                or not isinstance(uih.get("scale"), (float, int))
                or not np.isclose(uih["scale"] * 1000, 1, rtol=1e-6, atol=0)
                or data.get("SignInverted") is not False or data.get("ScaleToPPB") != 1):
            raise ValueError("Inconsistent UIH QSM unit evidence")
    obj = nb.load(path)
    if obj.ndim != 3 or obj.get_data_dtype().kind not in "iuf" or not np.isfinite(obj.affine).all():
        raise ValueError("Expected a real 3D QSM volume")
    # Units describe the values returned by the NIfTI proxy, never its raw bytes.
    factor = 1000.0 if unit == "ppm" else 1.0
    values = np.asarray(obj.dataobj, dtype=np.float32)
    if factor != 1:
        values = values * np.float32(factor)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite QSM after conversion to ppb")
    return values, dict(Units="ppb", SourceUnits=unit, ScaleToPPB=factor, UnitSource=source,
                        SourceSHA256=sha, SourceSidecarSHA256=digest(meta),
                        PhysicalPolarityConfirmed=False, SignInverted=False)
