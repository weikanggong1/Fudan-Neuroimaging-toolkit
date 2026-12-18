"""Verify stored, monochrome UIH ASL pixels in their converted spatial and temporal order."""
from pathlib import Path

import nibabel as nb
import numpy as np

from fnit.head_qsm.units import digest
from .uih_tags import parse_asl_slice


def verify_pixels(paths, report, extra, session):
    """Compare all bound monochrome data, applying NIfTI scaling and converting LPS to RAS."""
    import pydicom

    if report["mode"] == "missing":
        return
    files = {}
    for folder in (Path(extra) / "scanner", Path(extra) / "perf_pending", Path(session) / "perf"):
        for image in folder.glob("*.nii.gz"):
            if image.name not in report["images_sha256"]:
                continue
            if image.name in files:
                raise ValueError("Ambiguous ASL source")
            files[image.name] = image
    suffixes = {"control": "_asl", "label": "_asl", "deltam": (
                "_ASLsub" if report["mode"] == "paired" else "_ASLsubtraction"),
                "m0scan": "_m0scan" if report["mode"] == "paired" else "_ASLM0", "cbf": "_ASLcbf"}
    grids = {}
    for name, image in files.items():
        obj = nb.load(image)
        data = np.asarray(obj.dataobj)
        if data.ndim == 3:
            data = data[..., None]
        if data.ndim != 4 or digest(image) != report["images_sha256"][name]:
            raise ValueError("ASL input changed during DICOM audit")
        grids[name] = (np.linalg.inv(obj.affine), data, set())
    targets = {}
    for role, suffix in suffixes.items():
        candidates = [k for k in files if k.endswith(suffix + ".nii.gz")]
        if role == "deltam" and suffix == "_ASLsub":
            candidates.extend(k for k in files if k.endswith("_ASLsubtraction.nii.gz"))
        if len(candidates) > 1:
            raise ValueError("Multiple ASL images for " + role)
        if candidates:
            targets[role] = grids[candidates[0]]
    volumes = {(v["role"], v["source_volume_1based"]): t
               for t, v in enumerate(report["source_volumes"])}
    for path in paths:
        ds = pydicom.dcmread(path)
        info = parse_asl_slice(ds)
        if info is None or info["role"] not in targets:
            continue
        role = info["role"]
        inv, data, covered = targets[role]
        seq = report["series"][role]
        if int(ds.SeriesNumber) != seq["series_number"]:
            raise ValueError("Changed ASL series")
        block = (info["instance"] - 1) // seq["slices"]
        t = volumes[(role, block + 1)] if role in ("control", "label") else block
        basis = np.asarray(ds.ImageOrientationPatient, dtype=float).reshape(2, 3)
        steps = basis * np.asarray(ds.PixelSpacing, dtype=float)[::-1, None]
        vec = np.vstack([steps, np.asarray(ds.ImagePositionPatient, dtype=float)])
        ijk = (inv @ np.column_stack([vec * [-1, -1, 1], [0, 0, 1]]).T)[:3]
        if not np.isfinite(ijk).all() or not np.allclose(ijk, np.rint(ijk), atol=.002, rtol=0):
            raise ValueError("ASL slices and converted image do not coincide")
        mat = np.rint(ijk).astype(int)
        if (not np.array_equal(np.abs(mat[:, :2]).sum(0), [1, 1])
                or not np.array_equal(np.abs(mat[:, :2]).sum(1), [1, 1, 0])
                or data.shape[0] * data.shape[1] != ds.Rows * ds.Columns):
            raise ValueError("Unsupported ASL slice geometry")
        z = mat[2, 2]
        if (z, t) in covered or not (0 <= t < data.shape[3] and 0 <= z < data.shape[2]):
            raise ValueError("Incorrect ASL volume or slice position")
        row, col = np.ogrid[:ds.Rows, :ds.Columns]
        x, y = (v[0] * col + v[1] * row + v[2] for v in mat[:2])
        if (x.min() < 0 or x.max() >= data.shape[0] or y.min() < 0 or y.max() >= data.shape[1]
                or not np.array_equal(ds.pixel_array, data[x, y, z, t])):
            raise ValueError("ASL DICOM pixel mismatch for " + role)
        covered.add((z, t))
    for _, data, covered in grids.values():
        if len(covered) != data.shape[2] * data.shape[3]:
            raise ValueError("Incomplete ASL pixel coverage")
