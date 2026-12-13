"""Write MGH/MGZ voxels while preserving scanner geometry and trailing tags."""

from __future__ import annotations

import gzip
from pathlib import Path

import nibabel as nib
import numpy as np


def save_same_dtype_mgh(source_file: str | Path, output_file: str | Path,
                        values: np.ndarray) -> None:
    """Replace voxel bytes; retain the source header and trailing FreeSurfer tags."""
    _write_mgh(source_file, output_file, values, labels=False)


def int32_labels(values: np.ndarray) -> np.ndarray:
    """Accept only real, finite, integral labels representable as signed int32."""
    values = np.asarray(values)
    if values.dtype.kind not in "iuf" or (values.dtype.kind == "f" and not np.isfinite(values).all()):
        raise ValueError("segmentation labels must be finite real numbers")
    bounds = np.iinfo(np.int32)
    if values.size and (values.min().item() < bounds.min or values.max().item() > bounds.max):
        raise ValueError("segmentation labels exceed the int32 range")
    converted = values.astype(np.int32, copy=False)
    if values.dtype.kind == "f" and not np.array_equal(values, converted):
        raise ValueError("segmentation labels must be integers")
    return converted


def save_label_mgh(source_file: str | Path, output_file: str | Path,
                   values: np.ndarray) -> None:
    """Write mri_surf2volseg label IDs in FreeSurfer's MRI_INT representation."""
    _write_mgh(source_file, output_file, int32_labels(values), labels=True)


def _write_mgh(source_file: str | Path, output_file: str | Path,
               values: np.ndarray, *, labels: bool) -> None:
    source_path, output_path = Path(source_file), Path(output_file)
    if source_path.suffix not in (".mgh", ".mgz") or output_path.suffix not in (".mgh", ".mgz"):
        raise ValueError("MGH/MGZ paths are required")
    image = nib.load(str(source_path))
    if not isinstance(image, nib.MGHImage) or tuple(values.shape) != image.shape or len(image.shape) != 3:
        raise ValueError("values must match a 3D MGH/MGZ input")
    source_dtype = image.get_data_dtype()
    if not labels and values.dtype.newbyteorder("=") != source_dtype.newbyteorder("="):
        raise ValueError("voxel dtype changes require a different MGH writer")
    raw = gzip.decompress(source_path.read_bytes()) if source_path.suffix == ".mgz" else source_path.read_bytes()
    offset = int(image.header.get_data_offset())
    end = offset + values.size * source_dtype.itemsize
    if len(raw) < end:
        raise ValueError("MGH voxel payload is truncated")
    prefix = raw[:offset]
    dtype = source_dtype
    if labels:
        # Rebuilding the header via MGHImage would lose reserved bytes and tags.
        # Only replace the type field; the original payload length locates the footer.
        header = image.header.copy()
        header.set_data_dtype(np.int32)
        dtype = header.get_data_dtype()
        field, start = header.structarr.dtype.fields["type"][:2]
        stop = start + field.itemsize
        prefix = prefix[:start] + header.binaryblock[start:stop] + prefix[stop:]
    data = np.asarray(values, dtype=dtype).tobytes(order="F")
    payload = prefix + data + raw[end:]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(gzip.compress(payload, mtime=0) if output_path.suffix == ".mgz" else payload)
