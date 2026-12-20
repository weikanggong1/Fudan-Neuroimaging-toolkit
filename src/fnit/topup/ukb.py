"""Prepare the AP/PA b0 pair expected by UK Biobank TOPUP."""

from __future__ import annotations

import json
import math
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from .core import TOPUPConfig, TorchTOPUP


_PE_VECTORS = {
    "i": (1, 0, 0),
    "i-": (-1, 0, 0),
    "j": (0, 1, 0),
    "j-": (0, -1, 0),
    "k": (0, 0, 1),
    "k-": (0, 0, -1),
}


def _load_b0_candidates(raw_dir, stem):
    raw_dir = Path(raw_dir)
    image = nib.load(str(raw_dir / f"{stem}.nii.gz"))
    data = np.asarray(image.dataobj, dtype=np.float32)
    bvals = np.loadtxt(raw_dir / f"{stem}.bval", dtype=np.float64).reshape(-1)
    if data.ndim != 4 or data.shape[3] != bvals.size:
        raise ValueError(f"{stem}.bval does not match {stem}.nii.gz")
    indices = np.flatnonzero(bvals < 100)
    if not indices.size:
        raise ValueError(f"{stem} contains no b<100 volume")
    return image, data[..., indices], indices


def _registered_correlation(moving, fixed, voxel_sizes, device, affine):
    """Score the final six-DOF CorRatio alignment on the entire fixed grid."""
    from ..flirt.coordinates import voxel_to_fsl_scaled_mm
    from ..flirt.core import _DefaultFLIRTEngine, _resample_output

    # Both frames belong to one acquisition. The shared header fixes the
    # scaled-mm handedness and the initial world transform is the identity.
    scaled = voxel_to_fsl_scaled_mm(affine, fixed.shape, voxel_sizes)
    engine = _DefaultFLIRTEngine(
        moving, fixed, affine, affine, voxel_sizes, voxel_sizes,
        device=device, angular_search=False,
    )
    _, matrix = engine.run(np.eye(4), dof=6)
    registered = _resample_output(
        moving, fixed.shape, scaled, scaled, matrix, voxel_sizes, voxel_sizes, device
    )
    # fslcc without a mask demeans both complete images, including zeros.
    left = registered.flatten().double()
    right = torch.as_tensor(fixed, dtype=torch.float64, device=device).flatten()
    left = left - left.mean()
    right = right - right.mean()
    score = float(torch.dot(left, right) / (left.norm() * right.norm()))
    if not math.isfinite(score):
        raise ValueError("undefined correlation between registered b0 frames")
    return round(score, 10)


def _best_b0(candidates, voxel_sizes, device, affine):
    """Apply UKB's pairwise-rigid first-if-0.98-else-best rule."""
    count = candidates.shape[3]
    if not np.isfinite(candidates).all():
        raise ValueError("b0 frames must contain finite values")
    if count == 1:
        return 0, np.ones(1, dtype=np.float64)
    if any(np.ptp(candidates[..., i]) == 0 for i in range(count)):
        raise ValueError("cannot correlate a constant b0 frame")
    scores = np.zeros(count, dtype=np.float64)
    for left in range(count):
        for right in range(left + 1, count):
            correlation = _registered_correlation(
                candidates[..., left],
                candidates[..., right],
                voxel_sizes,
                device,
                affine,
            )
            scores[left] += correlation
            scores[right] += correlation
    scores /= count - 1
    return (0 if scores[0] >= 0.98 else int(np.argmax(scores))), scores


def _metadata(raw_dir, stem, shape):
    with (Path(raw_dir) / f"{stem}.json").open(encoding="utf-8") as stream:
        metadata = json.load(stream)
    direction = metadata.get("PhaseEncodingDirection")
    if direction not in _PE_VECTORS:
        raise ValueError(f"unsupported {stem} PhaseEncodingDirection: {direction!r}")
    if "TotalReadoutTime" in metadata:
        readout = float(metadata["TotalReadoutTime"])
    elif "EffectiveEchoSpacing" in metadata:
        axis = int(np.flatnonzero(np.abs(_PE_VECTORS[direction]))[0])
        readout = float(metadata["EffectiveEchoSpacing"]) * (shape[axis] - 1)
    else:
        raise ValueError(
            f"{stem}.json needs TotalReadoutTime or EffectiveEchoSpacing"
        )
    readout = math.floor(readout * 10000.0) / 10000.0
    return _PE_VECTORS[direction], readout


def prepare_ukb_topup(raw_dir, output_dir, *, device=None, overwrite=False,
                      pair_geometry="strict", keep_odd_slices=False):
    """Create ``B0_AP_PA.nii.gz`` and ``acqparams.txt`` from UKB raw dMRI."""
    if pair_geometry not in ("strict", "fslmerge-first"):
        raise ValueError("pair_geometry must be strict or fslmerge-first")
    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)
    required = [raw_dir / f"{stem}.{suffix}" for stem in ("AP", "PA")
                for suffix in ("nii.gz", "bval", "json")]
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(missing[0])
    ap_image, ap_candidates, ap_indices = _load_b0_candidates(raw_dir, "AP")
    pa_image, pa_candidates, pa_indices = _load_b0_candidates(raw_dir, "PA")
    if ap_candidates.shape[:3] != pa_candidates.shape[:3]:
        raise ValueError("AP and PA images must have the same matrix size")
    if not np.allclose(ap_image.header.get_zooms()[:3],
                       pa_image.header.get_zooms()[:3], atol=5e-4, rtol=0):
        raise ValueError("AP and PA images must have the same voxel spacing")
    if pair_geometry == "fslmerge-first":
        for image in (ap_image, pa_image):
            axes = image.affine[:3, :3]
            normalized = axes / np.linalg.norm(axes, axis=0)
            if not np.allclose(normalized.T @ normalized, np.eye(3), atol=5e-4, rtol=0):
                raise ValueError("fslmerge-first requires rigid geometry without shear")
        if np.linalg.det(ap_image.affine[:3, :3]) * np.linalg.det(pa_image.affine[:3, :3]) <= 0:
            raise ValueError("fslmerge-first requires matching geometry handedness")
    if pair_geometry == "strict" and not np.allclose(ap_image.affine, pa_image.affine, atol=5e-4, rtol=0):
        raise ValueError("AP and PA images must use the same voxel-to-world geometry")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    voxel_sizes = tuple(float(value) for value in ap_image.header.get_zooms()[:3])
    ap_best, ap_scores = _best_b0(
        ap_candidates, voxel_sizes, device, ap_image.affine
    )
    pa_best, pa_scores = _best_b0(
        pa_candidates, pa_image.header.get_zooms()[:3], device, pa_image.affine
    )
    selected = np.stack(
        (ap_candidates[..., ap_best], pa_candidates[..., pa_best]), axis=3
    )
    if selected.shape[2] % 2 and not keep_odd_slices:
        selected = selected[:, :, :-1]
    ap_pe, ap_readout = _metadata(raw_dir, "AP", selected.shape[:3])
    pa_pe, pa_readout = _metadata(raw_dir, "PA", selected.shape[:3])
    # BIDS i/j/k describe stored voxel axes. TOPUP flips x when the
    # pair header is right-handed. Convert both rows to the same FSL axes.
    if np.linalg.det(ap_image.affine[:3, :3]) > 0:
        ap_pe = (-ap_pe[0], *ap_pe[1:])
        pa_pe = (-pa_pe[0], *pa_pe[1:])
    acquisition = np.asarray(
        ((*ap_pe, ap_readout), (*pa_pe, pa_readout)), dtype=np.float64
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    image_path = output_dir / "B0_AP_PA.nii.gz"
    acquisition_path = output_dir / "acqparams.txt"
    if not overwrite:
        existing = [path for path in (image_path, acquisition_path) if path.exists()]
        if existing:
            raise FileExistsError(f"output exists: {existing[0]}; pass overwrite=True")
    header = ap_image.header.copy()
    header.set_data_dtype(np.float32)
    nib.save(nib.Nifti1Image(selected.astype(np.float32), ap_image.affine, header), image_path)
    np.savetxt(acquisition_path, acquisition, fmt=("%g", "%g", "%g", "%.7g"))
    geometry_report = {
        "policy": pair_geometry,
        "resampled": False,
        "AP": {"affine": ap_image.affine.tolist(),
               "header_binary_hex": ap_image.header.binaryblock.hex()},
        "PA": {"affine": pa_image.affine.tolist(),
               "header_binary_hex": pa_image.header.binaryblock.hex()},
        "packed_header_source": "AP",
        "b0_selection": {
            "registration": "rigid_6dof_corratio_nosearch",
            "score": "whole_grid_pearson",
            "AP": {"indices": ap_indices.tolist(), "means": ap_scores.tolist(),
                   "selected": int(ap_indices[ap_best])},
            "PA": {"indices": pa_indices.tolist(), "means": pa_scores.tolist(),
                   "selected": int(pa_indices[pa_best])},
        },
    }
    (output_dir / "pair_geometry.json").write_text(
        json.dumps(geometry_report, indent=2) + "\n")
    return {
        "imain": image_path,
        "datain": acquisition_path,
        "ap_index": int(ap_indices[ap_best]),
        "pa_index": int(pa_indices[pa_best]),
        "ap_scores": ap_scores.tolist(),
        "pa_scores": pa_scores.tolist(),
    }


def run_ukb_topup(
    raw_dir,
    output_dir,
    *,
    device=None,
    overwrite=False,
    pair_geometry="strict",
    keep_odd_slices=False,
):
    """Prepare and run one UKB-format AP/PA acquisition."""
    output_dir = Path(output_dir)
    prepared = prepare_ukb_topup(
        raw_dir, output_dir, device=device, overwrite=overwrite,
        pair_geometry=pair_geometry, **({"keep_odd_slices": True} if keep_odd_slices else {}),
    )
    config = None
    if keep_odd_slices and any(n % 2 for n in nib.load(prepared["imain"]).shape[:3]):
        # The b02b0_1 schedule avoids downsampling and preserves the EDDY mask grid.
        config = TOPUPConfig(
            subsampling=(1,) * 9,
            regularization=(5e-4, 1e-4, 1e-5, 1.5e-6, 5e-7, 5e-7, 5e-8, 5e-10, 1e-11),
        )
    options = {"config": config} if config is not None else {}
    result = TorchTOPUP(device=device, **options).run(
        prepared["imain"],
        prepared["datain"],
        out=output_dir / "fieldmap_out",
        fout=output_dir / "fieldmap_fout",
        iout=output_dir / "fieldmap_iout",
        jacout=output_dir / "fieldmap_jacout",
        overwrite=overwrite,
    )
    return result, prepared


__all__ = ["prepare_ukb_topup", "run_ukb_topup"]
