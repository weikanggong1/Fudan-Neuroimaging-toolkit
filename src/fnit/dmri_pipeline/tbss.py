"""UK Biobank v1.5 single-subject TBSS registration and map propagation."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import time

import nibabel as nib
import numpy as np
import torch
from scipy.ndimage import binary_dilation, binary_erosion

from .._dmri import configure_device
from .._nifti_io import save_many
from .._sampling_plan import SamplingGeometry
from ..applywarp import TorchApplyWarp
from ..flirt import TorchFLIRT
from ..fnirt import FNIRTConfig, TBSSFNIRTConfig, TorchFNIRT


UKB_PIPELINE_COMMIT = "0e39a7f7eb76b55437942bfa3073512506b6c8fa"


@dataclass(frozen=True)
class TBSSConfig:
    """UKB ``oxford_s1/s2/s3.cnf`` with three in-memory process stages."""

    skeleton_threshold: float = 2000.0
    fnirt: FNIRTConfig = TBSSFNIRTConfig()
    cuda_masks: bool = False
    tensor_only: bool = False
    oxford_roi: bool = False


@dataclass(frozen=True)
class TBSSResult:
    standard_maps: dict[str, nib.Nifti1Image]
    skeleton_maps: dict[str, nib.Nifti1Image]
    affine: np.ndarray
    coefficients: nib.Nifti1Image
    jacobian: nib.Nifti1Image
    preprocessed_fa: nib.Nifti1Image
    registration_weight: nib.Nifti1Image
    qc: dict
    skeleton_mask: nib.Nifti1Image | None = None

    def save(self, output_dir, *, overwrite=False):
        output_dir = Path(output_dir).expanduser()
        standard_dir = output_dir / "standard"
        skeleton_dir = output_dir / "skeleton"
        fixed = {
            output_dir / "dti_FA_preprocessed.nii.gz": self.preprocessed_fa,
            output_dir / "dti_FA_registration_weight.nii.gz": self.registration_weight,
            output_dir / "dti_FA_to_MNI_warp.nii.gz": self.coefficients,
            output_dir / "dti_FA_to_MNI_jacobian.nii.gz": self.jacobian,
        }
        if self.skeleton_mask is not None:
            fixed[output_dir / "skeleton_mask.nii.gz"] = self.skeleton_mask
        maps = {
            **{standard_dir / f"{name}.nii.gz": image for name, image in self.standard_maps.items()},
            **{skeleton_dir / f"{name}.nii.gz": image for name, image in self.skeleton_maps.items()},
        }
        matrix_path = output_dir / "dti_FA_to_MNI_affine.mat"
        report_path = output_dir / "tbss_report.json"
        existing = [path for path in (*fixed, *maps, matrix_path, report_path) if path.exists()]
        if existing and not overwrite:
            raise FileExistsError(f"output exists: {existing[0]}; pass overwrite=True")
        standard_dir.mkdir(parents=True, exist_ok=True)
        skeleton_dir.mkdir(parents=True, exist_ok=True)
        _save_maps({**fixed, **maps})
        np.savetxt(matrix_path, self.affine, fmt="%.12g")
        report_path.write_text(json.dumps(self.qc, indent=2) + "\n", encoding="utf-8")
        written = (*fixed, *maps)
        return {
            **{
                str(path.relative_to(output_dir)): path
                for path in written
            },
            matrix_path.name: matrix_path,
            report_path.name: report_path,
        }


def _save_maps(images):
    """Compress independent maps concurrently. Finish all writes before QC."""
    # Aliases can share mutable NIfTI headers. Preserve serial behaviour if
    # the caller supplied the same image or header more than once.
    if (len(images) < 2 or torch.get_num_threads() == 1 or
            len({id(im.header) for im in images.values()}) != len(images)):
        for path, image in images.items():
            nib.save(image, str(path))
        return
    # Independent file compression is separate from PyTorch intra-op work.
    save_many((image, path) for path, image in images.items())


def _image_like(data, reference, *, dtype=np.float32):
    header = reference.header.copy()
    header.set_data_dtype(dtype)
    return nib.Nifti1Image(np.asarray(data, dtype=dtype), reference.affine, header)


def preprocess_fa(image, *, cuda_masks_device=None, oxford_roi=False):
    """Port ``bb_tbss_1_preproc`` for one FA image."""
    source = nib.load(os.fspath(image)) if isinstance(image, (str, os.PathLike)) else image
    values = np.asarray(source.dataobj, dtype=np.float32)
    if values.ndim != 3:
        raise ValueError("FA must be one 3D image")
    if cuda_masks_device is not None:
        if torch.device(cuda_masks_device).type != "cuda":
            raise ValueError("cuda_masks_device must identify a CUDA device")
        from torch.nn.functional import max_pool3d, pad
        fa = torch.as_tensor(values, device=cuda_masks_device).clamp_max(1)
        mask = (fa != 0).float()[None, None]
        # The Oxford ROI starts at one and has full image extents. FSL
        # erosion ignores neighbours outside the grid, leaving upper faces.
        if oxford_roi:
            support = -max_pool3d(-mask, 3, stride=1, padding=1)
        else:
            support = -max_pool3d(-pad(mask, (1,) * 6), 3, stride=1)
        clean = fa * support[0, 0]
        if oxford_roi:
            clean[0, :, :] = 0
            clean[:, 0, :] = 0
            clean[:, :, 0] = 0
        brain = (clean != 0).float()[None, None]
        dilated = max_pool3d(brain, 5, stride=1, padding=2)
        weight = (1 - dilated + brain)[0, 0].byte()
        return (_image_like(clean.cpu().numpy(), source),
                _image_like(weight.cpu().numpy(), source, dtype=np.uint8))
    values = np.minimum(values, 1.0)
    support = binary_erosion(
        values != 0, structure=np.ones((3, 3, 3), dtype=bool), border_value=int(oxford_roi)
    )
    values *= support
    for axis in range(3):
        start = [slice(None)] * 3
        end = [slice(None)] * 3
        start[axis] = 0
        end[axis] = -1
        values[tuple(start)] = 0
        if not oxford_roi:
            values[tuple(end)] = 0
    brain = values != 0
    dilated = binary_dilation(
        brain, structure=np.ones((3, 3, 3), dtype=bool), iterations=2
    )
    # Exact fslmaths expression: abs(dilated - 1) + original mask.
    weight = np.abs(dilated.astype(np.int16) - 1) + brain.astype(np.int16)
    return _image_like(values, source), _image_like(weight, source, dtype=np.uint8)


def _tensor_inputs(maps):
    """Validate one native grid before preparing any registration."""
    images = {}
    for name, source in maps.items():
        image = nib.load(os.fspath(source)) if isinstance(source, (str, os.PathLike)) else source
        if image.ndim == 4 and image.shape[-1] == 1:
            image = nib.funcs.squeeze_image(image)
        if image.ndim != 3:
            raise ValueError(f"{name} must be a 3D map or one-frame 4D image")
        if images:
            first = next(iter(images.values()))
            if image.shape != first.shape or not np.allclose(
                    image.affine, first.affine, atol=1e-5, rtol=0):
                raise ValueError("DTI maps must share a native grid")
        images[name] = image
    return images


class TorchTBSS:
    """Map UKB DTI/NODDI maps to FMRIB58_FA_1mm with one FA warp."""

    def __init__(self, device=None, *, config=None):
        self.device = configure_device(device)
        self.config = TBSSConfig() if config is None else config

    def __call__(self, maps, fa_reference, fa_skeleton):
        required = ("FA", "L1", "L2", "L3", "MO", "MD")
        if not self.config.tensor_only:
            required += ("ICVF", "OD", "ISOVF")
        for name in required:
            if name not in maps:
                raise ValueError(f"missing diffusion map: {name}")
        if self.config.tensor_only:
            if set(maps) != set(required):
                raise ValueError("tensor_only expects exactly FA, L1, L2, L3, MO, MD")
            maps = _tensor_inputs(maps)
        if self.config.cuda_masks and self.device.type != "cuda":
            raise ValueError("cuda_masks requires a CUDA device")
        started = time.perf_counter()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        preprocessed, weight = preprocess_fa(
            maps["FA"], cuda_masks_device=self.device if self.config.cuda_masks else None,
            oxford_roi=self.config.oxford_roi
        )
        reference = nib.load(os.fspath(fa_reference))
        skeleton = nib.load(os.fspath(fa_skeleton))
        if reference.shape[:3] != skeleton.shape[:3] or not np.allclose(
            reference.affine, skeleton.affine, atol=1e-5, rtol=0
        ):
            raise ValueError("FA reference and skeleton must use the same grid")
        moving_volume = _image_like(
            np.asarray(preprocessed.dataobj, dtype=np.float32), preprocessed
        )
        reference_volume = _image_like(
            np.asarray(reference.dataobj, dtype=np.float32), reference
        )
        weight_volume = _image_like(
            np.asarray(weight.dataobj, dtype=np.float32), weight
        )
        linear = TorchFLIRT(device=self.device)(
            moving_volume, reference_volume, inweight=weight_volume
        )
        initial = np.asarray(linear.moving_to_fixed_world, dtype=np.float64)
        nonlinear = TorchFNIRT(device=self.device or "cpu", config=self.config.fnirt)(
            moving_volume, reference_volume, initial
        )
        apply = TorchApplyWarp(device=self.device)
        standard = {}
        sampling_plans = {}
        for name, image in maps.items():
            source = preprocessed if name == "FA" else image
            source = nib.load(os.fspath(source)) if isinstance(source, (str, os.PathLike)) else source
            geometry = SamplingGeometry.capture(source)
            if geometry not in sampling_plans:
                sampling_plans[geometry] = apply.prepare(
                    source, reference, warp=nonlinear.coefficient_image,
                    interpolation="trilinear", warp_convention="relative",
                )
            warped = sampling_plans[geometry].apply(source, reference=reference).image
            values = np.asarray(warped.dataobj, dtype=np.float32)
            if values.ndim == 4 and values.shape[3] == 1:
                values = values[..., 0]
            if values.ndim != 3:
                raise ValueError(f"{name} must be a 3D map or one-frame 4D image")
            standard[name] = _image_like(values, reference)
        def values_for_mask(image):
            array = np.asarray(image.dataobj, dtype=np.float32)
            if self.config.cuda_masks:
                return torch.as_tensor(array, device=self.device)
            return array

        def masked(image, mask):
            value = values_for_mask(image) * mask
            if self.config.cuda_masks:
                value = value.cpu().numpy()
            return _image_like(value, reference)

        # Reuse the float32 registration volume instead of decoding the template twice.
        valid_mask = ((values_for_mask(standard["FA"]) != 0)
                      & (values_for_mask(reference_volume) != 0))
        standard["FA"] = masked(standard["FA"], valid_mask)
        skeleton_mask = ((values_for_mask(skeleton) >= self.config.skeleton_threshold)
                         & valid_mask)
        skeletonised = {
            name: masked(image, skeleton_mask)
            for name, image in standard.items()
        }
        saved_mask = None
        if self.config.tensor_only:
            support = skeleton_mask.cpu().numpy() if self.config.cuda_masks else skeleton_mask
            if not support.any():
                raise ValueError("empty FA skeleton")
            saved_mask = _image_like(support, reference, dtype=np.uint8)
        elapsed = time.perf_counter() - started
        return TBSSResult(
            standard,
            skeletonised,
            linear.matrix,
            nonlinear.coefficient_image,
            _image_like(np.asarray(nonlinear.nonlinear_jacobian.dataobj), reference),
            preprocessed,
            weight,
            {
                "device": str(self.device),
                "dtype": "float32 images and outputs / float64 FNIRT solver",
                "tf32": bool(str(self.device).startswith("cuda")),
                "peak_cuda_memory_bytes": (
                    int(torch.cuda.max_memory_allocated(self.device))
                    if self.device.type == "cuda"
                    else 0
                ),
                "reference_implementation": "UK Biobank pipeline v1.5 bb_tbss",
                "reference_commit": UKB_PIPELINE_COMMIT,
                "standard_grid": "FMRIB58_FA_1mm (MNI152 space)",
                "maps": list(standard),
                "tensor_only": self.config.tensor_only,
                "cuda_masks": self.config.cuda_masks,
                "oxford_roi": self.config.oxford_roi,
                "skeleton_threshold": self.config.skeleton_threshold,
                "ukb_preprocessing_contract": True,
                "ukb_output_contract": not self.config.tensor_only,
                "oxford_subsampling_fwhm_lambda_iteration_values_combined": True,
                "official_oxford_three_process_execution": False,
                "official_oxford_three_process_handoff": True,
                "official_implicit_zero_masks_and_masked_smoothing": True,
                "official_stage_2_3_scg": True,
                "topology_projection_matches_fsl": False,
                "official_flirt_input_weight_used": True,
                "official_config_sha256": {
                    "oxford_s1.cnf": "3df6320e97300f9cef8a77b6c7c6306b8256351d5a7022d9966c076f24747227",
                    "oxford_s2.cnf": "b2fe418169f8ce1dde5e277a09e8edcdb6a0dc3f3065972ae69404020ef639ec",
                    "oxford_s3.cnf": "9d304dfd224b8e48f20364dcce77c7618722cf3a9bcd40d764a6d25ee8020eaf",
                },
                "ukb_numerically_equivalent": False,
                "known_differences": [
                    "s1/s2/s3 handoff is reproduced in memory rather than by launching three processes",
                    "matrix-free LM arithmetic can diverge from FSL sparse Hessian reductions",
                    "topology projection has not matched the FSL oracle",
                ],
                "flirt": linear.qc,
                "fnirt": nonlinear.qc,
                "elapsed_seconds": elapsed,
            },
            saved_mask,
        )

    def run(self, *args, output_dir, overwrite=False, **kwargs):
        result = self(*args, **kwargs)
        result.save(output_dir, overwrite=overwrite)
        return result


__all__ = ["TBSSConfig", "TBSSResult", "TorchTBSS", "preprocess_fa"]
