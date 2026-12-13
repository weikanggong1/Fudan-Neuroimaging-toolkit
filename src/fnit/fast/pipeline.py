"""Image-facing API for PyTorch T1 tissue segmentation."""

from dataclasses import dataclass
import os

import nibabel as nib
import numpy as np
import torch

from .._nib import FNITNifti1Image, load_image, new_image
from .algorithm import FASTConfig, _CompactConfig, _OrderedConfig, segment_t1


@dataclass
class FASTResult:
    """Three-tissue partial volumes and bias-correction products."""

    pve_csf: FNITNifti1Image
    pve_gm: FNITNifti1Image
    pve_wm: FNITNifti1Image
    hard_segmentation: FNITNifti1Image
    pve_segmentation: FNITNifti1Image
    mixel_type: FNITNifti1Image
    bias_field: FNITNifti1Image
    restored: FNITNifti1Image
    tissue_means: tuple[float, float, float]
    tissue_variances: tuple[float, float, float]


def _load_volume(value, name, *, sequential=False):
    # FAST consumes the entire frame once. Avoid per-page faults on network
    # storage for small, uncompressed NIfTI images. Keep lazy loading elsewhere.
    if (sequential and isinstance(value, (str, os.PathLike))
            and str(value).lower().endswith(".nii") and os.path.isfile(value)
            and os.path.getsize(value) <= 128 * 1024**2):
        return nib.load(str(value), mmap=False)
    return load_image(value, name)


def _single_frame(volume, name):
    data = np.asanyarray(volume.dataobj)
    if data.ndim == 4 and data.shape[-1] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"{name} must contain one 3D frame")
    return data


class TorchFAST:
    """Reusable single-channel T1 HMRF-EM tissue estimator.

    The input should already be brain-extracted. If ``mask`` is omitted,
    positive input voxels define the brain. All image outputs preserve the
    input shape and voxel-to-world geometry. CUDA uses compact ordered
    updates with Triton. CPU-only environments use synchronous tensors.
    """

    def _configuration(self):
        if self.device.type == "cuda":
            from ._fsl_scan import triton
            if triton is not None:
                return _CompactConfig
        return FASTConfig

    def __init__(self, device="cpu", threads=None, *, init_iterations=15,
                 bias_iterations=4, fixed_iterations=4, bias_fwhm_mm=20.0,
                 init_mrf=0.02, mrf=0.1, mixel_mrf=0.3, pve_steps=100,
                 mean_field_iterations=5, pve_chunk_size=8):
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        if threads is not None:
            if not isinstance(threads, int) or threads < 1:
                raise ValueError("threads must be a positive integer")
            torch.set_num_threads(threads)
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        config = self._configuration()
        self.config = config(
            init_iterations=init_iterations,
            bias_iterations=bias_iterations,
            fixed_iterations=fixed_iterations,
            bias_fwhm_mm=bias_fwhm_mm,
            init_mrf=init_mrf,
            mrf=mrf,
            mixel_mrf=mixel_mrf,
            pve_steps=pve_steps,
            mean_field_iterations=mean_field_iterations,
            pve_chunk_size=pve_chunk_size,
        )

    @torch.inference_mode()
    def __call__(self, image, mask=None):
        compact = self.config.execution == "auto"
        image = _load_volume(image, "image", sequential=compact)
        data = _single_frame(image, "image")
        affine = np.asarray(image.affine, dtype=float)
        voxel_size = (tuple(image.header.get_zooms()[:3]) if self.config.execution in ("auto", "fsl")
                      else tuple(np.linalg.norm(affine[:3, :3], axis=0)))

        mask_data = None
        if mask is not None:
            mask = _load_volume(mask, "mask", sequential=compact)
            mask_data = _single_frame(mask, "mask")
            mask_affine = np.asarray(mask.affine, dtype=float)
            if mask_data.shape != data.shape or not np.allclose(mask_affine, affine,
                                                                 atol=1e-5, rtol=0):
                raise ValueError("mask must use the same shape and geometry as image")

        if compact and (data.flags.f_contiguous or data.flags.c_contiguous) and all(
                stride >= 0 for stride in data.strides):
            # The CUDA copy owns the device storage. The host array is never modified.
            array = np.require(data, dtype=np.float32, requirements=("A", "W"))
        else:
            array = np.array(data, dtype=np.float32, order="C", copy=True)
        tensor = torch.from_numpy(array).to(self.device)
        mask_tensor = None
        if mask_data is not None:
            mask_tensor = torch.from_numpy(np.asarray(mask_data > 0).copy()).to(self.device)
        # NEWIMAGE scans an internal radiological array. A neurological file is
        # reversed in x on read and reversed back on write; this changes the
        # direction of the ordered MRF updates but not the public image grid.
        internal_x_flip = self.config.execution in ("auto", "fsl") and np.linalg.det(affine[:3, :3]) > 0
        if internal_x_flip:
            tensor = tensor.flip(0)
            if mask_tensor is not None:
                mask_tensor = mask_tensor.flip(0)
        result = segment_t1(tensor, mask_tensor, voxel_size, self.config)

        def stage(value, dtype):
            if internal_x_flip:
                value = value.flip(-3)
            if compact:
                # Queue x-fast NIfTI transfers together before waiting for the
                # stream. No NumPy view may read a buffer while it is in flight.
                packed = value.to(dtype).permute(2, 1, 0).contiguous()
                return packed.to("cpu", non_blocking=True).permute(2, 1, 0)
            return value.to(device="cpu", dtype=dtype)

        maps = {
            "pve_csf": stage(result.pve[0], torch.float32),
            "pve_gm": stage(result.pve[1], torch.float32),
            "pve_wm": stage(result.pve[2], torch.float32),
            "hard_segmentation": stage(result.hard_segmentation, torch.int32),
            "pve_segmentation": stage(result.pve_segmentation, torch.int32),
            "mixel_type": stage(result.mixel_type, torch.int32),
            "bias_field": stage(result.bias_field, torch.float32),
            "restored": stage(result.restored, torch.float32),
        }
        if compact:
            torch.cuda.current_stream(self.device).synchronize()
        return FASTResult(
            **{name: new_image(value.detach().numpy(), image) for name, value in maps.items()},
            tissue_means=tuple(float(v) for v in result.tissue_means.cpu()),
            tissue_variances=tuple(float(v) for v in result.tissue_variances.cpu()),
        )


class _BiasEstimator(TorchFAST):
    """GEMS requires synchronous bias restoration on its native grid."""

    def _configuration(self):
        return FASTConfig


class _OrderedFAST(TorchFAST):
    """Keep the validated scan order and grid used by VBM and fMRI."""

    def _configuration(self):
        return _OrderedConfig


__all__ = ["FASTResult", "TorchFAST"]
