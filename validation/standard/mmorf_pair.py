"""Paired within-scan scalar and tensor registration on real DWI split halves."""

from functools import partial
import json
import os

import nibabel as nib
import numpy as np

from .inputs import foreground


def _four_mm(image):
    """Average nonoverlapping 4 mm blocks. Keep block centres in scanner space."""
    voxel = np.array(image.header.get_zooms()[:3])
    step = np.rint(4 / voxel).astype(int)
    shape = np.array(image.shape[:3])
    if (image.ndim != 4 or (step < 1).any() or not np.allclose(step * voxel, 4.)
            or (shape % step).any()):
        raise ValueError("MMORF requires a 4D DWI divisible into 4 mm voxel blocks")
    blocks = tuple((shape // step).tolist())
    block_shape = np.column_stack((blocks, step)).ravel()
    data = np.empty((*blocks, image.shape[3]), dtype=np.float32)
    for t in range(image.shape[3]):
        volume = np.asarray(image.dataobj[..., t], dtype=np.float32)
        data[..., t] = volume.reshape(block_shape).mean(axis=(1, 3, 5))
    transform = np.diag([*step, 1.])
    transform[:3, 3] = (step - 1) / 2
    return data, image.affine @ transform


def _split(inputs, out):
    from fnit import FNIT_dtifit

    values, affine = _four_mm(nib.load(inputs["dwi"]))
    b = np.loadtxt(inputs["bval"]).ravel()
    g = np.loadtxt(inputs["bvec"])
    if values.shape[-1] != len(b) or g.shape != (3, len(b)):
        raise ValueError("DWI and gradient count differ")
    baseline, weighted = np.flatnonzero(b < 50), np.flatnonzero(b >= 50)
    fit = FNIT_dtifit(device="cpu")
    pairs, split = {}, {}
    for offset, side in enumerate(("mov", "ref")):
        b0 = baseline[offset::2]
        indices = np.r_[b0, weighted[offset::2]]
        if not len(b0) or len(indices) - len(b0) < 6:
            raise ValueError("Each MMORF half needs b0 and at least six weighted volumes")
        # A six-component tensor and a log baseline require a rank-seven design.
        x, y, z = g[:, indices]
        terms = np.stack([x*x, x*y, x*z, y*y, y*z, z*z]) * b[indices]
        if np.linalg.matrix_rank(np.vstack([terms, np.ones(len(indices))])) < 7:
            raise ValueError("A split has insufficient independent diffusion directions")
        split[side] = indices.tolist()
        base = out / side
        base.mkdir(exist_ok=True)
        mean = values[..., b0].mean(axis=-1)
        scalar = base / "b0.nii"
        tensor = base / "tensor.nii"
        nib.save(nib.Nifti1Image(mean, affine), scalar)
        nib.save(nib.Nifti1Image(foreground(mean).astype(np.uint8), affine), base / "mask.nii")
        nib.save(nib.Nifti1Image(values[..., indices], affine), base / "data.nii")
        np.savetxt(base / "bval", b[None, indices])
        np.savetxt(base / "bvec", g[:, indices])
        result = fit(base / "data.nii", base / "mask.nii", base / "bvec", base / "bval")
        nib.save(result.maps["tensor"], tensor)
        pairs[side] = (scalar, tensor)
    (out / "split.json").write_text(json.dumps(split, indent=2))
    return pairs["mov"], pairs["ref"]


def build(name, inputs, out, device):
    """Fit two tensor inputs before timing two independent MMORF solutions."""
    from fnit import FNIT_mmorf
    from fnit.mmorf import MMORFConfig

    if name != "FNIT_mmorf":
        raise KeyError(name)
    (mov, mov_tensor), (ref, ref_tensor) = _split(inputs, out)
    matrix = out / "identity.mat"
    np.savetxt(matrix, np.eye(4))
    schedule = MMORFConfig(warp_resolution_mm=(32., 32., 16.), smoothing_mm=(8., 8., 4.),
                           regularization=(4e5, .37, .31), iterations=(2, 2, 2))
    candidate = out / "fnit"
    run = partial(FNIT_mmorf, moving_scalar=mov, reference_scalar=ref,
                  moving_tensor=mov_tensor, reference_tensor=ref_tensor,
                  auto_linear=False, output_dir=candidate, config=schedule, device=device,
                  overwrite=True)
    threads = os.environ.get("FSL_NUM_THREADS", os.environ.get("OMP_NUM_THREADS", "1"))
    argv = ["mmorf_cpu", "--num_threads", threads, "--img_warp_space", ref,
            "--warp_res_init", "32",
            "--warp_scaling", "1", "1", "2", "--lambda_reg", *schedule.regularization,
            "--optimiser_lowres", "SCG", "--optimiser_max_it_lowres", schedule.iterations[0],
            "--optimiser_max_it_hires", schedule.iterations[0], "--hires", "6", "--use_implicit_mask", "0",
            "--estimate_bias", "0", "--bias_res_init", "32", "--lambda_bias_reg",
            "1e9", "1e9", "1e9", "--warp_out", out / "native_warp",
            "--jac_det_out", out / "native_jacobian"]
    for kind, moving, fixed in (("scalar", mov, ref), ("tensor", mov_tensor, ref_tensor)):
        argv.extend([f"--lambda_{kind}", "1", "1", "1"])
        for side, path in (("mov", moving), ("ref", fixed)):
            key = f"{side}_{kind}"
            argv.extend([f"--img_{key}", path, f"--aff_{key}", matrix,
                         f"--mask_{key}", path.with_name("mask.nii"),
                         f"--use_mask_{key}", "0", "0", "0",
                         f"--fwhm_{key}", *schedule.smoothing_mm])
    pairs = [("displacement_mm", candidate / "mmorf_warp.nii.gz", out / "native_warp.nii", "field"),
             ("jacobian", candidate / "mmorf_jacobian.nii.gz", out / "native_jacobian.nii", "image")]
    mask = ref.with_name("mask.nii")
    pairs += [(key + "_foreground", a, b, kind, mask) for key, a, b, kind in pairs]
    return list(map(str, argv)), run, pairs
