"""Original-grid five-level extension of the standard split-DWI comparison."""

from functools import partial

import nibabel as nib
import numpy as np
from validation.standard.anatomy import digest
from validation.standard.inputs import foreground


def halves(b, gradients):
    if (
        b.ndim != 1
        or gradients.shape != (3, b.size)
        or not np.isfinite(gradients).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("Invalid diffusion gradients")
    low, high = np.flatnonzero(b < 50), np.flatnonzero(b >= 50)
    groups = []
    for k in (0, 1):
        i = np.r_[low[k::2], high[k::2]]
        x, y, z = gradients[:, i]
        design = np.vstack(
            [np.stack([x * x, x * y, x * z, y * y, y * z, z * z]) * b[i], np.ones(len(i))]
        )
        if not len(low[k::2]) or np.linalg.matrix_rank(design) != 7:
            raise ValueError("Insufficient independent diffusion directions")
        groups.append(i)
    if not np.array_equal(np.sort(np.concatenate(groups)), np.arange(b.size)):
        raise ValueError("Non-disjoint split")
    return groups


def native_pair(inputs, folder, device, record, threads, *, expected_frames=71):
    from fnit import FNIT_dtifit, FNIT_mmorf
    from fnit.mmorf import MMORFConfig

    image = nib.load(inputs["dwi"])
    b = np.loadtxt(inputs["bval"]).ravel()
    g = np.loadtxt(inputs["bvec"])
    if image.ndim != 4 or b.size != image.shape[-1] or b.size != expected_frames:
        raise ValueError("Unexpected DWI frame count")
    fit = FNIT_dtifit(device=device)
    split = halves(b, g)
    files = {}
    record.update(
        input_sha256={k: digest(inputs[k]) for k in ("dwi", "bval", "bvec")},
        spatial_shape=list(image.shape[:3]),
        resolution=list(map(float, image.header.get_zooms()[:3])),
        split=[r.tolist() for r in split],
    )
    for key, idx in zip(("mov", "ref"), split):
        base = folder / key
        base.mkdir()
        chunk = np.stack(
            [np.asarray(image.dataobj[..., int(t)], dtype=np.float32) for t in idx], axis=3
        )
        avg = chunk[..., b[idx] < 50].mean(axis=-1)
        for name, data in (
            ("data", chunk),
            ("mask", foreground(avg).astype(np.uint8)),
            ("b0", avg),
        ):
            nib.save(nib.Nifti1Image(data, image.affine), base / (name + ".nii"))
        np.savetxt(base / "bval", b[None, idx])
        np.savetxt(base / "bvec", g[:, idx])
        del chunk
        res = fit(base / "data.nii", base / "mask.nii", base / "bvec", base / "bval")
        nib.save(res.maps["tensor"], base / "tensor.nii")
        del res
        for role, file in (("scalar", "b0.nii"), ("tensor", "tensor.nii")):
            files[key, role] = base / file
    record["shared_sha256"] = {str(v.relative_to(folder)): digest(v) for v in files.values()}
    matrix = folder / "identity.mat"
    np.savetxt(matrix, np.eye(4))
    config = MMORFConfig()
    if config.warp_resolution_mm != (32.0, 32.0, 16.0, 8.0, 4.0) or config.iterations != (5,) * 5:
        raise ValueError("Verify the five-level protocol against the installed solver")
    output = folder / "fnit"
    candidate = partial(
        FNIT_mmorf,
        moving_scalar=files["mov", "scalar"],
        reference_scalar=files["ref", "scalar"],
        moving_tensor=files["mov", "tensor"],
        reference_tensor=files["ref", "tensor"],
        auto_linear=False,
        output_dir=output,
        config=config,
        device=device,
    )
    # Match scalar and tensor weights, masks, samples and grid on both sides.
    argv = [
        "mmorf_cpu",
        "--num_threads",
        threads,
        "--img_warp_space",
        files["ref", "scalar"],
        "--warp_res_init",
        "32",
        "--warp_scaling",
        1,
        1,
        2,
        2,
        2,
        "--lambda_reg",
        *config.regularization,
        "--optimiser_lowres",
        "SCG",
        "--optimiser_hires",
        "SCG",
        "--optimiser_max_it_lowres",
        5,
        "--optimiser_max_it_hires",
        5,
        "--hires",
        6,
        "--use_implicit_mask",
        0,
        "--estimate_bias",
        0,
        "--bias_res_init",
        32,
        "--lambda_bias_reg",
        *(["1e9"] * 5),
        "--warp_out",
        folder / "native_warp",
        "--jac_det_out",
        folder / "native_jacobian",
    ]
    for role in ("scalar", "tensor"):
        argv.extend(["--lambda_" + role, *([1] * 5)])
        for side in ("mov", "ref"):
            s = side + "_" + role
            p = files[side, role]
            argv.extend(
                [
                    "--img_" + s,
                    p,
                    "--aff_" + s,
                    matrix,
                    "--mask_" + s,
                    p.with_name("mask.nii"),
                    "--use_mask_" + s,
                    *([0] * 5),
                    "--fwhm_" + s,
                    *config.smoothing_mm,
                ]
            )
    pairs = [
        ("displacement_mm", output / "mmorf_warp.nii.gz", folder / "native_warp.nii", "field"),
        ("jacobian", output / "mmorf_jacobian.nii.gz", folder / "native_jacobian.nii", "image"),
    ]
    return (
        list(map(str, argv)),
        candidate,
        pairs + [(k + "_foreground", a, b, typ, folder / "ref/mask.nii") for k, a, b, typ in pairs],
    )
