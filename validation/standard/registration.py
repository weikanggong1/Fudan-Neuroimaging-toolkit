"""Paired native/FNIT registration jobs. Each job owns its derived inputs."""

from functools import partial

import nibabel as nib
import numpy as np


def _header_chain(inputs, out):
    """Use the actual image headers as a fixed, independently reusable transform."""
    from fnit.flirt import voxel_to_fsl_scaled_mm, world_to_flirt_affine

    t1, b0, bold = (nib.load(inputs[key]) for key in ("t1", "b0", "bold_mean"))
    if any(img.ndim != 3 for img in (t1, b0, bold)):
        raise ValueError("T1, b0 and BOLD mean must be three-dimensional")

    def forward(source, target):
        return world_to_flirt_affine(
            np.eye(4), source.affine, target.affine, source.shape, target.shape,
            source.header.get_zooms(), target.header.get_zooms(),
        )

    # T1 -> b0 is a FLIRT matrix. Store b0 -> BOLD as relative pull vectors,
    # in FSL scaled mm on the BOLD grid. No registration result is reused.
    premat = out / "t1_to_b0.mat"
    np.savetxt(premat, forward(t1, b0), fmt="%.16g")
    scaled = voxel_to_fsl_scaled_mm(bold.affine, bold.shape, bold.header.get_zooms())
    displacement = (forward(bold, b0) - np.eye(4)) @ scaled
    voxels = np.indices(bold.shape, dtype=np.float64).reshape(3, -1)
    values = displacement[:3, :3] @ voxels + displacement[:3, 3:]
    image = nib.Nifti1Image(values.T.reshape(*bold.shape, 3).astype(np.float32),
                           bold.affine, bold.header.copy())
    image.set_data_dtype(np.float32)
    image.header["intent_code"] = 2006
    warp = out / "b0_to_bold.nii"
    nib.save(image, warp)
    return premat, warp


def _fnirt_inputs(path, out):
    """Keep the moving frame out of its reference mean."""
    series = nib.load(path)
    if series.ndim != 4 or series.shape[-1] < 2:
        raise ValueError("FNIRT needs at least two real BOLD volumes")
    data = series.get_fdata(dtype=np.float32)
    moving, fixed = out / "first.nii", out / "remaining_mean.nii"
    for volume, target in ((data[..., 0], moving), (data[..., 1:].mean(axis=3), fixed)):
        image = nib.Nifti1Image(volume, series.affine, series.header.copy())
        image.set_data_dtype(np.float32)
        nib.save(image, target)
    return moving, fixed


def build(name, inputs, out, device):
    """Return native argv, a zero-argument FNIT job and paired output descriptors."""
    import fnit

    function = getattr(fnit, name)
    candidate, ref = out / "fnit.nii", out / "native.nii"
    pairs = [("warped", candidate, ref, "image")]
    if name == "FNIT_flirt":
        moving, fixed = inputs["bold_mean"], inputs["t1"]
        mat, ref_mat = out / "fnit.mat", out / "native.mat"
        argv = ["flirt", "-in", moving, "-ref", fixed, "-dof", "6", "-cost", "normmi",
                "-out", ref, "-omat", ref_mat]
        run = partial(function, input=moving, reference=fixed, dof=6, cost="normmi",
                      output=candidate, omat=mat, device=device, overwrite=True)
        pairs.append(("affine", mat, ref_mat, "matrix"))
    elif name == "FNIT_mcflirt":
        moving = inputs["bold_short"]
        argv = ["mcflirt", "-in", moving, "-out", out / "native", "-plots", "-stages", "3"]

        def run():
            function(device=device).run(input_bold=moving, stages=3, plots=True,
                                        output=candidate, overwrite=True)

        pairs.append(("motion", out / "fnit.par", out / "native.par", "matrix"))
    elif name == "FNIT_fnirt":
        moving, fixed = _fnirt_inputs(inputs["bold_short"], out)
        jac, ref_jac = out / "fnit_jac.nii", out / "native_jac.nii"
        argv = ["fnirt", f"--in={moving}", f"--ref={fixed}", f"--iout={ref}",
                f"--cout={out / 'native_coeff.nii'}", f"--jout={ref_jac}",
                f"--logout={out / 'native_fnirt.log'}"]
        run = partial(function, input=moving, reference=fixed, config="default",
                      cout=out / "fnit_coeff.nii", iout=candidate, jout=jac,
                      device=device, overwrite=True)
        pairs.append(("jacobian", jac, ref_jac, "image"))
    elif name in ("FNIT_applywarp", "FNIT_convertwarp", "FNIT_invwarp"):
        premat, warp = _header_chain(inputs, out)
        fixed = inputs["b0"] if name == "FNIT_invwarp" else inputs["bold_mean"]
        argv = [name.removeprefix("FNIT_"), f"--ref={fixed}", f"--out={ref}", "--rel"]
        kwargs = dict(reference=fixed, warp_convention="relative", device=device)
        if name == "FNIT_applywarp":
            argv += [f"--in={inputs['t1']}", f"--warp={warp}", f"--premat={premat}",
                     "--interp=trilinear", "--datatype=float"]
            kwargs.update(input=inputs["t1"], warp=warp, premat=premat,
                          interpolation="trilinear", output_dtype="float32")
        else:
            pairs = [("displacement_mm", candidate, ref, "field")]
            kwargs.update(output_convention="relative")
            if name == "FNIT_convertwarp":
                argv += [f"--warp1={warp}", f"--premat={premat}", "--relout"]
                kwargs.update(warp1=warp, premat=premat)
            else:
                argv.append(f"--warp={warp}")
                kwargs.update(warp=warp, iterations=30, tolerance_mm=0.01)

        def run():
            function(**kwargs).save(candidate)

    else:
        raise ValueError(f"Unknown registration task {name}")
    return list(map(str, argv)), run, pairs
