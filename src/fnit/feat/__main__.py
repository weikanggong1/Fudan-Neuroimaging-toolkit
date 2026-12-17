"""Optional BOLD reference and intensity calibration."""
import argparse
import json
from pathlib import Path
import nibabel as nb
import numpy as np
import torch


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("reference", "scale"))
    parser.add_argument("--input", type=Path, required=True, help="4D BOLD NIfTI")
    parser.add_argument("--out", type=Path, required=True, help="New output folder")
    parser.add_argument("--device", default="cuda:0")
    opts = parser.parse_args(argv)
    device = torch.device(opts.device)
    if device.type != "cuda":
        parser.error("This workflow uses CUDA.")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    image = nb.load(opts.input)
    if image.ndim != 4:
        parser.error("Provide a 4D series.")
    with torch.cuda.device(device), torch.no_grad():
        if opts.step == "reference":
            from .motion_reference import motion_reference
            reference, metadata, motion = motion_reference(image, device=device)
            opts.out.mkdir(exist_ok=False, parents=True)
            nb.save(reference, opts.out / "reference.nii.gz")
            np.savetxt(opts.out / "motion.par", motion, fmt="%.12g")
        else:
            from .feat_scaling import feat_scaling
            data = torch.as_tensor(np.ascontiguousarray(image.dataobj, dtype=np.float32), device=device)
            metadata, bet, strict = feat_scaling(data, image.affine)
            opts.out.mkdir(exist_ok=False, parents=True)
            for name, mask in (("bet_mask", bet), ("strict", strict)):
                result = nb.Nifti1Image(mask.byte().cpu().numpy(), image.affine)
                nb.save(result, opts.out / (name + ".nii.gz"))
            header = image.header.copy()
            header.set_data_dtype(np.float32)
            header.set_slope_inter(1., 0.)
            scaled = data * metadata["multiplier"]
            nb.save(nb.Nifti1Image(scaled.cpu().numpy(), image.affine, header), opts.out / "scaled.nii.gz")
        (opts.out / "qc.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

