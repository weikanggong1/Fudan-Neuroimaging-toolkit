"""Single-subject DTI registration, 1 mm skeletons and optional 2 mm maps."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from ..applywarp import TorchApplyWarp
from .tbss import TBSSConfig, TorchTBSS, _tensor_inputs

MAPS = ("FA", "MD", "MO", "L1", "L2", "L3")


def _target_paths(output, reference, target, overwrite):
    if target is None:
        return {}
    fixed = nib.load(reference)
    other = nib.load(target)
    if (other.shape != tuple((n + 1) // 2 for n in fixed.shape) or
            not np.allclose(fixed.affine @ np.diag([2, 2, 2, 1]), other.affine, atol=1e-4, rtol=0)):
        raise ValueError("2 mm reference must sample every second voxel of the 1 mm reference")
    paths = {key: output / "voxel_2mm" / (key + ".nii.gz") for key in MAPS}
    if not overwrite and any(path.exists() for path in paths.values()):
        raise FileExistsError("2 mm output exists")
    return paths


@torch.no_grad()
def FNIT_tbss_dti(maps, reference, skeleton, output_dir, *,
                  reference_2mm=None, device="cuda:0", overwrite=False):
    """Register the six tensor scalars with one FA warp and return the TBSS result."""
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("FNIT_tbss_dti requires a CUDA device")
    if set(maps) != set(MAPS):
        raise ValueError("Expected six DTI maps: FA, MD, MO, L1, L2, L3")
    output = Path(output_dir)
    fixed = nib.load(reference)
    if fixed.ndim != 3 or not np.allclose(fixed.header.get_zooms(), 1.0):
        raise ValueError("Expected a 1 mm FA reference")
    paths = _target_paths(output, reference, reference_2mm, overwrite)
    report = output / "dti_report.json"
    if report.exists() and not overwrite:
        raise FileExistsError(report)
    sources = _tensor_inputs(maps)
    torch.cuda.synchronize(device)
    started = time.perf_counter()
    data = {}
    for name in MAPS:
        image = sources[name]
        values = np.asarray(image.dataobj, dtype=np.float32)
        scalar = torch.as_tensor(values, device=device)
        if not torch.isfinite(scalar).all() or (name == "FA" and not (scalar > 0).any()):
            raise ValueError(f"invalid {name} image")
        header = image.header.copy()
        header.set_data_dtype(np.float32)
        data[name] = nib.Nifti1Image(values, image.affine, header)
    del scalar
    config = TBSSConfig(tensor_only=True, cuda_masks=True, oxford_roi=True)
    result = TorchTBSS(device=device, config=config).run(
        data, reference, skeleton, output_dir=output, overwrite=overwrite)
    torch.cuda.synchronize(device)
    registered = time.perf_counter()
    if paths:
        # This second grid samples the native scalars directly. The 1 mm
        # skeleton uses the eroded FA, while this map retains native FA support.
        plan = TorchApplyWarp(device=device).prepare(
            data["FA"], reference_2mm, warp=result.coefficients,
            interpolation="trilinear", warp_convention="relative")
        (output / "voxel_2mm").mkdir(exist_ok=True)
        for name, path in paths.items():
            image = plan.apply(data[name], output_dtype="float").image
            nib.save(image, path)
        torch.cuda.synchronize(device)
    end = time.perf_counter()
    report.write_text(json.dumps({
        "maps": list(MAPS), "device": str(device),
        "registration_and_skeleton_seconds": registered - started,
        "voxel_2mm_seconds": end - registered if paths else None,
        "total_seconds": end - started,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "extra_grid_mm": 2 if paths else None,
    }, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in MAPS:
        parser.add_argument("--" + name.lower(), type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--skeleton", type=Path, required=True)
    parser.add_argument("--reference-2mm", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--overwrite", action="store_true")
    options = vars(parser.parse_args(argv))
    maps = {key: options.pop(key.lower()) for key in MAPS}
    FNIT_tbss_dti(maps, **options)


if __name__ == "__main__":
    main()
