"""Fixed-profile recon-all adaptive non-local-means denoising without ANTsPy."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import nibabel as nib
import numpy as np

from .ants_denoise_core import denoise_array
from .mgh_compat import save_same_dtype_mgh


def _to_uchar(values: np.ndarray) -> np.ndarray:
    """FreeSurfer ``MRIsetVoxVal`` clipping and positive half-up ``nint``."""
    return np.floor(np.clip(values, 0, 255) + 0.5).astype(np.uint8)


def denoise_volume(input_file: str | Path, output_file: str | Path, *,
                   backend: str = "numba", device: str = "cuda:0") -> dict:
    """Match ``AntsDenoiseImageFs -i brain.mgz -o antsdn.brain.mgz``."""
    started = time.perf_counter()
    source = nib.load(str(input_file))
    if not isinstance(source, nib.MGHImage) or len(source.shape) != 3:
        raise ValueError("expected a 3D MGH/MGZ image")
    if source.get_data_dtype() != np.dtype("uint8"):
        raise ValueError("the fixed brain.mgz profile requires uint8 voxels")

    if backend == "numba":
        result = _to_uchar(denoise_array(np.asarray(source.dataobj, dtype=np.uint8)))
    elif backend == "triton":
        import torch
        from .ants_denoise_triton import denoise_tensor
        target = torch.device(device)
        if target.type != "cuda" or target.index is None:
            raise ValueError("GPU denoising requires explicit cuda:N")
        image = torch.as_tensor(np.array(source.dataobj, dtype=np.uint8, copy=True), device=target)
        filtered = denoise_tensor(image)
        result = torch.floor(filtered.clamp(0, 255) + 0.5).to(torch.uint8).cpu().numpy()
    else:
        raise ValueError("denoise backend must be numba or triton")
    save_same_dtype_mgh(input_file, output_file, result)
    return {"voxels": int(result.size), "total_seconds": time.perf_counter() - started,
            "backend": backend, "device": device if backend == "triton" else "cpu"}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--i", required=True, dest="input_file")
    parser.add_argument("--o", required=True, dest="output_file")
    parser.add_argument("--backend", choices=("numba", "triton"), default="numba")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    print(denoise_volume(input_file=args.input_file, output_file=args.output_file,
                         backend=args.backend, device=args.device))


if __name__ == "__main__":
    main()
