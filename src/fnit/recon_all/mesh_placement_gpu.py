"""CUDA preparation of white and hemisphere-specific pial placement images."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F


def _dilate(mask):
    return F.max_pool3d(mask[None, None].float(), 3, 1, 1)[0, 0].bool()


@torch.inference_mode()
def placement_tensor(brain, wm):
    """GPU counterpart of prepare_placement_volume(surface='white', restore_255=True)."""
    white, labels, _ = _placement_fields(brain, wm)
    return white, labels


def _placement_fields(brain, wm):
    """Keep the pre-mask intensities for the subsequent pial pass."""
    if (not brain.is_cuda or wm.device != brain.device or brain.dtype != torch.uint8
            or wm.dtype != brain.dtype or brain.ndim != 3 or wm.shape != brain.shape):
        raise ValueError("expected matching CUDA uint8 brain and WM volumes")
    white = wm >= 5
    clipped = torch.where(white, brain.clamp_max(110), brain)
    # Replicate boundary indices for the 27-value integer sum. For maxima
    # and minima the multiplicity of a boundary value does not matter.
    padded = F.pad(white.float()[None, None], (1,) * 6, mode="replicate")
    count = F.avg_pool3d(padded, 3, 1, divisor_override=1)[0, 0]
    seed = ~white & (clipped > 125) & (count < 13)
    core = ~_dilate(~_dilate(seed))
    boundary = _dilate(core) & ~core & (clipped >= 100)
    for _ in range(3):
        core |= _dilate(core) & (clipped == 0)
    labels = boundary.byte() * 100 + core.byte() * 130
    volume = clipped.masked_fill(labels != 0, 0)
    volume.masked_fill_(brain == 255, 110)
    return volume, labels, clipped


def _pial_volumes(root, clipped, labels):
    """Apply the two MID_GRAY values to the shared bright-region mask."""
    if (clipped.ndim != 3 or clipped.shape != labels.shape or clipped.device != labels.device
            or clipped.dtype != torch.uint8 or labels.dtype != torch.uint8):
        raise ValueError("expected matching uint8 clipped brain and placement labels")
    mid = []
    for hemi in ("lh", "rh"):
        path = Path(root) / "surf" / f"autodet.gw.stats.{hemi}.dat"
        values = [row[1] for line in path.read_text().splitlines()
                  if len(row := line.split()) >= 2 and row[0] == "MID_GRAY"]
        if len(values) != 1 or not 0 <= float(values[0]) <= 255:
            raise ValueError(f"expected one valid MID_GRAY value for {hemi}")
        mid.append(int(float(values[0]) + .5))
    # The white image has already zeroed both classes and restored original
    # 255 voxels to 110. Pial samples instead start from clipped, unmasked T1.
    boundary = clipped.new_tensor(mid)[:, None, None, None]
    return torch.where(labels == 100, boundary, clipped.masked_fill(labels == 130, 255))


@torch.inference_mode()
def run_placement_images(root, device, *, return_tensor=False):
    """Write the shared wpa and final-white search volumes on the conformed MRI grid.

    Both FNIT white passes use the same image preparation. The mesh coordinates
    and annotation affect vertex placement, not this volume operation.
    """
    report, volume, _, _ = _prepare_placement_images(root, device)
    return (report, volume) if return_tensor else report


@torch.inference_mode()
def _prepare_placement_images(root, device):
    """Write both white images and retain the shared inputs for the pial profiles."""
    device = torch.device(device)
    if device.type != "cuda" or device.index is None:
        raise ValueError("white placement images require cuda:N")
    mri = Path(root) / "mri"
    outputs = [mri / f"mrisps.{name}.mgz" for name in ("wpa", "white")]
    if any(path.exists() for path in outputs):
        raise FileExistsError("refusing to overwrite placement images")
    torch.cuda.synchronize(device)
    begin = perf_counter()
    brain, wm = (nib.load(mri / f"{name}.mgz") for name in ("brain.finalsurfs", "wm"))
    if (brain.shape != wm.shape or brain.shape != (256,) * 3
            or not np.array_equal(brain.affine, wm.affine)
            or nib.aff2axcodes(brain.affine) != ("L", "I", "A")
            or tuple(brain.header.get_zooms()[:3]) != (1.0, 1.0, 1.0)
            or brain.get_data_dtype() != np.uint8 or wm.get_data_dtype() != np.uint8):
        raise ValueError("expected matching 1-mm conformed LIA uint8 brain.finalsurfs and wm")
    source, mask = [torch.as_tensor(np.array(image.dataobj), device=device).contiguous()
                    for image in (brain, wm)]
    torch.cuda.synchronize(device)
    ready = perf_counter()
    volume, labels, clipped = _placement_fields(source, mask)
    counts = torch.stack(((labels == 100).sum(), (labels == 130).sum(),
                          (source == 255).sum(), (source != volume).sum())).tolist()
    computed = perf_counter()
    image = nib.MGHImage(volume.cpu().numpy(), brain.affine, header=brain.header.copy())
    payload = gzip.compress(image.to_bytes(), compresslevel=1, mtime=0)
    for path in outputs:
        with path.open("xb") as stream:
            stream.write(payload)
    done = perf_counter()
    report = {
        "device": str(device), "shared_white_preparation": True,
        "boundary_voxels": counts[0], "bright_voxels_including_growth": counts[1],
        "restored_255_voxels": counts[2], "changed_voxels": counts[3],
        "read_seconds": ready - begin, "gpu_seconds": computed - ready,
        "write_seconds": done - computed, "total_seconds": done - begin,
    }
    return report, volume, labels, clipped


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", default="cuda:0")
    print(json.dumps(run_placement_images(**vars(parser.parse_args())), indent=2))
