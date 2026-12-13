"""Check the CUDA white-matter stages against FNIT's scalar implementation."""

from pathlib import Path
import os

import nibabel as nib
import numpy as np
import pytest
import torch

from fnit.recon_all import mesh_wm_gpu as gpu
from fnit.recon_all import mri_segment as cpu


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_device_rejected_before_loading(tmp_path):
    with pytest.raises(ValueError, match="cuda:N"):
        gpu.run_wm(tmp_path, "cpu")


@cuda
def test_border_and_gradient_same_input():
    # Compact unit fixture. Keep all ambiguous points inside the full 17³ window.
    image = torch.zeros((33, 35, 37), dtype=torch.uint8)
    i, j, k = torch.meshgrid(torch.arange(13), torch.arange(15), torch.arange(17), indexing="ij")
    image[10:-10, 10:-10, 10:-10] = (63+(i*9+j*5+k*7)%55).byte()
    labels = cpu.intensity_segmentation(image, wm_low=78., wm_hi=125., gray_hi=89.)
    med = cpu.median_curve_segmentation(image, labels, gray_hi=89., wm_low=78.)
    border = cpu.reclassify_border(image, med, wm_low=73., gray_hi=89.)
    masked = cpu.mask_white_labels(image, border)
    reference = cpu.remove_wrong_direction(masked, low=73., high=89.)
    state = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        gmed = gpu._median_planes(image.cuda(), labels.cuda(), 78., 89.)
        assert torch.equal(gmed.cpu(), med)
        assert torch.equal(gpu._border_refine(image.cuda(), gmed, 73., 89.).cpu(), border)
        assert torch.equal(gpu._direction_filter(masked.cuda(), 73., 89.).cpu(), reference)
    finally:
        torch.use_deterministic_algorithms(state, warn_only=warn)


@cuda
def test_no_ambiguous_label():
    image = torch.zeros((23, 24, 25), device="cuda", dtype=torch.uint8)
    labels = torch.ones_like(image)
    assert torch.equal(gpu._median_planes(image, labels, 78., 89.), labels)
    assert torch.equal(gpu._border_refine(image, labels, 73., 89.), labels)
    assert torch.equal(gpu._direction_filter(image, 73., 89.), image)


@cuda
def test_real_replay():
    root = os.environ.get("FNIT_WM_SUBJECT")
    if not root:
        pytest.skip("set FNIT_WM_SUBJECT to an existing FNIT subject")
    path = Path(root)/"mri"/"antsdn.brain.mgz"
    x = torch.as_tensor(np.asarray(nib.load(path).dataobj, dtype=np.uint8), device="cuda")
    seg = nib.load(Path(root)/"mri"/"aseg.presurf.mgz")
    aseg = torch.as_tensor(np.asarray(seg.dataobj, dtype=np.int32), device="cuda")
    first, stats = gpu._segment(x, aseg)
    second, again = gpu._segment(x, aseg)
    assert torch.equal(first, second) and stats == again
    assert first.dtype == torch.uint8 and first.device == x.device and first.shape == x.shape
    assert bool((first >= 5).any())
