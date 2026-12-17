"""Small contract checks. Numerical accuracy is evaluated on the real standard data."""
from pathlib import Path
import os
import numpy as np
import nibabel as nb
import pytest
import torch


def test_public_helpers():
    from fnit.feat import feat_scaling, motion_reference
    assert callable(feat_scaling) and callable(motion_reference)


def test_masked_order_statistic():
    from fnit.feat.feat_scaling import _percentile
    signal = torch.tensor([-8., -2., 2., 4., 8., 22.])
    assert _percentile(signal, .5) == 4.
    assert _percentile(signal, .5, zero_count=7) == 0.
    assert _percentile(signal, .02, zero_count=7) == -8.
    assert _percentile(signal, .98, zero_count=7) == 22.


def test_reject_short_run():
    from fnit.feat import motion_reference
    with pytest.raises(ValueError, match="20"):
        motion_reference(nb.Nifti1Image(np.zeros((2,2,2,12), np.float32),np.eye(4)))


@pytest.mark.skipif(not os.environ.get("FNIT_BOLD_INPUT") or not torch.cuda.is_available(),
                    reason="Use an installed CUDA environment and a real 4D BOLD acquisition")
def test_geometry_and_scale():
    from fnit.feat import feat_scaling, motion_reference, grand_mean_scale
    image = nb.load(os.environ["FNIT_BOLD_INPUT"])
    reference, info, trace = motion_reference(image)
    assert reference.shape == image.shape[:3] and np.allclose(reference.affine, image.affine)
    assert trace.shape == (20,6) and np.isfinite(trace).all()
    assert info["reference_anchor_1based"] in info["reference_volumes_1based"]
    raw = np.ascontiguousarray(image.dataobj, dtype=np.float32)
    values, brain, strict = feat_scaling(torch.as_tensor(raw, device="cuda"), image.affine)
    assert strict.shape == brain.shape == image.shape[:3]
    assert not bool((strict & ~brain).any())
    _, factor = grand_mean_scale(raw, strict.cpu().numpy())
    assert values["multiplier"] == factor


@pytest.mark.skipif(not os.environ.get("FNIT_RIGID_PAIR"), reason="Supply a real mean EPI and T1w")
def test_rigid_cli_and_public(tmp_path):
    from fnit import FNIT_flirt
    image, target = os.environ["FNIT_RIGID_PAIR"].split(os.pathsep)
    product = FNIT_flirt(image,target,dof=6,cost="corratio",device="cuda:0",
                         output=tmp_path/"image.nii.gz",omat=tmp_path/"matrix.mat")
    matrix = np.loadtxt(tmp_path/"matrix.mat")
    assert np.isclose(np.linalg.det(matrix[:3,:3]), 1., atol=1e-5)
    assert np.allclose(matrix, product.matrix, atol=1e-5)
    assert nb.load(tmp_path/"image.nii.gz").shape == nb.load(target).shape

