"""Focused invariants of the 1 mm T1 affine initialization."""
import nibabel as nb
import numpy as np
import pytest
import torch

from fnit.flirt.core import TorchFLIRT
from fnit.head_fnit.engine.src.t1_affine import _mesh_tanh, initialize, to_iso


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Requires CUDA"))])
def test_mesh_curvature_double_rounding(device):
    # Scalar libm anchors on either side of |x|=1 and near saturation.
    values = [-5., -20/19, -18/19, -9/19, 0., 2/19, 1., 1.11, 19., 100.]
    expected = [-.9999092042625951, -.7828273568190789, -.7385893590022653,
                -.4411712768290652, 0., .10487608974842189, .7615941559557649,
                .8040623914048921, .9999999999999999, 1.]
    inputs = torch.tensor(values, dtype=torch.float64, device=device)
    assert torch.equal(_mesh_tanh(inputs), inputs.new_tensor(expected))


def test_ras_grid_keeps_world_centre_and_voxels(tmp_path):
    image = np.arange(6*7*8, dtype=np.float32).reshape(6,7,8)
    matrix = np.diag([-1., 1., 1., 1.])
    source = tmp_path / "source.nii.gz"
    nb.save(nb.Nifti1Image(image, matrix), source)
    result = to_iso(source, tmp_path / "iso.nii.gz", device="cpu")
    assert nb.aff2axcodes(result.affine) == ("R", "A", "S")
    assert np.array_equal(np.asarray(result.dataobj), image[::-1])
    centre = (np.array(image.shape) - 1) / 2
    assert np.allclose(nb.affines.apply_affine(matrix, centre),
                       nb.affines.apply_affine(result.affine, centre))


def test_template_grid_checked_before_fit(tmp_path):
    image = np.ones((6, 7, 8), dtype=np.float32)
    source = nb.Nifti1Image(image, np.eye(4))
    mask = nb.Nifti1Image(image, np.diag([2., 2., 2., 1.]))
    with pytest.raises(ValueError, match="share a grid"):
        initialize(source, source, mask, tmp_path, device="cpu")


def test_flirt_search_scope():
    assert TorchFLIRT(device="cpu", search_limit_deg=25).search_limit_deg == 25
    assert TorchFLIRT(device="cpu").search_limit_deg == 90
    for limit in (0., -1., 181., float("inf"), float("nan")):
        with pytest.raises(ValueError, match="search_limit_deg"):
            TorchFLIRT(device="cpu", search_limit_deg=limit)

