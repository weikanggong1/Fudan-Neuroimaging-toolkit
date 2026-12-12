"""Cross-check default CUDA FLIRT against the tensor implementation."""
import numpy as np
import pytest
import torch

from fnit.flirt import TorchFLIRT
from fnit.flirt.cli import build_parser
from fnit.flirt.core import (FSLCorrelationRatio, FSLNormalizedMutualInformation,
                             _robust_limits, _resample_output)


def test_cuda_alias_rejects_cpu_and_cli_defaults_to_auto():
    options = ["-in", "in.nii", "-ref", "ref.nii", "-omat", "out.mat"]
    assert build_parser().parse_args(options).execution == "auto"
    with pytest.raises(ValueError, match="CUDA"):
        TorchFLIRT(device="cpu", execution="cuda_fast")
    args = build_parser().parse_args(
        options + ["--execution", "cuda_fast"]
    )
    assert args.execution == "cuda_fast"


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@cuda
@pytest.mark.parametrize("variant", ["small", "large", "nmi", "weighted"])
@pytest.mark.parametrize("limit", [2, 8])
def test_fast_cost_batch_boundaries(variant, limit):
    pytest.importorskip("triton")
    from fnit.flirt._fast_cost import CudaSearchCost
    from fnit.flirt.batched import BatchedAffineCost

    shape = (81, 83, 79) if variant == "large" else (29, 32, 25)
    rng = np.random.default_rng(2026)
    image = torch.as_tensor(rng.random(shape, dtype=np.float32), device="cuda")
    ref = image.clone()
    ref[:shape[0]//2] = 0
    spacing = (1.25, 1.5, 2.)
    kind = FSLNormalizedMutualInformation if variant == "nmi" else FSLCorrelationRatio
    kwargs = {"moving_weight": image} if variant == "weighted" else {}
    cost = kind(ref, image, spacing, spacing, bins=64, **kwargs)
    base = BatchedAffineCost(cost, max_batch_size=limit)
    fast = CudaSearchCost(cost, max_batch_size=limit)
    affines = np.repeat(np.eye(4)[None], 7, axis=0)
    affines[:, :3, 3] = rng.normal(size=(7, 3))
    assert fast.host_costs(affines[:0]).shape == (0,)
    for n in [3, 1, 7, 2, 3]:
        inputs = affines[-n:]
        expected = base(inputs).cpu().numpy()
        result = fast.host_costs(inputs)
        atol = 1e-5 if variant == "large" else 1e-6
        np.testing.assert_allclose(result, expected, rtol=0, atol=atol)


@cuda
def test_clamp_and_resampling_preserve_values_and_background():
    pytest.importorskip("triton")
    rng = np.random.default_rng(425)
    image = rng.integers(-10, 4096, (33, 26, 31)).astype(np.float32)
    for volume in [image, np.zeros_like(image), np.where(image < 4070, 0, image)]:
        assert _robust_limits(torch.as_tensor(volume, device="cuda")) == _robust_limits(volume)
    matrix = np.eye(4)
    matrix[:3, 3] = [0.42, -0.35, -3.0]
    for transform in [np.eye(4), matrix]:
        args = (image, image.shape, np.eye(4), np.eye(4), transform, (1.,)*3, (1.,)*3, "cuda")
        torch.testing.assert_close(_resample_output(*args).cpu(),
                                   _resample_output(*args[:-1], "cpu"), rtol=0, atol=0)


@cuda
def test_applyxfm_default_uses_fused_cuda_and_preserves_grid():
    import nibabel as nib

    image = nib.Nifti1Image(np.arange(9*13*17, dtype="f").reshape(9, 13, 17), np.eye(4))
    for name in ("auto", "batched", "reference", "cuda_fast"):
        result = TorchFLIRT(device="cuda", execution=name).applyxfm(image, image, init=np.eye(4))
        assert result.qc["execution"] == "cuda_fast"
        np.testing.assert_array_equal(np.asarray(result.moved.dataobj), np.asarray(image.dataobj))
