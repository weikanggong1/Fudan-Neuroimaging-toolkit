"""Check continuous and binary weights in rigid NMI independently of imaging references."""
import numpy as np
import pytest
import torch

from fnit.flirt.core import FSLNormalizedMutualInformation, TorchFLIRT
from fnit.flirt.batched import BatchedAffineCost


def _make_cost(device):
    values = torch.arange(125, device=device).reshape(5, 5, 5)
    fixed = ((values // 25) % 2).float()
    moving = ((values // 25 + 2 * (values % 5)) % 3).float()
    ref_weights = ((values % 11) / 10).float()
    mov_weights = (((values + 1) % 7) / 7).float()
    return FSLNormalizedMutualInformation(
        fixed, moving, (1.,) * 3, (1.,) * 3, bins=6, smooth_size=.25,
        reference_weight=ref_weights, moving_weight=mov_weights,
    )


def test_combined_weights_in_nmi_histogram():
    cost = _make_cost("cpu")
    # The strict cost domain omits the final plane. At grid centres all
    # three axes taper to zero on plane 0, leaving 3**3 internal samples.
    take = np.s_[1:-1, 1:-1, 1:-1]
    joint = np.zeros((6, 6))
    for a, b, w in zip(cost.reference[take].flatten(), cost.moving[take].flatten(),
                       (cost.moving_weight * cost.reference_weight)[take].flatten()):
        col = int(b) * 3
        for target in (max(0, col-1), min(5, col)):
            joint[int(a)*5, target] += float(w) / 2
    joint /= joint.sum()

    def entropy(x):
        x = x[x>0]
        return -(x*np.log(x)).sum()

    expected = -(entropy(joint.sum(0)) + entropy(joint.sum(1))) / entropy(joint)
    actual = cost(np.eye(4))
    assert actual == pytest.approx(expected, abs=2.e-6)
    assert float(BatchedAffineCost(cost)(np.eye(4))[0]) == pytest.approx(expected, abs=2.e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_weighted_nmi_fused_matches_tensor():
    from fnit.flirt._fast_cost import CudaSearchCost
    cost = _make_cost("cuda")
    batch = BatchedAffineCost(cost)
    fast = CudaSearchCost(cost)
    matrices = np.repeat(np.eye(4)[None], 3, axis=0)
    matrices[1,:3,3] = (.19, .33, -.24)
    matrices[2,:3,3] = (0., 0., 100.)
    expected = np.array([cost(m) for m in matrices])
    np.testing.assert_allclose(batch(matrices).cpu().numpy(), expected, atol=2.e-6)
    np.testing.assert_allclose(fast.host_costs(matrices), expected, atol=2.e-6)
    assert expected[2] == -1.0


def test_nmi_rejects_mismatched_weight_grid():
    import nibabel as nb
    data = np.ones((7, 7, 7), dtype=np.float32)
    image = nb.Nifti1Image(data, np.eye(4))
    weight = nb.Nifti1Image(data, np.diag([1.5, 1., 1., 1.]))
    with pytest.raises(ValueError, match="refweight"):
        TorchFLIRT(device="cpu", dof=6, cost="normmi")(image, image, refweight=weight)


def test_nmi_pyramid_keeps_filtered_weight_pair():
    from fnit.flirt.core import _RigidNMIEngine
    shape = (40, 42, 44)
    image = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    reference_weight = np.ones_like(image)
    reference_weight[:12] = 0
    engine = _RigidNMIEngine(image, image, np.eye(4), np.eye(4),
                             (1.,)*3, (1.,)*3, device="cpu", angular_search=False,
                             reference_weight=reference_weight)
    for scale in (4, 2, 1):
        engine.set_scale(scale)
        cost = engine.level.cost
        assert isinstance(cost, FSLNormalizedMutualInformation)
        assert cost.weighted
        torch.testing.assert_close(cost.reference_weight, engine.reference_weights[scale])
        assert torch.any(cost.reference_weight == 0)
        assert torch.any(cost.reference_weight > 0)

