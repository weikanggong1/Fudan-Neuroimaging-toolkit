"""Regression tests for the float32 score used to split Dhollander tissue masks."""

import pytest
import torch

from fnit.connectome.response import _mrtrix_optimal_threshold


@pytest.mark.parametrize(
    "device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
)
@pytest.mark.parametrize("steps,expected", [(1, 3), (2, 2)])
def test_threshold_rounding_at_a_near_tie(device, steps, expected):
    # The two positive groups have almost identical point-biserial correlations.
    # One float32 step below 0.5 produces a tie after rounding, two steps do not.
    center = 0.5 - steps * 2.0**-25
    values = torch.tensor(
        [0.0, 0.0, center, 1.0, 1.0, float("nan"), 20.0],
        dtype=torch.float32,
        device=device,
    ).reshape(-1, 1, 1)
    mask = torch.ones_like(values, dtype=torch.bool)
    mask[-1] = False
    selected = values[mask & values.isfinite()]
    data = selected.double()
    indicator = torch.stack([data > 0.0, data > 0.5]).double()
    correlation = torch.corrcoef(torch.cat([data[None], indicator]))[0, 1:]
    assert correlation[0] < correlation[1]
    assert bool(correlation[0].float() == correlation[1].float()) == (steps == 1)
    split = _mrtrix_optimal_threshold(values, mask)
    assert (
        split.dtype == values.dtype
        and split.device == values.device
        and split.ndim == 0
    )
    assert int((selected >= split).sum()) == expected


def test_threshold_rejects_missing_data():
    data = torch.tensor([[[float("inf"), 1.0, float("nan")]]])
    with pytest.raises(ValueError, match="at least two finite values"):
        _mrtrix_optimal_threshold(data, torch.ones_like(data, dtype=torch.bool))


@pytest.mark.parametrize(
    "device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
)
def test_shell_means_round_once_before_signal_decay(device):
    # The exact shell mean is 256 + 3*2**-16, which rounds to 256 + 2**-14.
    # Rounding the sum after each addition can create a spurious positive SDM.
    from fnit.connectome.response import prepare_mrtrix_dhollander_sdm

    b_zero = 256 + 2**-14
    small = 2**-14
    signal = torch.tensor(
        [b_zero, 1024.0, small, small, small], dtype=torch.float32, device=device
    ).expand(2, 2, 2, 5)
    gradients = torch.zeros((5, 4), device=device)
    gradients[1:, 3] = 1000
    shells = torch.tensor([0.0, 1000.0], device=device)
    mask = torch.ones(signal.shape[:3], dtype=torch.bool, device=device)
    eroded, safe, score = prepare_mrtrix_dhollander_sdm(
        signal, gradients, shells, mask, erosion_passes=0
    )
    assert eroded.all()
    assert not safe.any()
    assert score.dtype == torch.float32
    assert torch.count_nonzero(score) == 0
