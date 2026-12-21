"""Echo-model identities. Benchmarks in docs/head_qsm use real data."""
import pytest
import torch

from fnit.head_qsm.field import _components, _quality_filter, field_estimate


def test_ge_intercept_polarity_and_wraps():
    mask = torch.ones((13, 15, 11), dtype=torch.bool)
    hz = torch.linspace(-60., 60., len(mask))[:, None, None].expand_as(mask)
    te = torch.tensor([.004, .009, .014])
    rad = .93 + hz[..., None] * te * (2*torch.pi)
    wrapped = torch.atan2(rad.sin(), rad.cos())
    field, _, qc = field_estimate(torch.ones_like(rad), wrapped, mask, te, (1, 1, 1),
                                  1.e8, -1, ge_three_echo=True)
    assert qc["estimator"] == "linear_with_intercept"
    torch.testing.assert_close(field, -hz*10, atol=.002, rtol=1.e-4)
    with pytest.raises(ValueError, match="three"):
        field_estimate(torch.ones_like(rad[..., :2]), wrapped[..., :2], mask, te[:2],
                       (1, 1, 1), 1.e8, -1, ge_three_echo=True)


def test_quality_normalizes_mask_boundaries():
    mask = torch.zeros((34, 32, 16), dtype=torch.bool)
    mask[1:30, 3:27, 4:10] = True
    phase = torch.full(mask.shape, 1.5)
    phase[~mask] = -1.4
    for old_geometry in (False, True):
        score = _quality_filter(mask, (.8, .8, 3.), old_geometry)(phase)
        torch.testing.assert_close(score, torch.ones_like(score), atol=1.e-5, rtol=0.)
    previous = mask.clone()
    mask[12, 13, 7] = False
    filled = _components(mask, 300, 50)
    assert torch.equal(previous, filled) and not mask[12, 13, 7]


def test_nonuniform_echo_spacing_is_not_averaged():
    mask = torch.ones((12, 13, 14), dtype=torch.bool)
    hz = torch.linspace(-16., 16., len(mask))[:, None, None].expand_as(mask)
    te = torch.tensor([.003, .008, .019, .035])
    phase = .5 + hz[..., None] * te * (2*torch.pi)
    field, _, info = field_estimate(torch.ones_like(phase), phase, mask, te, (1, 1, 1),
                                    1.e8, 1)
    assert info["anchor"] == "first_pair"
    assert info["estimator"] == "magnitude_squared_slope"
    torch.testing.assert_close(field, hz*10, atol=.003, rtol=1.e-4)


def test_diagonal_background_and_foreground_connectivity():
    mask = torch.zeros((11, 11, 9), dtype=torch.bool)
    mask[1:10, 1:10, 1:8] = True
    # A 26-connected diagonal passage keeps this background connected
    # to the outside. An isolated interior cavity is filled.
    for i in range(1, 5):
        mask[i, i, i] = False
    mask[7, 6, 4] = False
    expected = mask.clone()
    expected[7, 6, 4] = True
    assert torch.equal(_components(mask, 2, 1), expected)
    diagonal = torch.eye(12, dtype=torch.bool).unsqueeze(-1)
    assert torch.equal(_components(diagonal, 12, 1), diagonal)
    assert not _components(diagonal, 13, 1).any()
