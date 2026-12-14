"""Parity for the packed single-contrast GEMS update, without fitting an atlas."""

import pytest
import torch

from fnit.gems.core import _em_log_prior
from fnit.gems.gaussian import (
    GaussianParameters,
    _class_posterior_from_log_prior,
    _fit_valid_gaussians,
    gaussian_log_likelihood,
    label_posterior,
    update_gaussians,
)


def test_general_update_still_casts_before_testing_finite_support():
    image = torch.tensor([1., 2., 0., float("nan"), float("inf")],
                         dtype=torch.float32).reshape(-1, 1, 1)
    weights = torch.ones((2, 5, 1, 1), dtype=torch.float64)
    actual = update_gaussians(image, weights)
    expected = _fit_valid_gaussians(torch.tensor([[1.], [2.]], dtype=weights.dtype),
                                    torch.ones((2, 2), dtype=weights.dtype))
    assert actual.means.dtype == weights.dtype
    assert torch.equal(actual.means, expected.means)
    assert torch.equal(actual.covariances, expected.covariances)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
@pytest.mark.parametrize("hyper", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_packed_voxel_order_and_em_state(device, hyper, dtype):
    def tensor(values):
        return torch.tensor(values, dtype=dtype, device=device)
    image = tensor([0., 4., 7., float("nan"), -2., 0., 5., 2., float("inf")])
    keep = torch.isfinite(image) & (image != 0)
    packed = image[keep].reshape(-1, 1, 1)
    priors = tensor([[.8, .25, .6, .5, .9], [.2, .75, .4, .5, .1], [0., 0., 0., 0., 0.]])
    prior = priors.reshape(3, -1, 1, 1)
    weights = dict(mean_hyper=tensor([3., 5., 7.]), n_hyper=tensor([1., 2., 1.])) if hyper else {}
    expected = GaussianParameters(tensor([[3.], [5.], [7.]]), tensor([[[1.]], [[3.]], [[4.]]]))
    actual = expected
    log_prior = _em_log_prior(prior, packed, actual)
    assert log_prior is not None
    for _ in range(4):
        full, cost = label_posterior(prior, gaussian_log_likelihood(packed, expected),
                                     torch.arange(3, device=device))
        post, optimized_cost = _class_posterior_from_log_prior(
            log_prior, gaussian_log_likelihood(packed, actual))
        assert torch.equal(full, post) and torch.equal(cost, optimized_cost)
        expected = update_gaussians(packed, full, **weights)
        actual = _fit_valid_gaussians(packed.reshape(-1, 1), post.reshape(3, -1), **weights)
        assert torch.equal(actual.means, expected.means)
        assert torch.equal(actual.covariances, expected.covariances)
