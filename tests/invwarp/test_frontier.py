"""Audit packed frontiers, including a stalled layer and FSL's low-face asymmetry."""
import itertools

import torch
import pytest

from fnit.invwarp._simplex import _complete


def _oracle(offset, outside, valid, shape):
    values = offset.clone().reshape(*shape, 3)
    ready = valid.clone().reshape(shape)
    pending = outside.clone().reshape(shape)
    layers = 0
    while pending.any():
        updates = []
        for site in itertools.product(*(range(n) for n in shape)):
            if not pending[site]:
                continue
            total = values.new_zeros(3)
            count = 0
            for axis in range(3):
                for shift in (-1, 1):
                    other = list(site)
                    other[axis] += shift
                    if shift < 0 and other[axis] <= 0:
                        continue
                    if other[axis] < shape[axis] and ready[tuple(other)]:
                        count += 1
                        total += values[tuple(other)]
            if count:
                updates.append((site, total / count))
        if not updates:
            break
        for site, value in updates:
            values[site] = value
            ready[site] = True
            pending[site] = False
        layers += 1
    return values.flatten(0, 2), int(pending.sum()), layers


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"))])
@pytest.mark.parametrize("shape,seed", [((7, 6, 5), 33), ((2, 4, 1), 0), ((19, 1, 1), 1),
                                        ((9, 2, 3), 2), ((5, 4, 3), 3)])
def test_frontier_matches_layer_reference(device, shape, seed):
    gen = torch.Generator().manual_seed(seed)
    values = torch.randn((*shape, 3), dtype=torch.float64, generator=gen)
    outside = torch.rand(shape, generator=gen) < .87
    ready = ~outside
    if seed == 0:
        ready.zero_()
    if seed == 1:
        ready.zero_()
        ready[-1] = True
        outside = ~ready
    if seed == 2:
        outside.zero_()
    if seed == 3:
        ready[:2] = False
        outside[:2] = False
    result, left, layers = _oracle(values, outside, ready, shape)
    if device == "cuda":
        from fnit.invwarp._simplex_cuda import complete, available
        if not available:
            pytest.skip("Triton unavailable")
    else:
        complete = _complete
    x, count, passes = complete(values.reshape(-1, 3).to(device), outside.reshape(-1).to(device),
                                ready.reshape(-1).to(device), shape)
    assert int(count) == left and passes == layers
    torch.testing.assert_close(x.cpu(), result, atol=1e-15, rtol=1e-15)
