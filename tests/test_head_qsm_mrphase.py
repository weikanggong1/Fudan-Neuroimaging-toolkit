"""Independent full-spectrum checks for the spectral phase Poisson solve."""
import math

import pytest
import torch

from fnit.head_qsm.field import mr_phase_unwrap


def test_mr_phase_padded_odd_anisotropic():
    phase = torch.rand((11, 16, 13), generator=torch.Generator().manual_seed(64))
    phase = (phase - .5) * (2 * math.pi)
    spacing = (.8, 1., 3.)
    pad = 4
    native = tuple(slice(pad, n + pad) for n in phase.shape)
    full = torch.zeros((20, 24, 22), dtype=torch.float64)
    full[native] = phase.double()
    k2 = sum(axis.square() for axis in torch.meshgrid(
        *(torch.fft.fftfreq(n, d=d, dtype=full.dtype) for n, d in zip(full.shape, spacing)),
        indexing="ij"))
    phasor = torch.exp(1j * full)
    divergence = (phasor.conj() * torch.fft.ifftn(torch.fft.fftn(phasor) * k2)).imag
    k2[0, 0, 0] = torch.inf
    expected = torch.fft.ifftn(torch.fft.fftn(divergence) * k2.reciprocal()).real[native]
    result = mr_phase_unwrap(phase, spacing, pad_voxels=pad)
    torch.testing.assert_close(result, expected.float(), atol=1.e-5, rtol=1.e-5)


def test_mr_phase_zero_and_common_input_errors():
    phase = torch.zeros((9, 12, 15))
    assert not mr_phase_unwrap(phase, (1., 1., 1.), pad_voxels=0).any()
    with pytest.raises(ValueError, match="voxel"):
        mr_phase_unwrap(phase, (0., 1., 1.))
    with pytest.raises(ValueError, match="pad_voxels"):
        mr_phase_unwrap(phase, (1., 1., 1.), pad_voxels=-1)
