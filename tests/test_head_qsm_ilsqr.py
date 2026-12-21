"""Regression checks for dipole inversion. Performance data come from real scans."""
import itertools

import torch

from fnit.head_qsm import dipole as solver


def test_oblique_nyquist_matches_full_fourier_transform():
    x = torch.randn(18, 20, 16, generator=torch.Generator().manual_seed(123))
    spacing = (.7, 1., 3.)
    direction = (0., .6, .8)
    axes = [torch.fft.fftfreq(n, d=v, dtype=torch.float64)
            for n, v in zip(x.shape, spacing)]
    k = torch.meshgrid(*axes, indexing="ij")
    k2 = sum(a.square() for a in k)
    d = 1 / 3 - sum(a * b for a, b in zip(k, direction)).square() / k2
    d[0, 0, 0] = 0.
    expected = torch.fft.ifftn(torch.fft.fftn(x.double()) * d).real
    transfer, _ = solver._dipole(x.shape, spacing, direction, x)
    torch.testing.assert_close(solver._filter(x, transfer), expected.float(),
                               rtol=2.e-5, atol=2.e-6)


def test_fastqsm_against_direct_centred_spectral_convolution():
    """Reference uses all Fourier samples and 147 explicit circular shifts."""
    field = torch.randn(16, 16, 16, generator=torch.Generator().manual_seed(13))
    mask = torch.zeros_like(field, dtype=torch.bool)
    mask[2:-2, 1:-3, 3:-1] = True
    half, _ = solver._dipole(field.shape, (1., 1., 1.), (0., 0., 1.), field)
    d = torch.cat([half, half[..., 1:-1].flip(2)], dim=2)
    bins = d.abs().pow(.001)
    ranked = bins.flatten().sort().values
    lo, hi = (ranked[round(q * bins.numel()) - 1] for q in (.01, .30))
    w = ((bins - lo) / (hi - lo)).clamp(0, 1)
    offsets = [p for p in itertools.product(range(-3, 4), repeat=3)
               if sum(a * a for a in p) <= 10]
    assert len(offsets) == 147
    phase = torch.fft.fftn(torch.fft.ifftshift(field))
    spectrum = phase * d.sign()
    for _ in range(2):
        smoothed = sum(torch.roll(spectrum, p, (0, 1, 2)) for p in offsets) / 146.
        prior = torch.fft.fftshift(
            torch.fft.ifftn(w * spectrum + (1 - w) * smoothed)
        ).real * mask
        spectrum = torch.fft.fftn(torch.fft.ifftshift(prior))
    tkd = torch.fft.fftshift(torch.fft.ifftn(phase * (1 / d).clamp(-8, 8))).real
    expected = prior * (tkd * prior).sum() / prior.square().sum()
    torch.testing.assert_close(solver._fast_qsm(field, mask, half), expected,
                               rtol=2.e-5, atol=5.e-6)


def test_rejected_local_field_contributes_to_weights_not_output():
    field = torch.randn(16, 16, 16, generator=torch.Generator().manual_seed(7))
    mask = torch.ones_like(field, dtype=torch.bool)
    mask[7:9, 7:9, 7:9] = False
    options = dict(voxel_mm=(1., 1., 1.), b0_direction=(0., 0., 1.),
                   pad_mm=0., max_iter=5)
    full, _ = solver.ilsqr(field, mask, **options)
    clipped, _ = solver.ilsqr(field * mask, mask, **options)
    assert not full[~mask].any()
    assert (full[mask] - clipped[mask]).abs().max() > 1.e-3

