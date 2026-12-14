"""Check shell-alignment interpolation at bin edges and through both tails."""
import pytest
import torch

from fnit.eddy.fsl2111_strict.shell_alignment import _soft_histogram, _torch_histogram


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='requires CUDA'))])
def test_weighted_histogram(device):
    x = torch.linspace(-100, 145, 13423, device=device)
    y = torch.sin(x) * 77
    w = torch.linspace(0, 1, len(x), device=device)
    args = (x, y, w, (-4.2, 102.75), (-49.125, 42.5), 256)
    expected = _torch_histogram(*args)
    actual = _soft_histogram(*args)
    torch.testing.assert_close(actual, expected, rtol=1e-13, atol=1e-13)
    assert actual.dtype == torch.float64
    if device == 'cuda':
        pytest.importorskip('triton')
        from fnit.eddy.fsl2111_strict._histogram_cuda import soft_histogram
        torch.testing.assert_close(soft_histogram(*args), expected, rtol=1e-13, atol=1e-13)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_cuda_histogram_extremes_stay_within_bins():
    """Check addresses directly. Invalid scans are not a quality benchmark."""
    pytest.importorskip('triton')
    from fnit.eddy.fsl2111_strict._histogram_cuda import _histogram

    x = torch.tensor([float('nan'), float('inf'), -float('inf'), 1.e38, -1.e38],
                     device='cuda', dtype=torch.float32)
    y = x.flip(0)
    # Sentinel regions around the full 256x256 histogram detect boundary writes.
    bins = 256
    guard = 1024
    storage = torch.full((bins*bins + 2*guard,), -1., dtype=torch.float64, device=x.device)
    hist = storage[guard:-guard]
    hist.zero_()
    _histogram[(1,)](x, y, torch.ones_like(x), hist, 0., 256., 0., 256., x.numel(),
                     bins, 256, enable_fp_fusion=False)
    torch.cuda.synchronize()
    assert (storage[:guard] == -1).all()
    assert (storage[-guard:] == -1).all()
    # With finite weights only the four extreme bins are touched.
    assert hist.sum().item() == len(x)
    assert int((hist[1:-1] != 0).sum()) <= 2
    assert (hist.reshape(bins,bins)[1:-1] == 0).all()
    assert (hist.reshape(bins,bins)[:,1:-1] == 0).all()
