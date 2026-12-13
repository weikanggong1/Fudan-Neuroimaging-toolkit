"""Small numerical regressions for ordered FAST. Real timings live in validation."""

import nibabel as nib
import numpy as np
import pytest
import torch
from fnit.fast import FASTConfig, TorchFAST, algorithm, segment_t1
from fnit.fast.pipeline import _OrderedFAST
from fnit.fast import _fsl_scan as scan

cuda = pytest.mark.skipif(
    not torch.cuda.is_available() or scan.triton is None, reason="Requires CUDA and Triton"
)
SPACING = (0.75, 1.25, 1.5)


def _image():
    x, y, z = np.meshgrid(*(np.linspace(-1, 1, n) for n in (11, 13, 9)), indexing="ij")
    keep = (x * x + 1.1 * y * y + z * z < 0.91) & (x + y + z > -1.12)
    base = np.where(x < -0.26, 35.0, np.where(x < 0.22, 75.0, 120.0))
    data = base * np.exp(0.12 * x - 0.08 * y) + 1.3 * np.sin(6 * y + z)
    return np.asfortranarray(data, dtype=np.float32), keep


def test_auto_cpu_keeps_tensor_path():
    data, keep = _image()
    image, mask = torch.from_numpy(data), torch.from_numpy(keep)
    opts = {
        "init_iterations": 2,
        "bias_iterations": 0,
        "fixed_iterations": 0,
        "bias_fwhm_mm": 0,
        "pve_steps": 8,
    }
    actual = segment_t1(image, mask, SPACING, algorithm._CompactConfig(**opts))
    expected = segment_t1(image, mask, SPACING, FASTConfig(**opts))
    for field in vars(expected):
        assert torch.equal(getattr(actual, field), getattr(expected, field))


def test_cli_has_no_version_selector(monkeypatch):
    from fnit import cli

    arguments = []
    monkeypatch.setattr(cli, "_run_fast", lambda args: arguments.append(hasattr(args, "execution")))
    cli.main(["fast", "-i", "brain.nii", "-o", "prefix", "--device", "cuda"])
    assert arguments == [False]


@cuda
def test_random_stream_crosses_partial_and_power_of_two_chunks():
    from fnit.fast._cuda_random import random_raw_cuda

    counts = (0, 1, 31, 257, 4095, 4096, 4097, 4096 * 17 + 13)
    reference = scan.GlibcRandom(-1).raw(max(counts)).astype(np.int32)
    for count in counts:
        words = random_raw_cuda(count, "cuda")
        assert words.dtype == torch.int32 and words.is_cuda
        np.testing.assert_array_equal(words.cpu().numpy(), reference[:count])


def _graph(mask):
    from fnit.fast._ordered_cuda import _edges

    schedule = scan.schedule(mask, SPACING)
    ids = schedule.source_order
    xyz = tuple(t.int() for t in torch.unravel_index(ids, mask.shape))
    limit = 1 + sum(k * (n - 1) for k, n in enumerate(mask.shape, 1))
    return schedule, ids, _edges(mask, xyz, SPACING), limit


@cuda
@pytest.mark.parametrize("iterations,beta", [(1, 0.02), (5, 0.1)])
def test_sparse_tanaka_moments_and_icm_match_ordered_scans(iterations, beta):
    from fnit.fast._cuda_icm import ordered_icm
    from fnit.fast._ordered_cuda import _moments, _sweep

    rng = torch.Generator().manual_seed(871)
    shape = (7, 9, 11)
    mask = torch.rand(shape, generator=rng) < 0.39
    mask[0, 0, 0] = mask[-1, -1, -1] = True
    mask = mask.cuda()
    schedule, ids, edges, limit = _graph(mask)
    assert ids.numel() > 128 and ids.numel() % 128

    def compact(t):
        return t.flatten(1)[:, ids].contiguous()

    initial = scan.random_posteriors(schedule, scan.GlibcRandom(-1))
    energy = torch.rand((3, *shape), generator=rng).cuda() * 5
    reference = scan.tanaka(initial.clone(), energy, schedule, beta, iterations)
    result = _sweep(compact(initial), compact(energy), edges, beta, iterations, limit)
    assert torch.equal(result, compact(reference))

    values = torch.rand(shape, generator=rng).cuda() * 250
    actual = _moments(values.flatten()[ids], result)
    expected = algorithm._fsl_moments(values, reference, mask)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, atol=0, rtol=0)

    evidence = torch.rand((6, *shape), generator=rng).cuda()
    expected_labels = scan.icm(evidence, mask, schedule, 0.3)
    labels = ordered_icm(compact(evidence), edges, 0.3, limit)
    assert torch.equal(labels.long(), expected_labels.flatten()[ids])


@cuda
def test_icm_propagates_across_a_single_voxel_chain():
    from fnit.fast._cuda_icm import ordered_icm

    # Alternating neighbours change as the scan advances from a strong CSF seed.
    # Frozen successors and updated predecessors yield CSF at every position.
    mask = torch.ones((33, 1, 1), device="cuda", dtype=torch.bool)
    _, _, edges, limit = _graph(mask)
    evidence = torch.zeros((6, 33), device="cuda")
    evidence[:2] = 1
    evidence[0, ::2] = evidence[1, 1::2] = 1.1
    evidence[0, 0] = 100
    assert torch.count_nonzero(ordered_icm(evidence, edges, 0.3, limit)) == 0


@cuda
def test_compact_evidence_and_pve_all_six_mixel_types():
    from fnit.fast._cuda_pve import mixel_probabilities, partial_volumes

    values = torch.linspace(8, 170, 257, device="cuda")
    means = values.new_tensor([30, 74, 127])
    variances = values.new_tensor([81, 167, 254])
    dense = values.view(-1, 1, 1)
    mask = torch.ones_like(dense, dtype=torch.bool)
    scores = mixel_probabilities(values, means, variances)
    reference = algorithm._fsl_mixel_probabilities(dense, means, variances, mask)
    torch.testing.assert_close(scores, reference.flatten(1), atol=0, rtol=1e-6)

    labels = torch.arange(values.numel(), device="cuda", dtype=torch.int32) % 6
    for steps in (1, 19, 100):
        fractions = algorithm._fsl_fractions(steps, device=values.device)
        actual = partial_volumes(values, means, variances, labels, fractions)
        expected = algorithm._fsl_partial_volumes(
            dense, means, variances, mask, labels.view_as(mask), fractions, 8
        )
        assert torch.equal(actual, expected.flatten(1))
        assert torch.equal(actual.sum(0), torch.ones_like(values))


@cuda
@pytest.mark.parametrize("x_sign", [-1, 1])
def test_auto_nifti_preserves_grid_labels_and_partial_volumes(x_sign):
    data, keep = _image()
    affine = np.diag([x_sign * SPACING[0], *SPACING[1:], 1.0])
    affine[:3, 3] = [8.0, -4.0, 10.0]
    image = nib.Nifti1Image(data, affine)
    mask = nib.Nifti1Image(keep.astype(np.uint8), affine)
    settings = {
        "device": "cuda",
        "init_iterations": 4,
        "bias_iterations": 1,
        "fixed_iterations": 2,
        "bias_fwhm_mm": 5,
        "mean_field_iterations": 2,
    }
    actual = TorchFAST(**settings)(image, mask)
    expected = _OrderedFAST(**settings)(image, mask)
    labels = ("hard_segmentation", "pve_segmentation", "mixel_type")
    pve = ("pve_csf", "pve_gm", "pve_wm")
    for key in (*labels, *pve, "bias_field", "restored"):
        volume = getattr(actual, key)
        assert volume.shape == image.shape
        np.testing.assert_array_equal(volume.affine, image.affine)
        assert volume.get_data_dtype() == (np.int32 if key in labels else np.float32)
        result, reference = volume.dataobj, getattr(expected, key).dataobj
        if key in labels:
            np.testing.assert_array_equal(result, reference)
        else:
            np.testing.assert_allclose(result, reference, rtol=1e-6, atol=1e-7)
        assert np.all(result[~keep] == (1 if key == "bias_field" else 0))
    np.testing.assert_allclose(sum(getattr(actual, k).dataobj for k in pve), keep, atol=1e-7)


@cuda
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires two visible CUDA devices")
def test_auto_dispatch_uses_input_device_and_restores_context():
    data, keep = _image()
    with torch.cuda.device(0):
        image = torch.from_numpy(data).to("cuda:1")
        mask = torch.from_numpy(keep).to("cuda:1")
        config = algorithm._CompactConfig(
            init_iterations=3, bias_iterations=1, fixed_iterations=1, bias_fwhm_mm=0
        )
        result = segment_t1(image, mask, SPACING, config)
        assert torch.cuda.current_device() == 0
        assert all(v.device == image.device for v in vars(result).values())
        torch.testing.assert_close(result.pve.sum(0), mask.float(), rtol=0, atol=1e-7)
