"""Bitwise regression checks for per-hemisphere MSMSulc reuse."""
import math

import nibabel as nib
import numpy as np
import pytest
import torch

from fnit.msm import MSMSulcConfig, MSMSulcInputs, _affine, msmsulc as msm


DEVICES = ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))]


def _bits(x):
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    return x.tobytes()


@pytest.mark.parametrize("device", DEVICES)
def test_rigid_rejection_keeps_new_zero_and_acceptance_invalidates_probes(monkeypatch, device):
    config = MSMSulcConfig(iterations=(3, 1, 1, 1), affine_gradient_spacing=.08)
    spacing, step = config.affine_gradient_spacing, config.affine_step_size
    start = torch.eye(3, dtype=torch.float64, device=device)
    rotate = _affine._point_matmul
    matrix = _affine._source_euler_matrix
    scores = {_bits(start): 0.}

    def probes(pose, values):
        for angle, value in zip(np.eye(3) * spacing, values):
            scores[_bits(rotate(pose, matrix(angle, device)))] = value

    def trial(pose, values, zero, size, result):
        g = (np.asarray(values) - zero) / spacing
        g /= math.sqrt((g[0]*g[0] + g[1]*g[1]) + g[2]*g[2])
        delta = matrix(size * g, device)
        moved = rotate(pose, delta)
        scores[_bits(rotate(moved, delta))] = result
        return moved

    # The second probe triplet is identical. Its baseline is the negative
    # trial value, even though the trial's rotation was rejected.
    first, second = (1., 2., -.5), (-1., .2, 4.)
    probes(start, first)
    trial(start, first, 0., step, -.25)
    accepted = trial(start, first, -.25, step * .5, .75)
    probes(accepted, second)
    expected = trial(accepted, second, .75, step * .5, 1.)
    calls = []

    class Cost:
        def __init__(self, *args):
            self.vertices = start

        def evaluate_positions(self, positions):
            calls.append(_bits(positions))
            return scores[calls[-1]]

    monkeypatch.setattr(_affine, "_RigidCost", Cost)
    rotation, _, report, positions = _affine._affine_initialization(
        None, None, None, None, device, config)
    assert _bits(rotation) == _bits(positions) == _bits(expected)
    assert len(calls) == len(scores) == report["cost_evaluations"] == 10
    assert report["final_best_similarity"] == 1.


def test_default_rigid_schedule_resets_rejected_probes_at_each_spacing(monkeypatch):
    class FlatCost:
        def __init__(self, *args):
            self.vertices = torch.eye(3, dtype=torch.float64)

        def evaluate_positions(self, positions):
            return 0.

    monkeypatch.setattr(_affine, "_RigidCost", FlatCost)
    _, _, report, _ = _affine._affine_initialization(
        None, None, None, None, "cpu", MSMSulcConfig())
    # At each of four spacings there are three probes and four rejected steps.
    assert report["cost_evaluations"] == 1 + 4 * (3 + 4)


@pytest.mark.parametrize("device", DEVICES)
def test_frozen_lookup_matches_fresh_warp_at_shared_edges(device):
    xyz, faces = msm._ico(2)
    edges = xyz[faces[:30, :2]].sum(1)
    edges *= 100. / np.linalg.norm(edges, axis=1, keepdims=True)
    query = np.vstack((xyz[:30], edges, np.nextafter(edges, np.inf)))
    points = torch.as_tensor(query, device=device)
    ids, weights, _ = msm.RadialSphereMap(xyz, faces, device).weights(points)
    before = _bits(ids), _bits(weights)
    for offset in (1, 3):
        moved = torch.as_tensor(np.roll(xyz, offset, axis=0), device=device)
        expected = msm._sphere_warp(points, xyz, faces, moved, device)
        actual = msm._warp_from_weights(ids, weights, moved)
        assert _bits(actual) == _bits(expected)
        assert actual.device == points.device
    assert before == (_bits(ids), _bits(weights))


@pytest.mark.parametrize("data_grid", [(2, 2, 1, 2), (1, 2, 2, 2)])
def test_repeated_levels_resample_once_per_hemisphere(tmp_path, monkeypatch, data_grid):
    xyz, faces = msm._ico(2)
    mesh = tmp_path / "sphere.surf.gii"
    nib.save(nib.GiftiImage(darrays=[
        nib.gifti.GiftiDataArray(xyz.astype(np.float32), intent=1008),
        nib.gifti.GiftiDataArray(faces.astype(np.int32), intent=1009)]), mesh)
    entries = {}
    for index, side in enumerate("LR"):
        metric = tmp_path / f"{side}.shape.gii"
        values = (xyz[:, index] + .35 * xyz[:, 2]).astype(np.float32)
        nib.save(nib.GiftiImage(darrays=[nib.gifti.GiftiDataArray(values, intent=2005)]), metric)
        entries[side] = MSMSulcInputs(mesh, mesh, metric, mesh, metric, tmp_path / "unused.mat")
    config = MSMSulcConfig(data_grid=data_grid, sampling_grid=(1, 2, 2, 2),
                           control_grid=(1, 1, 1, 1), iterations=(1, 1, 1, 1),
                           affine_gradient_spacing=.08)
    calls = []
    resample = msm._adaptive_resample

    def observe(vertices, triangles, values, grid, *args, **kwargs):
        calls.append((len(grid), _bits(values)))
        return resample(vertices, triangles, values, grid, *args, **kwargs)

    monkeypatch.setattr(msm, "_adaptive_resample", observe)
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        msm.run_msmsulc(entries, tmp_path / "output", device="cpu", config=config,
                        parallel=False, cpu_threads=1)
    finally:
        torch.set_num_threads(old)
    expected = []
    for side in "LR":
        values = nib.load(entries[side].native_sulc).darrays[0].data.astype(np.float64)
        for level in dict.fromkeys(data_grid):
            expected.extend([(10 * 4**level + 2, _bits(values))] * 2)
    assert calls == expected
