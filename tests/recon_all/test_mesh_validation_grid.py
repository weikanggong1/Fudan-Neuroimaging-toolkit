"""Check the acceleration against the ordered CPU predicate on adversarial inputs."""
import numpy as np
import pytest
import torch

from fnit.recon_all.mesh_validation_grid import _grid_pairs, mark_mesh_intersections
from fnit.recon_all.mris_remove_intersection_python import mark_intersections


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_conservative_grid(device):
    base = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]])
    rng = np.random.default_rng(71)
    for shift in [0., -2.5, 12.9999999]:
        triangles = np.array([base, base+[0, 0, 1.e-8], base+[0, 0, 2.e-5],
                              base+[1, 0, 0], base+[-1, 0, 0],
                              [[.2, .2, -1], [.2, .2, 1], [.7, .2, 0]],
                              *rng.uniform(-1., 1., (17, 3, 3))]) + shift
        v = triangles.reshape(-1, 3)
        f = np.vstack((np.arange(len(v)).reshape(-1, 3), [0, 2, 4]))
        pairs = _grid_pairs(v[f], f, device=device, block_size=71)
        assert len(pairs) == len(set(map(tuple, pairs))) and (pairs[:, 0] < pairs[:, 1]).all()
        for target, actual in zip(mark_intersections(v, f), mark_mesh_intersections(v, f, device=device)):
            np.testing.assert_array_equal(target, actual)


def test_no_pairs_and_bad_coordinates():
    t = np.eye(3, dtype=float)[None]
    f = np.arange(3).reshape(1, 3)
    assert not _grid_pairs(t, f, device="cpu").size
    t[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        _grid_pairs(t, f, device="cpu")
