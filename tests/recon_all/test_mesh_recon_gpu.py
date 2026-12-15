"""Boundary checks for the CUDA research profile. Real MRI results live in validation."""
import hashlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from fnit.recon_all import mesh_assets
from fnit.recon_all.mesh_deform_gpu import normals, ras
from fnit.recon_all.mesh_recon_gpu import run_mesh_recon


def test_lia_voxel_to_surface_ras():
    # LIA voxel (i,j,k) corresponds to (128-i,k-128,128-j) in tkReg RAS.
    axes = torch.zeros(256, 256, 256, dtype=torch.uint8)
    axes[19, 34, 52] = 1
    xyz = torch.nonzero(ras(axes))[0] - torch.tensor([127, 128, 127])
    assert xyz.tolist() == [109, -76, 94]


def test_asset_verification_offline(tmp_path):
    name, data = "volume.bin", b"test"
    digest = hashlib.sha256(data).hexdigest()
    with patch.object(mesh_assets, "FILES", {name: ("https://example.org/", 4, digest)}):
        with pytest.raises(FileNotFoundError):
            mesh_assets.verify_assets(tmp_path)
        (tmp_path / name).write_bytes(data)
        assert mesh_assets.verify_assets(tmp_path) == {name: digest}
        (tmp_path / name).write_bytes(b"abcd")
        with pytest.raises(ValueError, match="Unexpected asset"):
            mesh_assets.verify_assets(tmp_path)


def test_cannot_run_on_cpu(tmp_path):
    with pytest.raises(ValueError, match="CUDA device"):
        run_mesh_recon("missing.nii", tmp_path / "new", tmp_path, weights_dir=tmp_path, device="cpu")
    assert not (tmp_path / "new").exists()


def test_normals_ordered_gather_and_padding():
    # Two perpendicular triangles. An incident index equal to the face
    # count denotes an empty slot, so it must not bias boundary normals.
    vertices = torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    graph = SimpleNamespace(faces=torch.tensor([[0, 1, 2], [0, 2, 3]]),
                            incident=torch.tensor([[0, 1], [0, 2], [0, 1], [1, 2]]))
    expected = torch.tensor([[1., 0., 1.], [0., 0., 1.], [1., 0., 1.], [1., 0., 0.]])
    expected = torch.nn.functional.normalize(expected, dim=-1)
    torch.testing.assert_close(normals(vertices, graph), expected)
    torch.testing.assert_close(normals(vertices.expand(2, -1, -1), graph),
                               expected.expand(2, -1, -1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_collision_empty_and_inside():
    from fnit.recon_all.mesh_collisions_gpu import Grid
    x = torch.tensor([[1., 1., 1.], [2., 1., 1.], [1., 2., 1.]], device="cuda")
    grid = Grid(x, torch.tensor([[0, 1, 2]], device=x.device))
    a = x.new_tensor([[1.1, 1.1, 0.], [1.8, 1.8, 0.], [2., 2., 0.]])
    b = a + x.new_tensor([0., 0., 2.])
    ids = torch.tensor([[0, 1]] * 3, device=x.device)
    distances, hit = grid.query(a, b, ids, edge=True, same=False)
    assert hit.all()
    assert torch.allclose(distances, distances.new_tensor([.5, 1., 1.]))
    distances, hit = grid.query(a, b, ids, edge=True)
    assert not hit.any() and (distances == 1).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_denoise_borders():
    from fnit.recon_all.ants_denoise_core import denoise_array
    from fnit.recon_all.ants_denoise_triton import denoise_tensor
    from fnit.recon_all.ants_denoise_python import _to_uchar
    import numpy as np
    data = np.random.default_rng(771).integers(0, 256, (19, 17, 21), dtype=np.uint8)
    data[1:4] = 0
    result = denoise_tensor(torch.as_tensor(data, device="cuda")).cpu().numpy()
    np.testing.assert_array_equal(_to_uchar(result), _to_uchar(denoise_array(data)))
