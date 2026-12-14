"""Small shape checks, independent of the paired T1w validation."""

import pytest
import torch

from fnit.recon_all import mesh_hypos_gpu as hypos


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_sheet_support_is_bilateral_sparse_safe_and_batched(device):
    labels = torch.zeros((256,)*3, dtype=torch.int32, device=device)
    # A sparse island must survive even if its centroid is exactly at the centre.
    labels[16, 16, 16] = 3
    # A thin sheet through the centre. It occupies <1/3 of the large ball.
    labels[30:51, 30:51, 39:42] = 42
    # A dense half-space whose centroid is displaced away from the query.
    labels[70:81, 70:91, 70:91] = 3
    # A displaced thin sheet with a narrow spur reaching the candidate.
    labels[115:126, 115:126, 122:124] = 3
    labels[120, 120, 120:122] = 3
    labels[0, 0, 0] = 42
    points = torch.tensor([[16]*3, [40]*3, [80]*3, [120]*3, [0]*3], device=device)
    before = labels.clone()
    keep_out = hypos._cortical_sheet(labels, points.repeat(205, 1))
    assert keep_out.tolist() == [False, True, True, False, False]*205
    assert torch.equal(labels, before)


def test_relabel_hypos_preserves_input_and_skips_original_labels(monkeypatch):
    # Exercise the logic on CPU with a deterministic nearest-point query.
    monkeypatch.setattr(hypos, "_check_presurf", lambda volume: None)
    monkeypatch.setattr(hypos, "closest", lambda pts, verts:
                        (None, torch.zeros(len(pts), dtype=torch.long)))
    monkeypatch.setattr(hypos, "_normals", lambda verts, faces: torch.tensor([[1., 0., 0.]]))
    labels = torch.zeros((256,)*3, dtype=torch.int32)
    labels[10, 10, 10] = 3
    labels[20:31, 20:31, 20:31] = 42
    labels[25, 25, 25] = 79
    labels[32, 32, 32] = 78
    before = labels.clone()
    white = torch.tensor([[[140., 0., 0.]], [[140., 0., 0.]]])
    faces = torch.zeros((1, 3), dtype=torch.long)
    result = hypos.relabel_hypos(labels, white, faces)
    assert result[10, 10, 10] == 77
    assert result[25, 25, 25] == 77
    assert result[32, 32, 32] == 77
    assert result[25, 25, 26] == 42
    assert torch.equal(before, labels)
