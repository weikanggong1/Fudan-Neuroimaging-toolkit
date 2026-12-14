"""CPU invariants of the atlas posterior and the shared projection search."""
import pytest
import torch

pytest.importorskip("triton")
from fnit.recon_all import mesh_atlas_gpu as atlas


def test_unknown_atlas_sites_and_medial_wall():
    # The right-hand component has no atlas support and no seed. Its only
    # connection to the left component crosses the non-cortical site 2.
    adj = torch.tensor([[1, 0], [0, 2], [1, 3], [2, 4], [3, 4]])
    cortex = torch.tensor([True, True, False, True, True])
    score = torch.full((len(adj), 5), -torch.inf)
    score[:, [0, 4]] = 100.
    score[0, 2] = 2.
    result = atlas._atlas_posterior(score, cortex, adj, [0, 4])
    assert result.tolist() == [2, 2, 0, 0, 0]


def test_atlas_posteriors_ignore_self_padding_and_banned_labels():
    adj = torch.tensor([[1, 0], [0, 2], [1, 3], [2, 3]])
    scores = torch.tensor([[7., 9., 6., -2.], [7., 9., 5., -1.],
                           [7., 9., -2., 6.], [7., 9., -1., 5.]])
    cortex = torch.ones(4, dtype=torch.bool)
    pred = atlas._atlas_posterior(scores.clone(), cortex, adj, [0, 1])
    assert pred.tolist() == [2, 2, 3, 3]
    padded = torch.cat((adj, torch.arange(len(adj))[:, None]), dim=1)
    assert torch.equal(pred, atlas._atlas_posterior(scores, cortex, padded, [0, 1]))


def test_shared_projection_uses_the_same_cortex_and_prefers_white_on_ties(monkeypatch):
    white, pial = torch.zeros(4, 3), torch.ones(4, 3)
    seen = []
    def query(points, xyz, normals, keep):
        seen.append(keep.tolist())
        if xyz is white:
            return torch.tensor([1., 2., torch.inf]), torch.tensor([1, 3, -1])
        return torch.tensor([1., 1., torch.inf]), torch.tensor([3, 1, -1])

    monkeypatch.setattr(atlas, "closest", query)
    monkeypatch.setattr(atlas, "_normals", lambda xyz, _: torch.zeros_like(xyz))
    pred = atlas._projection_indices(torch.zeros(3, 3), white, pial, None,
                                     torch.tensor([False, True, False, True]))
    assert pred.tolist() == [1, 1, -1]
    assert seen == [[1, 3], [1, 3]]
