"""Check DK support and class boundaries independently of external assets."""
import pytest
import torch

pytest.importorskip("triton")
from fnit.recon_all.mesh_dk_gpu import _dk_posterior, _classify_dk


def test_soft_messages_leave_an_isolated_unsupported_patch_unassigned():
    adj = torch.tensor([[1, 0], [0, 2], [1, 3], [2, 4], [3, 4]])
    seed = torch.tensor([5, 0, 5, 0, 0])
    cortex = torch.tensor([1, 1, 0, 1, 1], dtype=torch.bool)
    support = torch.tensor([1, 0, 0, 0, 0], dtype=torch.bool)
    scores = torch.full((len(seed), 36), -5.)
    scores[0, 5] = 3.
    result = _dk_posterior(scores, seed, cortex, adj, support)
    assert result.tolist() == [5, 5, 0, 0, 0]


def test_fixed_class_bans_and_permutation():
    adj = torch.tensor([[1, 0], [0, 2], [1, 3], [2, 3]])
    seed = torch.tensor([6, 6, 9, 9])
    cortex = torch.ones(4, dtype=torch.bool)
    scores = torch.full((4, 36), -5.)
    scores[torch.arange(4), seed] = 5.
    scores[:, [0, 4]] = 6.
    pred = _dk_posterior(scores, seed, cortex, adj, cortex)
    assert (pred > 0).all() and not (pred == 4).any()
    assert pred.tolist() == seed.tolist()
    order = torch.tensor([3, 1, 0, 2])
    new_adj = order.argsort()[adj[order]]
    assert torch.equal(pred[order], _dk_posterior(scores[order], seed[order], cortex, new_adj, cortex))


def test_no_prior_support_fails_before_projection():
    mask = torch.ones(3, dtype=torch.bool)
    with pytest.raises(ValueError, match="No DK prior"):
        _classify_dk(torch.zeros(3, dtype=torch.long), torch.zeros(3, 36),
                     torch.ones(3, 36, 2), torch.zeros(3, 1), mask,
                     None, None, None, None)
