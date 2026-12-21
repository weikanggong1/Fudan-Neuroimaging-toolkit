"""Exact shell order and directional distances in the ico thickness search."""
import pytest
import torch

from fnit.recon_all.mesh_metrics_gpu import _rings, _thickness


DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))]


def _ordered_shells(adj, source):
    """Independent queue traversal, including the padding consumed by curvature."""
    seen = {source}
    frontier = [source]
    result = []
    for hop in range(1, 21):
        shell = []
        for v in frontier:
            for w in adj[v]:
                if w not in seen:
                    shell.append(w)
                    seen.add(w)
        result.extend(shell + [source] * (6 * hop - len(shell)))
        frontier = shell
    return result


@pytest.mark.parametrize("device", DEVICES)
def test_shell_order_with_reused_workspace_and_short_final_batch(device):
    # A periodic triangular lattice has six neighbors and full shells to 20.
    side = 47
    steps = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)]
    rows = [sorted(((x + dx) % side) * side + (y + dy) % side for dx, dy in steps)
            for x in range(side) for y in range(side)]
    adj = torch.tensor(rows, device=device)
    seen = torch.full((3, len(rows)), -(2 ** 31), dtype=torch.int32, device=device)
    for batch, sources in enumerate(([0, 5, 73], [5, 6, 73], [5])):
        centers = torch.tensor(sources, device=device)[:, None]
        actual = _rings(adj, centers, seen[:len(sources)], batch=batch)
        assert actual.tolist() == [_ordered_shells(rows, v) for v in sources]


@pytest.mark.parametrize("device", DEVICES)
def test_thickness_preserves_hop_limit_normals_and_independent_caps(device):
    # A cycle padded with self indices isolates the 20/21-hop boundary.
    n = 48
    i = torch.arange(n, device=device)
    adj = torch.stack(((i - 1) % n, (i + 1) % n, i, i, i, i), dim=1)
    white = torch.zeros((n, 3), device=device)
    white[:, 0] = i * 10
    normal = torch.zeros_like(white)
    normal[:, 2] = 1
    pial = white + normal * 7
    pial[18:22, 0] = 0
    pial[18:22, 2] = white.new_tensor([.5, -.25, 2., 1.])
    normal[18, 2] = -1
    # 18 has the wrong normal, 19 is behind the source, 21 is too far
    # along the graph. The forward distance is 2 and the reverse caps at 5.
    for inner, outer in ((white, pial), (-pial, -white)):
        distance, two, valid = _thickness(inner, outer, normal, adj)
        assert distance[0].item() == 3.5
        assert distance[30].item() == 5.
        assert two[0, valid[0]].tolist() == [1, 2, n - 2, n - 1]
        assert not two[~valid].any()
