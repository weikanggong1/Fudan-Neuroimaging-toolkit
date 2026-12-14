import numpy as np
import pytest
import torch
from fnit.recon_all import mesh_fusion_gpu as fusion, mesh_wm_labels_gpu as wm
from fnit.recon_all.gcsa_finalize import ordered_neighbors


def test_distinct_hemispheres_and_allowed_zero_atlas_id(monkeypatch):
    masks = [torch.tensor([True, False]), torch.tensor([False, True, False])]
    triangles = (torch.tensor([[0, 1, 0]]), torch.tensor([[1, 0, 2]]))
    coords = [torch.zeros(2, 3), torch.zeros(3, 3)]
    def normals(xyz, faces):
        assert faces is triangles[len(xyz)-2]
        return xyz
    def nearest(points, xyz, normal, allowed, **kwargs):
        index = len(xyz)-2
        assert allowed.tolist() == [index]
        return torch.zeros(len(points)), allowed
    monkeypatch.setattr(fusion, '_normals', normals)
    monkeypatch.setattr(fusion, 'closest', nearest)
    source = torch.tensor([[[3, 42, 77]]], dtype=torch.int32)
    result, _ = fusion.label_cortex(source, coords, coords, triangles,
                     [torch.tensor([0, 5]), torch.tensor([12, 7, 3])],
                     cortex_masks=masks, bases=(11100, 12100))
    assert result.tolist() == [[[11100, 12107, 77]]]
    assert source.tolist() == [[[3, 42, 77]]]
    assert wm.side_faces(triangles[0], 1) is triangles[0]
    with pytest.raises(ValueError):
        wm.side_faces(triangles[:1], 0)


def test_atlas_row_order_and_isolation():
    faces = np.array([[3, 0, 1], [1, 0, 2], [0, 3, 2]], dtype=np.int32)
    expected = [[] for _ in range(5)]
    for face in faces:
        for k, v in enumerate(face):
            for u in (face[k-1], face[(k+1)%3]):
                if int(u) not in expected[v]:
                    expected[v].append(int(u))
    rows = ordered_neighbors(faces, 5)
    assert rows == expected
    rows[0].clear()
    assert ordered_neighbors(faces, 5) == expected
