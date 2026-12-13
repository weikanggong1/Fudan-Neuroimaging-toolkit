"""Contracts for the expanded scientific file set and the 8.2 Euler headers."""
import json
from collections import Counter
from pathlib import Path

import pytest
import torch

from fnit.recon_all.expected_outputs import paths
from fnit.recon_all.mesh_outputs import extended_paths, validate_outputs


def test_extended_profile_is_strict_superset():
    names = extended_paths()
    assert len(set(names)) == len(names) == 261
    assert len(paths()) == 138 and set(paths()) < set(names)
    assert Counter(n.split("/")[0] for n in names) == dict(mri=53, surf=90, label=95, stats=23)
    assert all(not Path(n).is_absolute() and ".." not in Path(n).parts for n in names)
    assert sum(n.endswith(".label") for n in names) == 78
    assert sum(n.endswith(".ctab") for n in names) == 5


def test_missing_or_contradictory_holes_fail(tmp_path):
    (tmp_path/"stats").mkdir()
    path = tmp_path/"stats/aseg.stats"
    lines = ["# Measure "+name+", "+name+", count, "+str(value)+", unitless"
             for name, value in zip(("lhSurfaceHoles", "rhSurfaceHoles", "SurfaceHoles"), (3, 2, 6))]
    with pytest.raises(RuntimeError, match="Euler"):
        path.write_text("\n".join(lines[:2]))
        validate_outputs(tmp_path, {})
    path.write_text("\n".join(lines))
    with pytest.raises(RuntimeError, match="Euler"):
        validate_outputs(tmp_path, {})
    path.write_text("\n".join(lines).replace("count, 6,", "count, 5,"))
    report = {"registration": {h: {k: {"flips": 0} for k in ("native", "registered")}
                               for h in ("lh", "rh")}}
    validate_outputs(tmp_path, report)
    assert report["surface_holes"]["SurfaceHoles"] == 5
    assert report["expected_count"] == 261
    report["registration"]["rh"]["registered"]["flips"] = 1
    with pytest.raises(RuntimeError, match="orientation"):
        validate_outputs(tmp_path, report)


def test_normalization_requires_cuda():
    pytest.importorskip("triton")
    from fnit.recon_all.mesh_gca_gpu import normalize_gca
    x = torch.ones(1, 1, 1)
    with pytest.raises(ValueError, match="CUDA"):
        normalize_gca(x, x, None, None, 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_sparse_regions_do_not_supply_gca_bias():
    from fnit.recon_all.mesh_gca_gpu import _regional_mask
    pts = torch.arange(12, device="cuda")[:, None].repeat(1, 3)
    signal = torch.full((12,), 105., device="cuda")
    spread = torch.full_like(signal, 2.)
    keep = _regional_mask(pts, signal, spread, spread, 1)
    assert keep.all()
    assert not _regional_mask(pts, signal, spread, spread, 3).any()


def test_run_log_does_not_expose_paths(tmp_path):
    from fnit.recon_all.mesh_outputs import write_run_log
    report = {"seconds": {"anatomy": 3.2, "registration": 1.5}, "profile": "experimental-mesh-extended",
              "screen_pass": True, "expected_count": 261, "input_sha256": "a"*64,
              "torch": str(torch.__version__), "gpu": "GPU", "precision": "FP32",
              "surface_holes": {"SurfaceHoles": 5}, "private": str(tmp_path)}
    write_run_log(tmp_path, report)
    file = tmp_path/"scripts/recon-all.log"
    assert str(tmp_path) not in file.read_text()
    assert json.loads(file.read_text())["engine"] == "FNIT"
    assert not (tmp_path/"scripts/recon-all.done").exists()
    with pytest.raises(FileExistsError):
        write_run_log(tmp_path, report)


@pytest.mark.parametrize("persistent", [False, True])
def test_local_restore_rechecks_both_shells(monkeypatch, persistent):
    """Exercise the recovery policy, independently of the CUDA collision kernel."""
    from types import SimpleNamespace
    from fnit.recon_all import mesh_collisions_gpu as collisions, mesh_deform_gpu
    monkeypatch.setattr(collisions, "Grid", lambda x, faces: None)
    monkeypatch.setattr(mesh_deform_gpu, "normals", lambda x, graph: torch.zeros_like(x))
    def hits(x, grid, same=True):
        empty = torch.zeros(len(x), dtype=torch.bool)
        if not same:
            return empty, empty
        empty[0] = persistent or x[0, 0] > 2
        return empty
    solver = SimpleNamespace(graph=SimpleNamespace(mean=lambda x, level: x),
                             faces=None, intersections=hits, _smooth=lambda x, mask: x)
    w = torch.ones(4, 3)
    p = w * 2
    p[0] = 3
    previous = (w * .8, w * 1.9)
    a, b, history, restored = collisions.Solver.separate(solver, w, p, previous=previous)
    assert history[32][-1] == 1
    if persistent:
        assert restored == 4 and history[-1][-1] == 1
    else:
        assert restored == 1 and history[-1] == [0, 0, 0, 0]
        for updated, old, proposed in zip((a, b), previous, (w, p)):
            assert torch.equal(updated[0], old[0])
            assert torch.equal(updated[1:], proposed[1:])
