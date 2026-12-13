"""Regression checks for the pre-correction surface and optional real-data replay."""

import json
import os
from pathlib import Path

import nibabel as nib
import nibabel.freesurfer.io as fs
import numpy as np
import pytest
import torch

pytest.importorskip("triton")

from fnit.recon_all.mesh_topology_gpu import run_topology, surface_holes, topology_counts


def _tetrahedron():
    return torch.tensor([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=torch.long)


def _torus(n=7):
    v = torch.arange(n*n).view(n, n)
    x, y, xy = v.roll(-1, 0), v.roll(-1, 1), v.roll((-1, -1), (0, 1))
    return torch.stack([v, x, xy, v, xy, y], dim=-1).reshape(-1, 3)


def test_closed_sphere_and_torus_euler():
    assert topology_counts(_tetrahedron(), 4) == dict(vertices=4, edges=6, faces=4, euler=2, holes=0)
    assert topology_counts(_torus(), 49) == dict(vertices=49, edges=147, faces=98, euler=0, holes=1)


def test_invalid_surface_must_not_yield_a_genus():
    t = _tetrahedron()
    inverted = t.clone()
    inverted[0] = inverted[0].flip(0)
    for triangles, n in ((t[:-1], 4), (inverted, 4),
                         (torch.cat((t, t)), 4), (torch.cat((t, t+4)), 8), (t, 5)):
        with pytest.raises(ValueError):
            topology_counts(triangles, n)
    # Identifying two distant vertices preserves edge incidence, but
    # results in two disconnected cycles in the link of vertex zero.
    pinched = _torus()
    pinched[pinched == 24] = 0
    pinched[pinched > 24] -= 1
    with pytest.raises(ValueError, match="vertex link"):
        topology_counts(pinched, 48)


def test_no_cpu_or_overwrite(tmp_path):
    with pytest.raises(ValueError, match="cuda:N"):
        run_topology(tmp_path, "cpu")
    existing = tmp_path/"surf"/"lh.orig.nofix"
    existing.parent.mkdir()
    existing.write_bytes(b"preserve")
    with pytest.raises(FileExistsError):
        run_topology(tmp_path, "cuda:0")
    assert existing.read_bytes() == b"preserve"


def test_dangling_output_link_is_not_replaced(tmp_path):
    alias = tmp_path/"surf"/"lh.fsaverage.sphere.reg"
    alias.parent.mkdir()
    alias.symlink_to("unavailable-input")
    with pytest.raises(FileExistsError):
        run_topology(tmp_path, "cuda:0")
    assert alias.is_symlink() and not alias.exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_torus_on_gpu():
    assert topology_counts(_torus().cuda(), 49)["holes"] == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_real_upstream(tmp_path):
    """Replay a candidate without exposing reference outputs to the calculation."""
    directory = os.environ.get("FNIT_TOPOLOGY_SUBJECT")
    if not directory:
        pytest.skip("set FNIT_TOPOLOGY_SUBJECT to a real FNIT mesh subject")
    src = Path(directory).resolve()
    (tmp_path/"surf").mkdir()
    (tmp_path/"mri").mkdir()
    for name in ("orig", "filled", "norm", "wm", "aseg.presurf", "brain.finalsurfs"):
        (tmp_path/f"mri/{name}.mgz").symlink_to(src/f"mri/{name}.mgz")
    for hemi in ("lh", "rh"):
        for suffix in ("orig", "white.preaparc.H", "white.preaparc.K", "sphere.reg"):
            name = f"surf/{hemi}.{suffix}"
            (tmp_path/name).symlink_to(src/name)
    report = run_topology(tmp_path, "cuda:0")
    json.dumps(report, allow_nan=False)
    assert len(set(report["outputs"])) == 27
    assert all((tmp_path/path).stat().st_size > 0 for path in report["outputs"])
    from fnit.recon_all.autodet_gwstats_python import write_autodet_stats
    from fnit.recon_all.topology_preflight_python import (
        defect_border_labels, defect_hull_labels, topology_counts as cpu_counts,
    )
    for hemi in ("lh", "rh"):
        surf = tmp_path/"surf"
        vertices, faces = fs.read_geometry(surf/f"{hemi}.orig.nofix")
        counts = cpu_counts(faces, len(vertices))
        assert counts.euler == report[hemi]["euler"]
        assert counts.boundary_edges == counts.nonmanifold_edges == 0
        assert surface_holes(surf/f"{hemi}.orig.nofix", "cuda:0") == (2-counts.euler)//2
        for key in ("smoothwm.nofix", "inflated.nofix", "qsphere.nofix"):
            xyz, tri = fs.read_geometry(surf/f"{hemi}.{key}")
            assert xyz.shape == vertices.shape and np.isfinite(xyz).all()
            np.testing.assert_array_equal(faces, tri)
        np.testing.assert_allclose(np.linalg.norm(xyz, axis=1), 100., atol=1e-4)
        labels = fs.read_morph_data(surf/f"{hemi}.defect_labels").astype(np.int32)
        for suffix, func in (("defect_borders", defect_border_labels), ("defect_chull", defect_hull_labels)):
            np.testing.assert_array_equal(fs.read_morph_data(surf/f"{hemi}.{suffix}"), func(labels, faces))
        assert surface_holes(surf/f"{hemi}.orig.premesh", "cuda:0") == 0
        check = tmp_path/f"{hemi}.check.dat"
        write_autodet_stats(tmp_path/"mri/brain.finalsurfs.mgz", tmp_path/"mri/wm.mgz",
                            surf/f"{hemi}.orig.premesh", check, hemi)
        assert (surf/f"autodet.gw.stats.{hemi}.dat").read_bytes() == check.read_bytes()
        for a, b in (("fsaverage.sphere.reg", "sphere.reg"), ("white.H", "white.preaparc.H"),
                     ("white.K", "white.preaparc.K")):
            assert (surf/f"{hemi}.{a}").samefile(surf/f"{hemi}.{b}")
    defect_image = nib.load(tmp_path/"mri/surface.defects.mgz")
    assert defect_image.shape == (256, 256, 256)
    assert report["defect_voxels"] == np.count_nonzero(np.asarray(defect_image.dataobj))
