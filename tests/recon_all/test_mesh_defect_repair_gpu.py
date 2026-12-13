"""Checks for the CUDA patch rule and bit-preserving single-stream compression."""
import gzip
from io import BytesIO
import os
from pathlib import Path
import zlib

import numpy as np
import pytest
import torch

from fnit.recon_all.ca_register_inverse_output import _write_parallel_gzip
from fnit.recon_all.mesh_defect_repair_gpu import (
    _edge_offsets, _embedded, _near_defect, _relax, repair_embedded,
)


@pytest.mark.parametrize("size", [1, 512, 513, 1536, 2113])
def test_parallel_gzip_is_one_member(size):
    data = (bytes(range(256))*9)[:size]
    buffer = BytesIO()
    _write_parallel_gzip(buffer, data, block_bytes=512)
    decoded = zlib.decompressobj(31)
    assert decoded.decompress(buffer.getvalue()) == data
    assert decoded.eof and not decoded.unused_data
    assert gzip.decompress(buffer.getvalue()) == data


def test_no_empty_member():
    with pytest.raises(ValueError):
        _write_parallel_gzip(BytesIO(), b"")


def test_edge_offsets_require_an_outward_intensity_drop():
    distance = torch.linspace(-2.5, 2.5, 21)
    profiles = torch.stack((80+12*distance, torch.full_like(distance, 80.),
                            125-4*distance, 20-3*distance))
    assert torch.equal(_edge_offsets(profiles, 80.), torch.zeros(4))


def test_edge_offsets_respect_column_orientation_and_bounds():
    distance = torch.linspace(-2.5, 2.5, 21)
    positions = torch.tensor([-2., -1., 1., 2.])
    profiles = 80-16*(distance[None, :]-positions[:, None])
    offsets = _edge_offsets(profiles, 80.)
    assert torch.all((offsets-positions).abs() <= .5)
    assert torch.all(offsets.abs() <= 2.)
    torch.testing.assert_close(offsets, _edge_offsets(profiles+8., 88.))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_repair_ignores_empty_defects_and_checks_placement_grid():
    labels = torch.zeros((256,)*3, dtype=torch.int32, device="cuda")
    volume = torch.ones_like(labels, dtype=torch.uint8)
    white = torch.zeros((2, 8, 3), device="cuda")
    pial = white+1.
    for placement in (None, volume):
        (w, p), report, qc = repair_embedded(white, pial, None, labels, volume,
                                             volume=placement)
        assert w is white and p is pial and qc is None
        assert all(row["proposed_vertices"] == 0 for row in report.values())
    for invalid in (volume[:8], labels):
        with pytest.raises(ValueError, match="placement"):
            repair_embedded(white, pial, None, labels, volume, volume=invalid)


def test_only_embedded_same_hemisphere_defects():
    filled = torch.full((40,)*3, 255, dtype=torch.uint8)
    defect = torch.zeros_like(filled, dtype=torch.int32)
    for k, (n, index) in enumerate(((6, 1001), (12, 1002), (18, 1003), (25, 2001))):
        extent = 2 if k == 1 else 3
        box = (slice(n, n+extent),)*3
        filled[box] = 0
        defect[box] = index
    filled[15:24, 15:24, 15:24] = 0
    mask, n = _embedded(defect, filled, 0)
    assert n == 1 and torch.equal(mask, defect == 1001)
    assert _embedded(defect, filled, 1) == (None, 0)
    assert _embedded(defect*0, filled, 0) == (None, 0)


def test_local_fit_has_fixed_boundary():
    from types import SimpleNamespace
    x = torch.arange(21, dtype=torch.float32).reshape(7, 3)
    neighbors = torch.tensor([[i for i in range(7) if i != j] for j in range(7)])
    graph = SimpleNamespace(neighbors={7: (neighbors, torch.full((7,), 6))})
    mask = torch.arange(7) == 0
    w, p = _relax(x, x+2, graph, mask)
    assert torch.equal(w[1:], x[1:]) and torch.equal(p[1:], x[1:]+2)
    torch.testing.assert_close(w[0], x[1:].mean(0))
    torch.testing.assert_close(p-w, torch.full_like(x, 2))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_defect_radius_in_surface_coordinates():
    mask = torch.zeros((256,)*3, dtype=torch.bool, device="cuda")
    mask[125, 123, 127] = True
    v = torch.tensor([[3., -1., 5.], [3., 2., 5.], [3., -1., 9.]], device="cuda")
    assert _near_defect(mask, v).tolist() == [True, True, False]


def test_real_fnit_inverse_stream(tmp_path):
    nib = pytest.importorskip("nibabel")
    from fnit.recon_all.ca_register_inverse_output import write_inverse_warp_nifti
    case = os.environ.get("FNIT_ATLAS_SUBJECT")
    if not case:
        pytest.skip("set FNIT_ATLAS_SUBJECT to a previous FNIT extended run")
    transforms = Path(case) / "mri/transforms/synthmorph.1.0mm.1.0mm"
    prefix = "warp.to.mni152.1.0mm.1.0mm"
    forward = transforms / (prefix + ".nii.gz")
    inverse = transforms / (prefix + ".inv.nii.gz")
    output = tmp_path / "parallel.nii.gz"
    data = np.asarray(nib.load(inverse).dataobj)[:, :, :, 0, :]
    write_inverse_warp_nifti(forward, data, output, parallel_write=True)
    with gzip.open(inverse) as a, gzip.open(output) as b:
        while True:
            block = a.read(1 << 20)
            assert b.read(1 << 20) == block
            if not block:
                break
    np.testing.assert_array_equal(np.asarray(nib.load(output).dataobj)[:, :, :, 0, :], data)
