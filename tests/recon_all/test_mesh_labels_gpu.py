"""CUDA label regressions. A full fixed-input replay is opt-in with real files."""

import os
from pathlib import Path

import nibabel.freesurfer.io as fs
import numpy as np
import pytest
import torch

pytest.importorskip("triton")

from fnit.recon_all.mesh_labels_gpu import (
    _largest, _transfer, _voxel, mapped_annotation, run_labels, write_ctabs,
)


def test_reject_cpu_before_any_output(tmp_path):
    with pytest.raises(ValueError, match="cuda:N"):
        run_labels(tmp_path, tmp_path, "cpu")
    assert not (tmp_path / "label").exists()


def test_missing_nofix_fails_before_output(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"lh\.orig\.nofix"):
        run_labels(tmp_path, tmp_path, "cuda:0")
    assert not (tmp_path / "label").exists()


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@cuda
def test_projection_order_duplicates_and_zero_stats():
    # Vertices 1 and 2 share a forward hit. Both reverse-only hits must
    # pick the first row of source vertex 1 even though its stat is zero.
    forward = torch.tensor([1, 2, 2, 0], device="cuda")
    reverse = torch.tensor([3, 0, 1, 1, 1], device="cuda")
    ids = torch.tensor([1, 2, 1, 3], device="cuda")
    values = torch.tensor([0., .9, .8, .4], device="cuda")
    actual, stat, added = _transfer(forward, reverse, ids, values)
    assert added == 2
    assert actual.tolist() == [2, 0, 3, 4]
    torch.testing.assert_close(stat, values[[0, 3, 0, 0]], rtol=0, atol=0)


@cuda
def test_component_tie_and_tkreg():
    faces = torch.tensor([[4, 5, 3], [0, 1, 2]], device="cuda")
    mask = torch.ones(6, dtype=torch.bool, device="cuda")
    assert _largest(mask, faces).tolist() == [True, True, True, False, False, False]
    assert not _largest(~mask, faces).any()
    xyz = torch.tensor([[6., 2., -8.]], device="cuda")
    assert _voxel(xyz).tolist() == [[122., 136., 130.]]


@cuda
def test_fixed_input_fs82(tmp_path):
    """No reference labels are made available to the projection kernels."""
    reference_dir = os.environ.get("FNIT_LABEL_REFERENCE")
    weight_dir = os.environ.get("FNIT_WEIGHTS_DIR")
    if not (reference_dir and weight_dir):
        pytest.skip("set FNIT_LABEL_REFERENCE and FNIT_WEIGHTS_DIR for a real subject")
    source = Path(reference_dir).resolve(strict=True)
    weights = Path(weight_dir)
    root = tmp_path / source.name
    root.mkdir()
    for folder in ("surf", "mri"):
        (root / folder).symlink_to(source / folder, target_is_directory=True)
    report = run_labels(root, weights, "cuda:0")
    assert len(report["labels"]) == 76
    label = root / "label"
    reference = source / "label"
    for item in report["labels"]:
        filename = item + ".label"
        result = np.loadtxt(label / filename, skiprows=2, ndmin=2)
        expected = np.loadtxt(reference / filename, skiprows=2, ndmin=2)
        np.testing.assert_array_equal(result, expected)
    for hemi in ("lh", "rh"):
        for suffix, name in (("BA", "BA_exvivo"), ("BA_thresh", "BA_exvivo.thresh"),
                             ("vpnl", "mpm.vpnl")):
            groups, names, colors = mapped_annotation(root, weights, hemi, suffix, "cuda:0")
            filename = f"{hemi}.{name}.annot"
            fs.write_annot(label / filename, groups.cpu().numpy(), np.asarray(colors), names)
            np.testing.assert_array_equal(fs.read_annot(label / filename, orig_ids=True)[0],
                                          fs.read_annot(reference / filename, orig_ids=True)[0])
    # Fixed annotation inputs isolate color table serialization from atlas inference.
    for name in ("aparc", "aparc.DKTatlas", "aparc.a2009s"):
        filename = f"lh.{name}.annot"
        (label / filename).symlink_to(reference / filename)
    tables = write_ctabs(root)
    assert len(tables) == 5
    for filename in tables:
        assert (label / filename).read_bytes() == (reference / filename).read_bytes()
    with pytest.raises(FileExistsError):
        run_labels(root, weights, "cuda:0")
