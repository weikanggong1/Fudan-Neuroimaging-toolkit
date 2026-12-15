"""Direct PyTorch tracking, geometry, TCK output and checkpoint tests."""

import nibabel as nib
import numpy as np
import pytest
import torch

from fnit.connectome import tracking
from fnit.connectome.checkpoints import StreamlinePoints
from fnit.connectome.pipeline import _pack_core, _restore_core


def test_nifti2_serialization_preserves_values_and_double_sform(tmp_path):
    data = torch.linspace(-1, 1, 90, dtype=torch.float32).reshape(2, 3, 3, 5)
    affine = np.eye(4)
    affine[:3, :3] = [
        [1.2345678912345, 0.003456789, 0],
        [0, 0.9876543212345, 0],
        [0, 0, 2.1234567890123],
    ]
    affine[:3, 3] = [100.1234567890123, -17.1234567890123, 8.9876543219876]
    first = tracking.write_tracking_image(
        data, affine, tmp_path / "one.nii", voxel_spacing_mm=[1.2, 1.0, 2.0]
    )
    second = tracking.write_tracking_image(
        data, affine, tmp_path / "two.nii", voxel_spacing_mm=[1.2, 1.0, 2.0]
    )
    image = nib.load(first)
    assert isinstance(image, nib.Nifti2Image)
    np.testing.assert_array_equal(
        image.affine[:3].view(np.uint64), affine[:3].view(np.uint64)
    )
    np.testing.assert_array_equal(
        image.get_fdata(dtype=np.float32).view(np.uint32), data.numpy().view(np.uint32)
    )
    assert image.header.get_zooms()[:3] == (1.2, 1.0, 2.0)
    assert image.header.get_xyzt_units()[0] == "mm"
    assert first.read_bytes() == second.read_bytes()


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((4, 4)),
        np.full((4, 4), np.nan),
        np.eye(3),
        np.diag([1.0, 1.0, 1.0, 2.0]),
    ],
)
def test_image_invalid_affines_rejected(tmp_path, bad):
    with pytest.raises(ValueError, match="affine"):
        tracking.write_tracking_image(torch.ones((2, 2, 2)), bad, tmp_path / "bad.nii")


@pytest.mark.parametrize(
    "spacing", [[0.0, 1.0, 1.0], [1.0, 1.0], [1.0, 1.0, float("nan")]]
)
def test_image_invalid_spacing_rejected(tmp_path, spacing):
    with pytest.raises(ValueError, match="spacing"):
        tracking.write_tracking_image(
            torch.ones((2, 2, 2)),
            np.eye(4),
            tmp_path / "bad.nii",
            voxel_spacing_mm=spacing,
        )


def checkpoint_core():
    shape = (4, 3, 2)
    eye = torch.eye(4, dtype=torch.float64)
    paths = (torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),)
    track = tracking.Tractogram(
        paths,
        paths[0][None],
        torch.tensor([1.0]),
        torch.tensor([0.5]),
        17,
        None,
        {"runtime": {"binary_sha256": "test-control"}},
    )
    return dict(
        seg=torch.ones(shape),
        seg_affine=eye,
        five=torch.ones((*shape, 5)),
        gmwmi=torch.ones(shape),
        transform=eye,
        five_affine=eye,
        wm_sh=torch.ones((*shape, 45)),
        fa=torch.ones(shape),
        mask=torch.ones(shape, dtype=torch.bool),
        tracks=track,
        weights=torch.ones(1, dtype=torch.float64),
        dwi_affine=eye,
        dwi_shape=shape,
    )


def restored_arrays(arrays):
    return {
        name: (
            torch.cat(value.paths)
            if isinstance(value, StreamlinePoints)
            else value
            if isinstance(value, torch.Tensor)
            else torch.as_tensor(value)
        )
        for name, value in arrays.items()
    }


def test_checkpoint_preserves_unknown_native_seed_and_provenance():
    core = checkpoint_core()
    arrays, metadata = _pack_core(core)
    assert (
        "track_seeds" not in arrays
        and metadata["accepted_seed_coordinates"] == "unknown"
    )
    result = _restore_core(restored_arrays(arrays), metadata, torch.device("cpu"))
    assert result["tracks"].accepted_seeds is None
    assert result["tracks"].native_provenance == core["tracks"].native_provenance
    assert torch.equal(result["tracks"].paths[0], core["tracks"].paths[0])


def test_checkpoint_can_preserve_declared_seed_coordinates_from_public_objects():
    core = checkpoint_core()
    core["tracks"].accepted_seeds = core["tracks"].paths[0][:1]
    arrays, metadata = _pack_core(core)
    assert metadata["accepted_seed_coordinates"] == "stored"
    result = _restore_core(restored_arrays(arrays), metadata, torch.device("cpu"))
    assert torch.equal(result["tracks"].accepted_seeds, core["tracks"].accepted_seeds)


def test_old_checkpoint_schema_is_never_reused_as_native():
    arrays, metadata = _pack_core(checkpoint_core())
    metadata["format_revision"] = 1
    with pytest.raises(ValueError, match="incomplete"):
        _restore_core(restored_arrays(arrays), metadata, torch.device("cpu"))


def test_tck_io_does_not_run_a_tracker(tmp_path, monkeypatch):
    import subprocess

    monkeypatch.setattr(
        subprocess, "Popen", lambda *a, **k: pytest.fail("unexpected subprocess")
    )
    path = tmp_path / "fnit.tck"
    lines = [torch.tensor([[1.0, 1.0, 0.0], [1.0, 2.0, 0.0], [1.0, 2.0, 2.0]])]
    tracking._write_tracks(path, lines, dict(step_size=1.0, count=1, total_count=4))
    paths, ends, lengths, hdr = tracking._load_tracks(path, torch.device("cpu"))
    assert torch.equal(paths[0], lines[0])
    assert torch.equal(ends[0], lines[0][[0, -1]])
    assert torch.equal(lengths, torch.tensor([3.0]))
    assert float(hdr["step_size"]) == 1
    with pytest.raises(FileExistsError):
        tracking._write_tracks(path, lines, {})


def test_no_subprocess_tracking_and_seed_budget_on_separate_grids(
    tmp_path, monkeypatch
):
    import subprocess

    monkeypatch.setattr(
        subprocess, "Popen", lambda *a, **k: pytest.fail("unexpected subprocess")
    )
    five = np.zeros((9, 9, 9, 5), np.float32)
    five[:4, :, :, 0] = 1
    five[4:, :, :, 2] = 1
    gm = np.zeros((9, 9, 9), np.float32)
    gm[3:5, 1:8, 1:8] = 1
    path = tracking.write_tracking_image(five, np.eye(4), tmp_path / "five.nii")
    fod = nib.Nifti2Image(
        np.zeros((5, 5, 5, 45), np.float32), np.diag([2.0, 2.0, 2.0, 1.0])
    )
    tck = tmp_path / "empty.tck"
    out = tracking.probabilistic_tractography(
        fod, five_tissue=path, gmwmi=gm, n_seeds=9, output_tck=tck
    )
    assert out.seeds_attempted == 9 and not out.paths
    assert out.accepted_seeds.shape == (0, 3)
    assert out.native_provenance["backend"] == "fnit-torch-ifod2-act"
    assert out.native_provenance["tck_header"]["step_size"] == pytest.approx(1.0)
    assert not tracking._load_tracks(tck, torch.device("cpu"))[0]
    with pytest.raises(ValueError, match="new .tck"):
        tracking.probabilistic_tractography(
            fod, five_tissue=path, gmwmi=gm, n_seeds=9, output_tck=tck
        )
    with pytest.raises(ValueError, match="affine"):
        tracking.probabilistic_tractography(
            fod,
            five_tissue=path,
            gmwmi=nib.Nifti2Image(gm, np.diag([1.0, 1.0, 2.0, 1.0])),
            n_seeds=1,
        )


def test_checkpoint_fingerprint_no_external_binary():
    from fnit.connectome.pipeline import _core_source_fingerprint

    names = _core_source_fingerprint(registration=False)["files"]
    assert "tracking" in names and "fod" in names and "native_runtime" not in names
