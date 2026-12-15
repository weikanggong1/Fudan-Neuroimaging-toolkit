"""WM edit selection, data layout and MGZ I/O contracts; no GPU or timed MRI run."""
import gzip
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pytest
from scipy.ndimage import binary_dilation

from fnit.recon_all import edit_wm_aseg_core_python as core
from fnit.recon_all import edit_wm_aseg_torch as hybrid
from fnit.recon_all import wm_remove_paths as paths


@pytest.mark.parametrize("width", [3, 17, 32, 33, 64])
@pytest.mark.parametrize("labels", [(17, 18, 5), (53, 54, 44)])
def test_prefix_test_exactly_matches_full_five_step_dilation(width, labels):
    k = (width - 1) // 4
    shape = (width, 5, 7)
    wm = np.zeros(shape, np.uint8)
    for x in sorted({min(width - 1, i) for i in (0, k, k + 5, k + 6, width - 1)}):
        for label in labels:
            seg = np.zeros(shape, np.int32)
            seg[x, 0, -1] = label
            expected = binary_dilation(np.isin(seg, labels),
                                       structure=np.ones((3, 3, 3), bool), iterations=5)
            reachable = bool(expected[:k + 1].any())
            with patch.object(paths, "binary_dilation", wraps=binary_dilation) as dilation, \
                 patch.object(paths, "_clean_roi_bytes"), \
                 patch.object(paths, "_search_hemisphere", return_value=(0, 1, False)):
                _, meta = paths.remove_mtl_paths(wm=wm, brain=wm, aseg=seg)
            selected = meta["hemispheres"][int(labels[0] == 53)]
            assert selected["proof_unreachable"] == (not reachable)
            assert dilation.call_count == int(reachable)


@pytest.mark.parametrize("filled_seed", [True, False])
def test_x_contiguous_scans_keep_every_ordered_intermediate(filled_seed):
    shape = (25, 23, 19)
    rng = np.random.default_rng(179)
    seg = np.zeros(shape, np.int32)
    labels = np.array([0, 2, 3, 4, 5, 10, 17, 18, 28, 41, 42, 43, 44, 53, 54, 60], np.int32)
    interior = seg[3:-3, 3:-3, 3:-3]
    interior[:] = rng.choice(labels, size=interior.shape)
    wm = np.where(rng.random(shape) > 0.57, 110, 0).astype(np.uint8)
    brain = rng.integers(20, 150, size=shape, dtype=np.uint8)
    seed = np.isin(seg, (2, 41))
    results = []
    for order in ("C", "F"):
        scan, intensity, atlas = (v.copy(order=order) for v in (wm, brain, seg))
        flags = core._edit_until_propagation(
            scan, atlas, fill_seg_wm=filled_seed,
            fill_seed=seed.copy(order=order) if filled_seed else None, propagate_wm=False)
        checkpoints = [scan.copy(), flags.copy()]
        core._post_spackle_early(scan, intensity, atlas)
        checkpoints.append(scan.copy())
        core._post_spackle_late(scan, atlas)
        checkpoints.append(scan.copy())
        results.append(checkpoints)
    for expected, actual in zip(*results):
        np.testing.assert_array_equal(expected, actual)


@pytest.mark.parametrize("extension", [".mgz", ".mgh"])
@pytest.mark.parametrize("storage", [np.float32, np.int32])
def test_single_decode_preserves_geometry_labels_and_header_tags(tmp_path, extension, storage):
    shape = (8, 7, 6)
    ref = np.arange(np.prod(shape), dtype=np.int32).reshape(shape)
    affine = np.diag((-1.5, 2.5, 2.0, 1.0))
    sources = [tmp_path / (name + extension) for name in ("wm", "brain", "aseg", "ento")]
    for filename, datatype in zip(sources, [np.uint8, np.uint8, storage, np.float32]):
        nib.save(nib.MGHImage(ref.astype(datatype), affine), filename)
        original = nib.load(filename)
        candidate = hybrid._load_edit_image(filename)
        assert candidate.get_data_dtype() == original.get_data_dtype()
        np.testing.assert_array_equal(candidate.affine, original.affine)
        np.testing.assert_array_equal(candidate.dataobj, original.dataobj)
    wm = sources[0]
    raw = gzip.decompress(wm.read_bytes()) if extension == ".mgz" else wm.read_bytes()
    payload = raw + b"WM metadata fixture"
    wm.write_bytes(gzip.compress(payload) if extension == ".mgz" else payload)

    def verify_inputs(original, brain, aseg, ento, **kwargs):
        np.testing.assert_array_equal(original, ref.astype(np.uint8))
        np.testing.assert_array_equal(brain, ref.astype(np.uint8))
        np.testing.assert_array_equal(aseg, ref)
        np.testing.assert_array_equal(ento, ref)
        assert brain.flags.f_contiguous and original.flags.c_contiguous
        assert np.dtype(kwargs["aseg_storage_dtype"]).newbyteorder("=") == np.dtype(storage)
        return original, {"total_seconds": 0.0}

    destination = tmp_path / ("result" + extension)
    with patch.object(hybrid, "edit_wm_aseg_hybrid_diagnostic", side_effect=verify_inputs):
        record = hybrid.write_wm_asegedit_hybrid_diagnostic(*sources, destination)
    output = destination.read_bytes()
    assert (gzip.decompress(output) if extension == ".mgz" else output) == payload
    assert set(record["file_stage_seconds"]) == {"open_and_decode", "grid_checks_and_arrays", "edit", "write"}
