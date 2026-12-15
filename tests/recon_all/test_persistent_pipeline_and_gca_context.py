"""GCA atlas cache reuse and safety independent of reconstruction scheduling."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from fnit.recon_all import mri_em_register_python as registration
from fnit.recon_all.mri_em_register import GCA, GCARegistrationContext


def _register_with_recorded_context(tmp_path, *, reuse):
    atlas = object()
    cached = object()
    source = object()
    stable = SimpleNamespace(labels=np.array([2], np.int32))
    final = SimpleNamespace(labels=np.array([2, 2], np.int32))
    matrix = np.eye(4, dtype=np.float32)
    contexts = []

    def samples(which):
        def get_samples(received_atlas, *, context=None):
            assert received_atlas is atlas
            contexts.append((which, context))
            return stable if which == "stable" else final
        return get_samples

    def mean_volume(received_atlas, *, context=None):
        assert received_atlas is atlas
        contexts.append(("mean", context))
        return None

    def objective(received_atlas, received_samples, received_source, *, clamp, context=None):
        assert received_atlas is atlas and received_samples is stable and received_source is source
        contexts.append(("objective", context))
        return SimpleNamespace(samples=received_samples, clamp=clamp)

    def align(_objective, received_matrix, *, tolerance):
        np.testing.assert_array_equal(received_matrix, matrix)
        return matrix.copy(), {"passes": [], "outer_cost_after": 0.0, "tolerance": tolerance}

    with patch.object(registration, "read_gca", return_value=atlas), \
         patch.object(registration, "GCARegistrationContext", return_value=cached) as construct, \
         patch.object(registration, "read_masked_input", return_value=object()), \
         patch.object(registration, "estimate_image_white_matter_peak", return_value=(1, None, None)), \
         patch.object(registration, "atlas_label_peak", return_value=1), \
         patch.object(registration, "scale_input_intensity", return_value=source), \
         patch.object(registration, "find_stable_samples", side_effect=samples("stable")), \
         patch.object(registration, "find_all_samples", side_effect=samples("all")), \
         patch.object(registration, "gca_mean_volume", side_effect=mean_volume), \
         patch.object(registration, "gca_centroid", return_value=None), \
         patch.object(registration, "find_optimal_translation_source",
                      return_value=(matrix, [(0, (0, 0, 0), matrix)])), \
         patch.object(registration, "find_optimal_linear_transform_source", return_value=(matrix, [])), \
         patch.object(registration, "EMObjective", side_effect=objective), \
         patch.object(registration, "align_em", side_effect=align), \
         patch.object(registration, "write_voxel_lta") as write:
        result = registration.register_t1(
            nu_path=tmp_path / "nu.mgz", atlas_path=tmp_path / "fixed.gca",
            mask_path=tmp_path / "brainmask.mgz", output_path=tmp_path / "talairach.lta",
            device="cpu", search_backend="cpu", reuse_atlas_context=reuse,
        )
    assert construct.call_count == int(reuse)
    if reuse:
        construct.assert_called_once_with(atlas)
    assert contexts == [(name, cached if reuse else None)
                        for name in ("stable", "mean", "objective", "all")]
    np.testing.assert_array_equal(write.call_args.args[1], matrix)
    return result


class GCAContextContractTests(unittest.TestCase):
    def test_flag_changes_reuse_only_not_registration_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline = _register_with_recorded_context(root, reuse=False)
            cached = _register_with_recorded_context(root, reuse=True)
        self.assertEqual(baseline["matrix"], cached["matrix"])
        self.assertEqual(baseline["em_complete_protocol"], cached["em_complete_protocol"])
        self.assertIs(baseline["reuse_atlas_context"], False)
        self.assertIs(cached["reuse_atlas_context"], True)

    def test_context_rejects_modified_or_different_atlas(self):
        atlas = GCA(
            prior_spacing=1., node_spacing=1., prior_shape=(1, 1, 1), node_shape=(1, 1, 1),
            node_offsets=np.array([0, 1], np.int32), node_training=np.array([10], np.int32),
            node_labels=np.array([2], np.int32), node_means=np.array([100.], np.float32),
            node_variances=np.array([4.], np.float32),
            prior_offsets=np.array([0, 1], np.int32), prior_training=np.array([10], np.int32),
            prior_labels=np.array([2], np.int32), prior_values=np.array([1.], np.float32),
            atlas_type=0, volume_shape=(1, 1, 1), direction_cosines=tuple(np.eye(3).ravel()),
            center_ras=(0., 0., 0.), voxel_sizes=(1., 1., 1.),
        )
        context = GCARegistrationContext(atlas)
        context.validate(atlas)
        self.assertFalse(context.classifiers.flags.writeable)
        self.assertFalse(context.covariance.variances.flags.writeable)
        with self.assertRaisesRegex(ValueError, "different or modified atlas"):
            context.validate(GCA(**vars(atlas)))
        atlas.node_means[0] = 101.
        with self.assertRaisesRegex(ValueError, "different or modified atlas"):
            context.validate(atlas)
