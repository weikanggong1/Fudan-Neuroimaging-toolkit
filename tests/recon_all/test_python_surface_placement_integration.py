"""Check independent surface placement options on each supported device."""
import unittest

from fnit.recon_all.surface_placement_python import placement_options


class PythonSurfacePlacementIntegrationTest(unittest.TestCase):
    def test_cpu_preserves_compiled_ordered_core_and_full_source_cleanup(self):
        options = placement_options(device="cpu")
        self.assertEqual(options["candidate_backend"], "snapshot")
        self.assertEqual(options["retained_mht_backend"], "compiled")
        self.assertEqual(options["cleanup_marking_backend"], "source_numba")
        self.assertEqual(options["sampling_backend"], "cpu")
        self.assertEqual(options["regularization_backend"], "cpu")

    def test_cuda_only_moves_complete_candidates_and_cleanup(self):
        options = placement_options(device="cuda:1")
        self.assertEqual(options["device"], "cuda:1")
        self.assertEqual(options["candidate_backend"], "torch_snapshot")
        self.assertEqual(options["cleanup_marking_backend"], "source_torch")
        self.assertEqual(options["candidate_grid_cells_per_axis"], 3)
        self.assertEqual(options["cleanup_candidate_grid_cells_per_axis"], 3)
        self.assertEqual(options["sampling_backend"], "cpu")
        for value in ("cuda", "mps"):
            with self.assertRaises(ValueError):
                placement_options(device=value)
