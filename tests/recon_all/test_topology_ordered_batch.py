"""Verify the ordered all-vertex branch against the audited edge-by-edge loop."""
from itertools import combinations

import numpy as np

from fnit.recon_all.topology_retessellation_dynamic import (
    prepare_retessellation_base, retessellate_ordered_edges,
)


def test_ordered_batch_matches_audited_scans():
    rng = np.random.default_rng(771)
    # Includes near-zero predicates, duplicate edge IDs, repeated scan rows,
    # an endpoint outside the scan, a fixed edge and pre-existing adjacency.
    coords = np.array([[1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1e-9, 1],
                       [.5, 0, 1], [-.5, 0, 1], [0, -1, 1]], np.float32)
    edges = np.array(list(combinations(range(7), 2)) + [(1, 0), (0, 1)], np.int32)
    for scale in (1., 4096., .0001):
        base = prepare_retessellation_base(canonical=coords*scale,
            base_faces=np.empty((0, 3), np.int32), neighbors=[[1], [0], [], [], [], [], []])
        for step in range(7):
            used = rng.integers(0, 3, len(edges), dtype=np.int32)
            params = dict(canonical=base.canonical, base_faces=base.base_faces,
                neighbors=base.neighbors, base_context=base, candidate_edges=edges,
                edge_used=used, ordering=rng.permutation(len(edges)),
                inside_vertices=np.array([0, 1, 2, 3]), inside_discarded=rng.random(4) < .2,
                border_vertices=np.array([4]), hull_vertices=np.array([4, 5, 0]),
                vertex_rip=rng.random(7) < .1, fixed_mapping=rng.random(7) < .8,
                mode="all", blocker_scan_backend="numba")
            expected = retessellate_ordered_edges(**params, blocker_scan_audit=True)
            actual = retessellate_ordered_edges(**params)
            for key in ("retessellation_trace", "neighbors", "rounds", "prepared_copied_rows",
                        "blocker_scan_calls", "blocker_predicate_calls"):
                assert actual[key] == expected[key], (scale, step, key)
            for key in ("edge_used", "marks", "selected_edges", "selected_vertices", "faces"):
                np.testing.assert_array_equal(actual[key], expected[key])
            assert all(isinstance(row, list) for row in actual["neighbors"])
