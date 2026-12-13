"""Exactness checks for patch-only face-normal updates, not benchmark data."""
from unittest.mock import patch

import numpy as np
import pytest

from fnit.recon_all import topology_defect_mri_match as mri
from fnit.recon_all import topology_defect_smooth as smooth
from fnit.recon_all.place_surface_normals import FaceNormalTopology


def _mesh():
    xyz = np.array([[3.2, 3, 4], [4, 3, 3], [3, 4, 3.25], [2, 2, 2],
                    [1, 1, 1], [5, 2, 1], [4, 5, 6], [0, 0, 0]], np.float32)
    # A repeated corner, a shared face, disconnected faces and a zero-area face.
    faces = np.array([[4, 5, 6], [0, 2, 1], [0, 1, 3], [6, 5, 4],
                      [0, 0, 2], [0, 3, 2], [1, 2, 3], [4, 6, 7]], np.int32)
    inside = np.array([2, 0], np.int32)
    return xyz, faces, inside, [[0, 1, 3], [2, 1, 3]]


def test_ordered_union_does_not_deduplicate_incident_corners():
    xyz, faces, inside, _ = _mesh()
    offsets, ids = smooth._incident_arrays(faces=faces, vertex_count=len(xyz))
    active = smooth._incident_face_subset(len(faces), inside, offsets, ids)
    np.testing.assert_array_equal(active, [1, 2, 4, 5, 6])
    np.testing.assert_array_equal(ids[offsets[0]:offsets[1]], [1, 2, 4, 4, 5])
    buffer = np.full((len(faces), 3), np.nan, np.float32)
    smooth._update_face_normals(xyz, faces, active, buffer)
    assert np.isfinite(buffer[active]).all()
    assert np.isnan(buffer[[0, 3, 7]]).all()


@pytest.mark.parametrize("cached", [False, True])
def test_patch_matches_all_faces_for_25_and_40_steps(cached):
    xyz, faces, inside, neighbors = _mesh()
    initial = xyz.copy()
    topology = FaceNormalTopology(faces, len(xyz)) if cached else None
    volume = np.arange(9**3, dtype=np.uint16).reshape(9, 9, 9).astype(np.uint8)
    inv = np.eye(4, dtype=np.float64)

    def run():
        smoothed = smooth.defect_smooth_type2(xyz, faces, inside, neighbors, -.1, -.2,
                                               topology=topology)
        arguments = (smoothed, faces, inside, neighbors, volume, inv, 100., 60.)
        fitted = mri.defect_mri_match(*arguments, topology=topology)
        steps = []

        def accept(current, proposal, iteration):
            steps.append((iteration, current.tobytes(), proposal.tobytes()))
            return proposal

        repeated = mri.defect_mri_match(*arguments, topology=topology, step_acceptor=accept)
        assert len(steps) == 40 and fitted.tobytes() == repeated.tobytes()
        for output in (smoothed, fitted):
            assert output.dtype == np.float32 and not np.shares_memory(output, xyz)
            fixed = np.setdiff1d(np.arange(len(xyz)), inside)
            assert output[fixed].tobytes() == initial[fixed].tobytes()
        return smoothed.tobytes(), fitted.tobytes(), steps

    actual = run()
    with patch.object(smooth, "_incident_face_subset", return_value=np.arange(len(faces))), \
         patch.object(mri, "_incident_face_subset", return_value=np.arange(len(faces))):
        assert actual == run()
    assert xyz.tobytes() == initial.tobytes()


def test_mri_empty_incidence_and_odd_iteration_buffers():
    xyz, faces, _, _ = _mesh()
    inside = np.array([7], np.int32)
    args = (xyz, faces[:-1], inside, [[4, 5]], np.zeros((9, 9, 9), np.uint8), np.eye(4), 100., 60.)
    actual = mri.defect_mri_match(*args, iterations=3)
    with patch.object(mri, "_incident_face_subset", return_value=np.arange(len(faces) - 1)):
        expected = mri.defect_mri_match(*args, iterations=3)
    assert actual.tobytes() == expected.tobytes()
    assert actual[:-1].tobytes() == xyz[:-1].tobytes()
