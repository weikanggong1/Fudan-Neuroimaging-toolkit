"""FIRST interface and model identity checks. Real-image scoring lives in validation/first."""
from pathlib import Path
import pytest
from fnit.first import FNIT_first
from fnit.first._resources import FILES
from fnit.first.model import LABELS, model_spec
from fnit.first.registration import check_resource


def test_model_integrity():
    assert len(LABELS) == len(set(LABELS.values())) == 15
    assert set(FILES) == {model_spec(k)[0] for k in LABELS} | {
        k for k in FILES if k.startswith("standard/")}
    assert len(FILES) == 17
    for name, (size, digest) in FILES.items():
        assert not Path(name).is_absolute() and ".." not in Path(name).parts
        assert size > 0 and len(bytes.fromhex(digest)) == 32


def test_input_guards(tmp_path):
    with pytest.raises(ValueError, match="resource tree"):
        FNIT_first(tmp_path/"input.nii.gz", tmp_path/"data"/"results",
                   resources=tmp_path/"data")
    with pytest.raises(ValueError, match="NIfTI"):
        FNIT_first(tmp_path/"missing.nii.gz", tmp_path/"out",
                   resources=tmp_path/"data")
    key = next(iter(FILES))
    path = tmp_path/key
    path.parent.mkdir(parents=True)
    path.touch()
    with pytest.raises(ValueError, match="mismatch"):
        check_resource(tmp_path, key)


def test_incident_faces_follow_fixed_order_and_pad():
    import numpy as np
    from fnit.first.model import _incident_faces

    # A mesh topology contract, independent of image-level validation.
    faces = np.array([[2, 0, 1], [0, 3, 1], [2, 3, 0]])
    incident = _incident_faces(faces, 4)
    np.testing.assert_array_equal(incident, [[1, 0, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
    with pytest.raises(ValueError, match="indices"):
        _incident_faces(faces, 3)
    with pytest.raises(ValueError, match="valence"):
        _incident_faces(faces, 5)
