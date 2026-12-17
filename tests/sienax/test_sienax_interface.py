"""Check the public interface without passing an artificial MRI to the workflow."""
import pytest
from fnit import FNIT_sienax
from fnit.sienax import run
from fnit.sienax._tissue import TEMPLATES, TEMPLATE_SHA


def test_sienax_metadata():
    assert FNIT_sienax is run
    assert set(TEMPLATES) == set(TEMPLATE_SHA) == {"pgrey", "vcsf"}
    assert all(len(bytes.fromhex(h)) == 32 for h in TEMPLATE_SHA.values())


def test_sienax_rejects_input_overwrite(tmp_path):
    anat, assets = tmp_path/"anat", tmp_path/"assets"
    for folder in [anat, assets]:
        with pytest.raises(ValueError, match="separate"):
            run(anat, assets, folder)

