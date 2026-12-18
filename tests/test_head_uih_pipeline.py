"""Regression tests for metadata, routing, signed native voxels and field inversion."""
import json
from pathlib import Path

import nibabel as nb
import numpy as np
import pytest
import torch

from fnit.head_fnit.dicom import _series, _copy_image, _clean, _label, organize
from fnit.head_fnit.engine.src.t1_inverse import invert_t1


@pytest.mark.parametrize("name, role", [
    ("qsm_tra_test_QSM","QSM"), ("qsm_tra_test_M","mag"), ("qsm_tra_test_LOCALP","LocalPhase"),
    ("qsm_tra_test_SWI_C","SWIcombined"), ("qsm_tra_test_P","phase"),
])
def test_routing(name, role):
    assert _series(dict(ProtocolName="qsm_tra_test",SeriesDescription=name))==role


def test_no_projection_or_identifiers():
    assert _series(dict(ProtocolName="tof3d_head",SeriesDescription="TOF_MIP")) is None
    assert _clean(dict(PatientName="x", AcquisitionTime=456, Units="ppb")) == {"Units":"ppb"}
    for val in ("../test", "sub-/test", "A/B"):
        with pytest.raises(ValueError):
            _label(val,"sub")


def test_scaled_signed_image(tmp_path):
    voxels=np.arange(-30,30,dtype=np.int16).reshape(5,4,3)
    source=nb.Nifti1Image(voxels,np.eye(4))
    source.header.set_slope_inter(.25,-10.)
    source.header["descrip"]="example"
    a,b=tmp_path/"test.nii.gz",tmp_path/"clean.nii.gz"
    nb.save(source,a)
    _copy_image(a,b)
    assert np.array_equal(nb.load(b).get_fdata(),nb.load(a).get_fdata())
    assert not nb.load(b).header["descrip"].item()


def test_conflicting_selection(tmp_path):
    for i in range(2):
        src=tmp_path/f"test{i}.json"
        src.write_text(json.dumps(dict(Manufacturer="UIH",ProtocolName="t1_gre_fsp_test")))
        src.with_suffix(".nii.gz").touch()
    with pytest.raises(ValueError,match="one acquisition"):
        organize(tmp_path,tmp_path/"new","sub-test","ses-test")


@pytest.mark.parametrize("flip",[1,-1])
def test_inverse_identity_in_scaled_coordinates(flip):
    shape=(9,10,11)
    native=nb.Nifti1Image(np.ones(shape,np.float32),np.diag([flip,1.,1.,1.]))
    mask=nb.Nifti1Image(np.ones(shape,np.uint8),np.diag([-1.,1.,1.,1.]))
    field=nb.Nifti1Image(np.zeros(shape+(3,),np.float32),mask.affine)
    result=invert_t1(native,field,np.eye(4),mask,device="cpu")
    assert not np.any(result.image.get_fdata())
    assert result.qc["in_FOV"]==1 and result.qc["converged"]
    with pytest.raises(ValueError,match="T1 registration"):
        invert_t1(native,field,np.zeros((4,4)),mask,device="cpu")

