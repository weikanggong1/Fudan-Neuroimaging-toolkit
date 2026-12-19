"""Standalone TBSS must preserve the registration grid and public aliases."""
import subprocess
import sys
from types import SimpleNamespace

import nibabel as nib
import numpy as np

from fnit.dmri_pipeline import tbss
from fnit.dmri_pipeline.tbss_dti import MAPS


def test_standalone_import_does_not_load_raw_pipeline():
    subprocess.run([sys.executable, '-c', """
import sys
import fnit
from fnit import dmri_pipeline
from fnit.dmri_pipeline.tbss_dti import FNIT_tbss_dti
assert fnit.FNIT_tbss_dti is dmri_pipeline.FNIT_tbss_dti is FNIT_tbss_dti
assert set(dmri_pipeline.__all__).issubset(dir(dmri_pipeline))
assert 'fnit.dmri_pipeline.pipeline' not in sys.modules
assert 'fnit.eddy' not in sys.modules
assert dmri_pipeline.FNIT_dMRIPipeline is dmri_pipeline.DMRIPipeline
"""], check=True)


def test_reference_decoded_once(monkeypatch, tmp_path):
    values = np.ones((7, 8, 9), np.float32)
    source = nib.Nifti1Image(values, np.eye(4))
    mask = values.copy()
    mask[2, 2, 3] = 0
    template = tmp_path / 'template.nii.gz'
    skeleton = tmp_path / 'skeleton.nii.gz'
    nib.save(nib.Nifti1Image(mask, np.eye(4)), template)
    nib.save(nib.Nifti1Image(values * 2000, np.eye(4)), skeleton)
    reads = []
    original = nib.arrayproxy.ArrayProxy.__array__

    def count(proxy, *args, **kwargs):
        reads.append(str(proxy.file_like))
        return original(proxy, *args, **kwargs)

    monkeypatch.setattr(nib.arrayproxy.ArrayProxy, '__array__', count)
    # Isolate masking and I/O from registration. Identity sampling preserves native support.
    linear = SimpleNamespace(matrix=np.eye(4), moving_to_fixed_world=np.eye(4), qc={})
    nonlinear = SimpleNamespace(coefficient_image=source, nonlinear_jacobian=source, qc={})
    plan = SimpleNamespace(apply=lambda image, **kw: SimpleNamespace(image=image))
    sampler = SimpleNamespace(prepare=lambda *args, **kw: plan)
    monkeypatch.setattr(tbss, 'TorchFLIRT', lambda **kwargs: lambda *a, **kw: linear)
    monkeypatch.setattr(tbss, 'TorchFNIRT', lambda **kwargs: lambda *a: nonlinear)
    monkeypatch.setattr(tbss, 'TorchApplyWarp', lambda **kwargs: sampler)
    engine = tbss.TorchTBSS(device='cpu', config=tbss.TBSSConfig(tensor_only=True))
    result = engine(dict.fromkeys(MAPS, source), template, skeleton)
    assert reads.count(str(template)) == 1
    expected = mask * result.preprocessed_fa.dataobj
    np.testing.assert_array_equal(result.standard_maps['FA'].dataobj, expected)
    np.testing.assert_array_equal(result.skeleton_mask.dataobj, expected)
    for image in result.skeleton_maps.values():
        np.testing.assert_array_equal(image.dataobj, expected)
