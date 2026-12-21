"""HEAD susceptibility input contracts and numerical regression tests."""
import json
from pathlib import Path

import nibabel as nb
import numpy as np
import pytest
import torch

from fnit.head_qsm.field import field_estimate
from fnit.head_qsm.reconstruct import acquisition, check_echoes, reconstruct_files
from fnit.head_qsm.support import native_support, positive_sn


def test_quantized_zeros_require_original_neighbors():
    chi = torch.ones((9, 9, 9))
    chi[4, 4, 4] = 0
    chi[0] = 0
    chi[6, 6, 6:8] = 0
    fit = torch.ones_like(chi, dtype=torch.bool)
    support, info = native_support(chi, fit, integer_uih=True)
    assert support[4, 4, 4] and not support[0].any() and not support[6, 6, 6:8].any()
    assert info["retained_zero"] == 1
    fit[4, 4, 4] = False
    assert not native_support(chi, fit, integer_uih=True)[0][4, 4, 4]
    assert not native_support(chi, fit)[0][4, 4, 4]
    assert torch.equal(native_support(chi, fit, explicit=fit, integer_uih=True)[0], fit)
    with pytest.raises(ValueError):
        native_support(chi, fit, explicit=chi + 2)


def test_same_positive_support_for_nigra():
    chi = torch.arange(-20., 20.)
    t2 = 42 + chi
    mask = torch.ones_like(chi, dtype=torch.bool)
    fit = mask.clone()
    fit[-1] = False
    positive, qc = positive_sn(mask, mask, chi, t2, fit)
    assert positive.sum() == 19 and not positive[20]
    assert qc["paired_t2_count"] == 18 and qc["t2_ms"] == 51.5
    assert qc["anatomical_ppb"] == -.5
    assert positive_sn(mask, mask, -chi.abs(), t2, fit)[1]["t2_ms"] is None


def profile(**changes):
    return {**dict(Manufacturer="SIEMENS", MagneticFieldStrength=3, QSMPhaseSign=1,
                   QSMReadout="monopolar", Units="rad", EchoTime=.005), **changes}


@pytest.mark.parametrize("change", [
    dict(Units="arbitrary"), dict(QSMPhaseSign=True), dict(QSMPhaseSign=0),
    dict(QSMReadout="bipolar"), dict(ImagingFrequency=63.8), dict(QSMB0Direction=[1, 2, 3]),
    dict(PhaseHighPassFiltered=True), dict(ImageType=["LocalP"]), dict(ImageType="SWI"),
])
def test_unverified_phase_rejected(change):
    with pytest.raises(ValueError):
        acquisition(profile(**change), np.eye(4))


def test_oblique_and_echo_pairing():
    ref = nb.Nifti1Image(np.ones((3, 3, 3)), np.eye(4)[[2, 0, 1, 3]])
    meta = [profile(), profile(EchoTime=.01)]
    assert check_echoes(meta, meta, ref)["b0_direction"] == (0., 1., 0.)
    with pytest.raises(ValueError):
        check_echoes(meta, meta[::-1], ref)
    with pytest.raises(ValueError):
        check_echoes(meta, [meta[0], profile(EchoTime=.01, QSMPhaseSign=-1)], ref)


def test_multichannel_frequency_polarity():
    mask = torch.ones((17, 17, 17), dtype=torch.bool)
    magnitude = torch.ones((*mask.shape, 2, 2))
    hz = torch.linspace(-4., 4., len(mask))[:, None, None].expand_as(mask)
    te = torch.tensor([.004, .013])
    p = hz[..., None, None] * te[:, None] * (2*torch.pi) + torch.tensor([.2, -.3])
    field, reliable, info = field_estimate(magnitude, p, mask, te, [1]*3, 1.e8, 1)
    assert info["channels"] == 2 and reliable.all()
    torch.testing.assert_close(field, hz*10, atol=.001, rtol=.001)
    flip = field_estimate(magnitude, p, mask, te, [1]*3, 1.e8, -1)[0]
    assert torch.equal(-field, flip)


def test_visit_skips_only_ineligible_inversion(tmp_path, monkeypatch):
    engine = Path(__file__).resolve().parents[1]/"src/fnit/head_fnit/engine"
    for folder in ("src", "bench"):
        monkeypatch.syspath_prepend(str(engine/folder))
    from bids_visit import choose_scans
    src = tmp_path/"bids"/"sub-01"/"anat"
    src.mkdir(parents=True)
    def visit():
        return choose_scans(tmp_path/"bids", "sub-01", None, tmp_path/"supplemental")
    def prepare(**kw):
        for i in (1, 2):
            for kind in ("mag", "phase"):
                stem = src/f"sub-01_acq-QSM_echo-{i}_part-{kind}_MEGRE"
                nb.save(nb.Nifti1Image(np.ones((6, 6, 6)), np.eye(4)), str(stem)+".nii.gz")
                meta = profile(EchoTime=i*.005, **kw)
                if kind == "mag":
                    meta.pop("Units")
                stem.with_suffix(".json").write_text(json.dumps(meta))
    prepare()
    plan, files = visit()
    assert plan["gre"] and not plan["t1"] and "QSMReconstruction" in plan["ready"]
    assert sum("_part-phase" in key for key in files) == 2
    vendor = tmp_path/"supplemental"/"sub-01"/"scanner"
    vendor.mkdir(parents=True)
    scanner = vendor/"sub-01_QSM.nii.gz"
    side = vendor/"sub-01_QSM.json"
    nb.save(nb.Nifti1Image(np.ones((6, 6, 6)), np.eye(4)), scanner)
    side.write_text(json.dumps(dict(Units="ppb")))
    assert "QSMReconstruction" in visit()[0]["ready"]
    prepare(Manufacturer="UIH")
    assert "QSM" in visit()[0]["ready"] and "QSMReconstruction" not in visit()[0]["ready"]
    scanner.unlink()
    side.unlink()
    for kw in (dict(Units="arbitrary"), dict(Manufacturer="UIH"), dict(Manufacturer="")):
        prepare(**kw)
        plan, files = visit()
        assert plan["gre"] and "QSM" in plan["skipped"]
        assert not any("_part-phase" in key for key in files)


def test_invalid_mask_and_grid(tmp_path):
    config = tmp_path/"params.json"
    config.write_text(json.dumps(profile(EchoTime=[.005, .01])))
    img = tmp_path/"data.nii.gz"
    mask = tmp_path/"mask.nii.gz"
    nb.save(nb.Nifti1Image(np.ones((6, 6, 6, 2)), np.eye(4)), img)
    for shape in ((5, 6, 6), (6, 6, 6)):
        nb.save(nb.Nifti1Image(np.full(shape, 1.1), np.eye(4)), mask)
        with pytest.raises(ValueError, match="grid|binary"):
            reconstruct_files([img], [img], mask, tmp_path/"out", device="cpu", config=config)


def test_first_echo_mask_across_channels():
    mask = torch.ones((13, 13, 13), dtype=torch.bool)
    magnitude = torch.ones((*mask.shape, 2, 2))
    magnitude[5, 5, 5, 0, :] = 0  # all coils missing at the first echo
    magnitude[6, 6, 6, :, 0] = 0  # the second coil is still usable
    field, valid, info = field_estimate(
        magnitude, torch.zeros_like(magnitude), mask, [.004, .012], [1]*3, 1.e8, 1)
    assert info["mask_count"] == mask.numel() - 1
    assert not valid[5, 5, 5] and valid[6, 6, 6] and torch.count_nonzero(field) == 0


def test_cli_does_not_reinvert_uih(tmp_path):
    config = tmp_path/"params.json"
    config.write_text(json.dumps(profile(Manufacturer="UIH", EchoTime=[.005, .01])))
    img = tmp_path/"echoes.nii.gz"
    nb.save(nb.Nifti1Image(np.ones((8, 8, 8, 2)), np.eye(4)), img)
    with pytest.raises(ValueError, match="UIH"):
        reconstruct_files([img], [img], tmp_path/"mask.nii.gz", tmp_path/"out",
                          config=config, device="cpu")
