"""The output edge convention changes the final mask only."""
from types import SimpleNamespace

import pytest
import torch

from fnit.eddy import EDDYConfig, cli, ukb
from fnit.eddy.fsl2111_strict.warp import _final_fov_mask, unwarp_scan_to_model


def test_output_fov_defaults_and_tolerance():
    assert EDDYConfig().output_fov == "fsl_cuda"
    with pytest.raises(ValueError, match="output_fov"):
        EDDYConfig(output_fov="auto")
    x = torch.tensor([-2e-8, -5e-9, 0, 1, 4, 4 + 5e-9, 4 + 2e-8], dtype=torch.float64)
    coords = torch.stack([x, torch.ones_like(x), torch.ones_like(x)]).view(3, -1, 1, 1)
    assert _final_fov_mask(coords, (5, 3, 3), "fsl_cpu").flatten().tolist() == [
        False, True, True, True, True, True, False]
    assert _final_fov_mask(coords, (5, 3, 3), "fsl_cuda").flatten().tolist() == [
        False, False, False, True, False, False, False]


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else []))
def test_only_final_mask_changes_and_ec_still_limits_pe(axis, device):
    shape = (7, 8, 9)
    scan = torch.arange(504, dtype=torch.float32, device=device).reshape(shape)
    motion = torch.zeros(6, device=device)
    phase = torch.zeros(3, device=device)
    phase[axis] = 1
    # Shift the image by 2 voxels on PE. Final interpolation may extrapolate
    # there, but the rigid transform of the EC field must remain valid.
    args = (scan, motion, torch.zeros(10, device=device), torch.full_like(scan, 40),
            phase, torch.tensor(0.05, device=device), (1., 1., 1.))
    legacy = unwarp_scan_to_model(*args, pe_extrapolation_valid=True)
    default = unwarp_scan_to_model(*args, pe_extrapolation_valid=True, output_fov="fsl_cuda")
    inclusive = unwarp_scan_to_model(*args, pe_extrapolation_valid=True, output_fov="fsl_cpu")
    for old, new in zip(legacy, default):
        assert torch.equal(old, new)
    for index in (0, 2, 3):
        assert torch.equal(default[index], inclusive[index])
    assert inclusive[1].all()
    assert default[1].sum().item() == 5 * 6 * 7
    assert not unwarp_scan_to_model(*args)[1].select(axis, shape[axis] - 2).any()
    motion[axis] = 0.25
    mask = unwarp_scan_to_model(*args, pe_extrapolation_valid=True, output_fov="fsl_cpu")[1]
    assert not mask.select(axis, shape[axis] - 1).any()
    assert mask.select(axis, shape[axis] - 2).all()


@pytest.mark.parametrize("raw", [False, True])
def test_eddy_cli_routes_boundary_option(monkeypatch, raw):
    seen = []

    class Eddy:
        def __init__(self, device, config):
            seen.append((device, config.output_fov))

        def run(self, *args, **kwargs):
            return SimpleNamespace(qc={})

    monkeypatch.setattr(cli, "TorchEDDY", Eddy)
    monkeypatch.setattr(ukb, "TorchEDDY", Eddy)
    monkeypatch.setattr(ukb, "prepare_ukb_eddy", lambda *args, **kwargs: {})
    inputs = (["--raw-dir", "data", "--topup-dir", "topup", "--output-dir", "out"] if raw
              else ["--imain", "dwi", "--mask", "mask", "--acqp", "acq", "--index", "index",
                    "--bvecs", "bvec", "--bvals", "bval", "--out", "out"])
    cli.main([*inputs, "--device", "cpu", "--output-fov", "fsl_cpu"])
    assert seen == [("cpu", "fsl_cpu")]
