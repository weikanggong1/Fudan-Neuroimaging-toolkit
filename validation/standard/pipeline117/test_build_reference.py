"""Lock down the GPU 1.0.1 configuration independently of an FSL installation."""

import runpy
import subprocess
import sys
from pathlib import Path


def test_disabled_mask_and_bias_sentinels(tmp_path):
    here = Path(__file__).resolve().parent
    source = here.parents[1] / "dmri_pipeline" / "public10_20261002"
    build = tmp_path / "drivers"
    subprocess.run(
        [sys.executable, str(here / "build_reference.py"), str(source), str(build)],
        check=True,
    )
    raw = (build / "raw.py").read_text()
    compile(raw, "raw.py", "exec")
    assert "eddy_cpu" not in raw and 'binaries["eddy_cuda"], "diffusion"' in raw
    assert "mmorf_cpu" not in (build / "registration.py").read_text()
    write_config = runpy.run_path(str(build / "registration.py"))["write_config"]
    config = tmp_path / "registration.ini"
    # The configuration writer serializes filenames without reading any images.
    write_config(
        config,
        t1_brain=Path("brain.nii.gz"),
        native_tensor=Path("tensor.nii.gz"),
        t1_reference=Path("t1_ref.nii.gz"),
        tensor_reference=Path("tensor_ref.nii.gz"),
        t1_matrix=Path("t1.mat"),
        tensor_matrix=Path("fa.mat"),
        identity=Path("eye.mat"),
        output_dir=Path("output"),
    )
    fields = dict(line.split("=", 1) for line in config.read_text().splitlines())
    values = {key.strip(): value.strip() for key, value in fields.items()}
    assert values["estimate_bias"] == values["use_implicit_mask"] == "0"
    assert values["bias_out"] == "NULL"
    for role in ("ref_scalar", "mov_scalar", "ref_tensor", "mov_tensor"):
        assert values["mask_" + role] == "NULL"
        assert values["use_mask_" + role].split() == ["0"] * 5
    assert (values["optimiser_lowres"], values["optimiser_hires"]) == ("LM", "MM")
