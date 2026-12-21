"""CPU contracts for the mesh entry point. Fixture geometry is not benchmark data."""
import inspect
import json
from pathlib import Path

import nibabel.freesurfer.io as fs
import numpy as np
import pytest
import torch

from fnit.recon_all import FNIT_recon_all, mesh_recon_gpu, native_free
from fnit.recon_all.mesh_outputs import extended_paths


@pytest.fixture
def demo(tmp_path, monkeypatch):
    t1, subject = tmp_path / "t1.nii", tmp_path / "subject"
    t1.write_bytes(b"input")
    weights, assets = tmp_path / "weights", tmp_path / "assets"
    weights.mkdir()
    assets.mkdir()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.delenv("PYTORCH_NO_CUDA_MEMORY_CACHING", raising=False)
    assert not hasattr(native_free, "_native_binary")

    def install(fault=None):
        def fake(input_path, output, resources, *, weights_dir, device, local_mesh_repair):
            assert (input_path, output, resources) == (t1, subject, assets)
            assert weights_dir == weights and device == "cuda:0"
            assert local_mesh_repair is True
            for name in extended_paths():
                path = output / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"fixture")
            (output / "stats/aseg.stats").write_text("".join(
                f"# Measure {name}, description, demo, 0, unit\n"
                for name in ("lhSurfaceHoles", "rhSurfaceHoles", "SurfaceHoles")))
            points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
            faces = np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]], np.int32)
            for h in ("lh", "rh"):
                for key in ("orig", "white", "pial", "sphere.reg"):
                    triangles = faces[::-1] if fault == "order" and key == "white" else faces
                    fs.write_geometry(str(output / f"surf/{h}.{key}"), points, triangles)
            report = dict(
                profile="experimental-mesh-extended", complete_recon_all=False,
                input_sha256="a" * 64, verified_assets={}, seconds={"test": 0.1},
                precision="FP32", limitations=["research"], peak_allocated_bytes=20,
                peak_reserved_bytes=30, screen_pass=fault != "screen",
                registration={h: {"native": {"flips": 0}, "registered": {"flips": 0}}
                              for h in ("lh", "rh")},
                intersection_screen={h + ".between": {"final": [0, 0, 0, 0]} for h in ("lh", "rh")},
                generated=extended_paths(), missing=[], all_paths_present=True)
            if fault == "flip":
                report["registration"]["rh"]["native"]["flips"] = 1
            if fault == "empty":
                (output / "surf/rh.orig.nofix").write_bytes(b"")
            if fault == "residual":
                report["intersection_screen"]["lh.between"]["final"][2] = 1
            (output / "mesh_report.json").write_text(json.dumps(report))
            return report
        monkeypatch.setattr(mesh_recon_gpu, "run_mesh_recon", fake)

    # Exercise the exact same grid logic on CPU in this fake-CUDA fixture.
    from fnit.recon_all import mesh_validation_grid as grid
    real = grid.mark_mesh_intersections
    monkeypatch.setattr(grid, "mark_mesh_intersections",
                        lambda v, f, **kw: real(v, f, device="cpu"))
    install()
    return (t1, subject, weights, assets), install


@pytest.mark.parametrize("cli", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
def test_single_entry_reports_both_manifests(demo, cli, explicit, capsys):
    args, _ = demo
    t1, subject, weights, assets = args
    assert FNIT_recon_all is native_free.run_recon_all_python
    assert inspect.signature(FNIT_recon_all).parameters["backend"].default == "mesh"
    if cli:
        native_free.main([str(t1), str(subject), "--threads", "1",
                          "--weights-dir", str(weights), "--assets-dir", str(assets),
                          *(["--backend", "mesh"] if explicit else [])])
        result = json.loads(capsys.readouterr().out)
    else:
        result = FNIT_recon_all(*args, threads=1, **({"backend": "mesh"} if explicit else {}))
    assert result == json.loads((subject / "fnit-native-free-run.json").read_text())
    assert result["backend"] == "mesh" and not result["native_programs_used"]
    assert result["status"] == "complete" and not result["genetic_search"]
    assert result["output_validation"]["present"] == len(result["outputs"]) == 138
    assert result["extended_output_validation"]["present"] == len(result["extended_outputs"]) == 261
    assert result["mesh_validation"]["status"] == "passed"
    assert result["thread_budget"]["restoration_complete"]
    assert result["stage_program_boundary"]["enabled"]
    assert result["page_policy"] in {"disabled_for_command", "inherited"}
    assert result["numeric_validation"]["status"] == "not_run"
    assert not json.loads((subject / "mesh_report.json").read_text())["complete_recon_all"]


@pytest.mark.parametrize("fault", ["order", "screen", "residual", "flip", "empty"])
def test_failure_cannot_publish_success(demo, fault):
    args, install = demo
    install(fault)
    with pytest.raises(RuntimeError):
        FNIT_recon_all(*args, backend="mesh", threads=1)
    path = args[1] / "fnit-native-free-run.json"
    failure = json.loads(path.read_text())
    assert failure["status"] == "failed" and failure["failed_stage"]
    assert failure["thread_budget"]["restoration_complete"]
    with pytest.raises(ValueError, match="empty"):
        FNIT_recon_all(*args, backend="mesh", threads=1)
    assert json.loads(path.read_text()) == failure


@pytest.mark.parametrize("option", [{"device": "cpu"}, {"native_bin_dir": Path("bin")},
                                    {"topology_backend": "python-ga"}])
def test_invalid_combinations_do_not_start_reconstruction(demo, option):
    args, _ = demo
    with pytest.raises(ValueError if "device" in option else TypeError):
        FNIT_recon_all(*args, backend="mesh", threads=1, **option)
    assert not args[1].exists()
