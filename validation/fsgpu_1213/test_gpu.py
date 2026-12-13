"""Protocol checks only. All reported timings and metrics use real NIfTI images."""
import json
import pytest

from . import JOBS, command, digest, validate_receipt


def fixture(tmp_path, name):
    exe, framework, models = JOBS[name]
    first = tmp_path / "sub-01_ses-test_T1w.nii.gz"
    other = tmp_path / "sub-02_ses-test_T1w.nii.gz"
    args = command(name, first, other)
    script = "inference.py" if name == "FNIT_WMHSynthSeg" else exe
    uuid = "GPU-00000000-0000-0000-0000-000000000001"
    proof = dict(visible=uuid, framework=framework, gpu="NVIDIA H200", version="test",
                 conv3d=1, allocated=10**8, tf32=True)
    (tmp_path / "execution.json").write_text(json.dumps(proof))
    (tmp_path / "native.nii.gz").write_bytes(b"output")
    (tmp_path / "reference.log").write_bytes(b"Conv3D on GPU:0")
    return dict(
        subject="sub-01", function=name, host="test", reference_device="cuda",
        reference_gpu=proof["gpu"], gpu_uuid=uuid, version="8.2.0", proof=proof,
        argv=args, cmd=["python", "gpu.py", script, framework, *args[1:]],
        inputs=["a"*64] * (2 if name == "FNIT_SynthMorph" else 1),
        models={k: "b"*64 for k in models}, executable="d"*64, script="e"*64,
        wrapper="f"*64, seconds=1, returncode=0, log=digest(tmp_path / "reference.log"),
        output=digest(tmp_path / "native.nii.gz"),
    )


@pytest.mark.parametrize("name", JOBS)
def test_gpu_command_and_receipt(tmp_path, name):
    receipt = fixture(tmp_path, name)
    argv = receipt["argv"]
    assert "--cpu" not in argv and "--crop" not in argv
    assert ("--parc" in argv) == (name == "FNIT_SynthSegPlus")
    assert ("-g" in argv) == (name in ("FNIT_SynthStrip", "FNIT_SynthMorph"))
    assert ("cuda" in argv) == (name == "FNIT_WMHSynthSeg")
    validate_receipt(receipt, name, "sub-01", tmp_path)


@pytest.mark.parametrize("problem", [
    "host", "gpu", "seconds", "extra-flag", "conv", "fallback", "device",
    "missing", "output", "log", "model", "allocation", "mismatched-user", "wrong-args",
])
def test_reject_incomplete_or_changed_reference(tmp_path, problem):
    name = "FNIT_SynthSeg"
    receipt = fixture(tmp_path, name)
    if problem == "host":
        receipt["host"] = ""
    elif problem == "gpu":
        receipt["gpu_uuid"] = "not-a-uuid"
    elif problem == "seconds":
        receipt["seconds"] = float("nan")
    elif problem == "extra-flag":
        receipt["argv"].append("--cpu")
    elif problem == "conv":
        receipt["proof"]["conv3d"] = 0
    elif problem == "fallback":
        receipt["proof"]["framework"] = "cpu"
    elif problem == "device":
        receipt["reference_device"] = "cpu"
    elif problem == "missing":
        (tmp_path / "execution.json").unlink()
    elif problem == "output":
        (tmp_path / "native.nii.gz").write_bytes(b"changed")
    elif problem == "log":
        (tmp_path / "reference.log").write_bytes(b"changed")
    elif problem == "model":
        receipt["models"].clear()
    elif problem == "allocation":
        receipt["proof"]["allocated"] = 20_000_000_001
    elif problem == "mismatched-user":
        receipt["subject"] = "sub-02"
    else:
        receipt["cmd"][-1] = "--cpu"
    with pytest.raises(ValueError):
        validate_receipt(receipt, name, "sub-01", tmp_path)


@pytest.mark.parametrize("name", ["FNIT_WMHSynthSeg", "FNIT_SynthStrip"])
@pytest.mark.parametrize("free", [[81920, 92000], [92000, 81919], [81000, 92000], [90000]])
def test_extended_budget_requires_wmh_and_two_idle_samples(tmp_path, name, free):
    record = fixture(tmp_path, name)
    record.update(reference_limit_bytes=48 * 2**30, free_mib_samples=free,
                  gpu_uuid_samples=[record["gpu_uuid"]] * 2, utilization_samples=[0, 1],
                  no_active_compute=True)
    record["proof"].update(reference_limit_bytes=48 * 2**30, allocated=35 * 2**30,
                           reserved=36 * 2**30, tf32=False, conv_dtype="float32")
    path = tmp_path / "execution.json"
    path.write_text(json.dumps(record["proof"]))
    if name == "FNIT_WMHSynthSeg" and len(free) == 2 and min(free) >= 81920:
        validate_receipt(record, name, "sub-01", tmp_path)
    else:
        with pytest.raises(ValueError):
            validate_receipt(record, name, "sub-01", tmp_path)
    record["proof"]["allocated"] = 48 * 2**30 + 1
    path.write_text(json.dumps(record["proof"]))
    with pytest.raises(ValueError):
        validate_receipt(record, name, "sub-01", tmp_path)


def test_large_wmh_does_not_change_default_limit(tmp_path):
    name = "FNIT_WMHSynthSeg"
    record = fixture(tmp_path, name)
    record["proof"]["allocated"] = 20_000_000_001
    (tmp_path / "execution.json").write_text(json.dumps(record["proof"]))
    with pytest.raises(ValueError):
        validate_receipt(record, name, "sub-01", tmp_path)


@pytest.mark.parametrize("script,args,pool_mib", [
    ("mri_synthseg", [], 18432),
    ("mri_synthseg", ["--parc"], 18880),
    ("mri_synthsr", [], 17200),
    ("mri_synthmorph", [], 17200),
])
def test_tf_pool_stays_under_20gb(script, args, pool_mib, tmp_path, monkeypatch):
    """Configuration control only. No real device or inference is involved."""
    import sys
    from types import SimpleNamespace
    from . import gpu

    configured = []
    experimental = SimpleNamespace(
        get_device_details=lambda _: {"device_name": "NVIDIA H200"},
        tensor_float_32_execution_enabled=lambda: True,
        get_memory_info=lambda _: {"peak": 1},
    )
    config = SimpleNamespace(
        experimental=experimental, list_physical_devices=lambda _: [0],
        set_logical_device_configuration=lambda _, values: configured.extend(values),
        LogicalDeviceConfiguration=lambda memory_limit: memory_limit,
    )
    fake = SimpleNamespace(
        config=config, __version__="test",
        debugging=SimpleNamespace(set_log_device_placement=lambda _: None),
    )
    monkeypatch.setitem(sys.modules, "tensorflow", fake)
    monkeypatch.setattr(sys, "argv", ["gpu.py", script, "tensorflow", *args])
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "unit-test")
    monkeypatch.setenv("TF_CUDNN_WORKSPACE_LIMIT_IN_MB", "1024")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(gpu.runpy, "run_path", lambda *args, **kwargs: None)
    with pytest.raises(RuntimeError, match="wrote no output"):
        gpu.main()
    proof = json.loads((tmp_path / "execution.json").read_text())
    assert sys.argv == [script, *args]
    assert configured == [pool_mib] == [proof["pool_limit_mib"]]
    assert pool_mib * 2**20 < 20_000_000_000
    if script == "mri_synthseg":
        assert proof["cudnn_workspace_limit_mib"] == 256
        assert gpu.os.environ["TF_CUDNN_WORKSPACE_LIMIT_IN_MB"] == "256"
    else:
        assert "cudnn_workspace_limit_mib" not in proof
        assert gpu.os.environ["TF_CUDNN_WORKSPACE_LIMIT_IN_MB"] == "1024"


@pytest.mark.parametrize("key,change", [
    ("free_mib_samples", [81920, 81919]),
    ("gpu_uuid_samples", ["A", "B"]),
    ("utilization_samples", [1, 24]),
    ("utilization_samples", [1]),
    ("no_active_compute", False),
    ("tf32", True),
    ("conv_dtype", "float16"),
    ("reserved", 48 * 2**30 + 1),
    ("reserved", 30 * 2**30),
    ("reference_limit_bytes", 49 * 2**30),
])
def test_wmh_reject_mismatched_budget_or_fp32_evidence(tmp_path, key, change):
    name = "FNIT_WMHSynthSeg"
    record = fixture(tmp_path, name)
    record.update(reference_limit_bytes=48 * 2**30, free_mib_samples=[81920, 83000],
                  gpu_uuid_samples=[record["gpu_uuid"]] * 2, utilization_samples=[0, 1],
                  no_active_compute=True)
    record["proof"].update(reference_limit_bytes=48 * 2**30, allocated=35 * 2**30,
                           reserved=36 * 2**30, tf32=False, conv_dtype="float32")
    target = record if key in record else record["proof"]
    target[key] = change
    (tmp_path / "execution.json").write_text(json.dumps(record["proof"]))
    with pytest.raises(ValueError):
        validate_receipt(record, name, "sub-01", tmp_path)


@pytest.mark.parametrize("condition", ["idle", "uuid", "low", "busy", "active"])
def test_full_volume_slot_checks_same_idle_card_twice(tmp_path, monkeypatch, condition):
    from . import run

    # Replace the lock location and the device query only for this scheduler test.
    monkeypatch.setattr(run, "Path", lambda _: tmp_path / "slot.lock")
    clock = [0.0]
    monkeypatch.setattr(run.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(run.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    replies = [
        "NVIDIA H200, GPU-A, 0, 81920", "",
        {"uuid": "NVIDIA H200, GPU-B, 0, 81920", "low": "NVIDIA H200, GPU-A, 0, 81919",
         "busy": "NVIDIA H200, GPU-A, 24, 81920"}.get(condition, "NVIDIA H200, GPU-A, 1, 81920"),
        "1234" if condition == "active" else "",
    ]
    monkeypatch.setattr(run.subprocess, "check_output", lambda *args, **kwargs: replies.pop(0))
    if condition == "idle":
        with run.gpu_slot(0, 2, large_wmh=True) as samples:
            assert samples == (("GPU-A", 81920, 0), ("GPU-A", 81920, 1))
    else:
        with pytest.raises(TimeoutError):
            with run.gpu_slot(0, 2, large_wmh=True):
                pytest.fail("Rejected device was incorrectly accepted")
