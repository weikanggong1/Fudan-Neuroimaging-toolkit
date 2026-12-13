"""The CLI may overlap imports and CUDA setup but must not require a GPU."""

import subprocess
import sys

import pytest

from fnit.fnirt import _startup


def test_help_imports_without_torch():
    subprocess.run([sys.executable, "-c", """
import sys
from fnit.fnirt.cli import build_parser
assert "--device" in build_parser().format_help()
assert "torch" not in sys.modules
"""], check=True)


@pytest.mark.parametrize("device,execution", [
    ("cpu", "optimized"), (None, "optimized"), ("cuda:0", "reference"),
    ("invalid", "optimized"),
])
def test_no_driver_probe_on_other_paths(monkeypatch, device, execution):
    monkeypatch.setattr(_startup, "sys", type("System", (), {"platform": "linux", "modules": {}}))
    monkeypatch.setattr(_startup, "_prepare", lambda _: pytest.fail("probed CUDA"))
    _startup.prepare_cuda(device, execution)


def test_release_even_when_torch_cannot_attach(monkeypatch):
    import torch

    events = []
    monkeypatch.setattr(_startup, "sys", type("System", (), {"platform": "linux", "modules": {}}))
    monkeypatch.setattr(_startup, "_prepare", lambda index: (events.append, index))

    def no_driver(*args, **kwargs):
        raise RuntimeError("driver not available")

    monkeypatch.setattr(torch, "empty", no_driver)
    _startup.prepare_cuda("cuda:2", "optimized")
    assert events == [2]


def test_release_when_compilation_fails(monkeypatch):
    from fnit.fnirt import _cuda

    class Driver:
        def __init__(self):
            self.events = []

        def cuDevicePrimaryCtxRetain(self, pointer, device):
            self.events.append("retain")
            return 0

        def cuDevicePrimaryCtxRelease_v2(self, device):
            self.events.append("release")
            return 0

        def __getattr__(self, name):
            return lambda *args: 0

    def unavailable(*args):
        raise _cuda.CudaUnavailable("NVRTC unavailable")

    driver = Driver()
    monkeypatch.setattr(_startup.ct, "CDLL", lambda name: driver)
    monkeypatch.setattr(_cuda, "_compile", unavailable)
    with pytest.raises(_cuda.CudaUnavailable):
        _startup._prepare(0)
    assert driver.events == ["retain", "release"]
