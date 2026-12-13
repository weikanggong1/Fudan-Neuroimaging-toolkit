"""CPU checks for FNIRT batch ordering, input protection and accounting."""

import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture
def batch(tmp_path):
    script = Path(__file__).resolve().parents[2]/"tools/fnirt_batch.py"
    spec = importlib.util.spec_from_file_location("fnirt_batch", script)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    (tmp_path/"a.nii").touch()
    return tool


def args(tmp_path, *rows, device="cpu"):
    manifest = tmp_path/"cases.json"
    manifest.write_text(json.dumps([dict({"input": "a.nii", "reference": "a.nii"}, **row)
                                    for row in rows]))
    return ["--manifest", str(manifest), "--output-dir", str(tmp_path/"out"), "--device", device]


@pytest.mark.parametrize("second", [{"name": n} for n in ("../x", "", "A", "aux.txt", "summary.json", "x\\y")]
                         + [{"name": "b", "config": "gm"}, {"name": "b", "input": "missing"}])
def test_preflight_all_cases_before_creating_outputs(batch, tmp_path, second):
    with pytest.raises(ValueError):
        batch.main(args(tmp_path, {"name": "a"}, second))
    assert not (tmp_path/"out").exists()


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_every_case_once_including_first(batch, tmp_path, monkeypatch, device):
    events = []
    monkeypatch.setattr(batch.torch.cuda, "synchronize", lambda d: events.append("sync"))

    def register(**kw):
        assert kw["input"] == (tmp_path/"a.nii").resolve() and not kw["overwrite"]
        events.append(kw["config"])
        for key in ("cout", "iout", "jout"):
            kw[key].touch(exist_ok=False)

    monkeypatch.setattr(batch, "FNIT_fnirt", register)
    options = args(tmp_path, {"name": "a"}, {"name": "b", "config": "t1", "refmask": "a.nii"}, device=device)
    batch.main(options)
    assert events == (["default", "t1"] if device == "cpu" else ["sync", "default", "sync", "sync", "t1", "sync"])
    root = tmp_path/"out"
    report = json.loads((root/"summary.json").read_text())
    assert [r["name"] for r in report["cases"]] == ["a", "b"]
    assert report["sum_case_seconds"] == sum(r["seconds"] for r in report["cases"])
    assert {p.name for p in (root/"a").iterdir()} == {"coef.nii", "out.nii", "jac.nii", "summary.json"}
    with pytest.raises(FileExistsError):
        batch.main(options)


def test_failure_is_recorded_and_stops_batch(batch, tmp_path, monkeypatch):
    def fail(**kwargs):
        raise RuntimeError("failed")

    monkeypatch.setattr(batch, "FNIT_fnirt", fail)
    with pytest.raises(RuntimeError, match="failed"):
        batch.main(args(tmp_path, {"name": "a"}, {"name": "b"}))
    case = json.loads((tmp_path/"out/summary.json").read_text())["cases"][0]
    assert not case["ok"] and "failed" in case["error"]
    assert not (tmp_path/"out/b").exists()
