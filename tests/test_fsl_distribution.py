"""Distribution contracts. Source licence attachments stay outside the import tree."""
import hashlib
import json
from pathlib import Path
import tarfile


ROOT = Path(__file__).resolve().parents[1]


def test_fsl_sources_are_complete_and_outside_runtime():
    assert not (ROOT / "src/fnit/_vendor_fsl").exists()
    assert not (ROOT / "src/fnit/fast/upstream_fast4").exists()
    sources = ROOT / "licenses/fsl"
    manifest = json.loads((sources / "manifest.json").read_text())
    meta = manifest["archive"]
    archive = sources / meta["name"]
    assert archive.stat().st_size == meta["bytes"]
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == meta["sha256"]
    expected = {}
    for entry in manifest["components"]:
        directory = entry["directory"]
        assert not directory.startswith("sources/mmorf-")
        assert len(entry["files"]) == entry["file_count"]
        assert sum(f["bytes"] for f in entry["files"].values()) == entry["content_bytes"]
        for name, details in entry["files"].items():
            key = f"{directory}/{name}"
            assert key not in expected
            expected[key] = details
    assert len(expected) == meta["file_count"] == 705
    with tarfile.open(archive, mode="r|xz") as bundle:
        for item in bundle:
            assert item.isfile() and not item.name.startswith("/") and ".." not in Path(item.name).parts
            entry = expected.pop(item.name)
            assert item.size == entry["bytes"]
            data = bundle.extractfile(item).read()
            assert hashlib.sha256(data).hexdigest() == entry["sha256"], item.name
    assert not expected
