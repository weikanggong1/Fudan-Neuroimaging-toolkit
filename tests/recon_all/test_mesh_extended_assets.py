"""The offline mesh preflight verifies every file again, even after a successful call."""
import hashlib
import threading

import pytest

from fnit.recon_all import mesh_extended_gpu as mesh


def test_parallel_catalogue_checks_every_digest(monkeypatch, tmp_path):
    names = ("a.pt", "b.txt", "c.txt")
    for name in names:
        (tmp_path / name).write_bytes(name.encode())

    def checksum(k):
        return hashlib.sha256(k.encode()).hexdigest()

    monkeypatch.setattr(mesh, "WEIGHTS", names[:1])
    monkeypatch.setattr(mesh, "ATLAS", names[1:])
    monkeypatch.setitem(mesh.WEIGHT_FILES, names[0], ("", len(names[0]), checksum(names[0])))
    for k in names[1:]:
        monkeypatch.setitem(mesh.ASSET_FILES, k, (len(k), checksum(k), ""))
    for threads in (1, 4):
        monkeypatch.setattr(mesh.torch, "get_num_threads", lambda: threads)
        result = mesh.extended_assets(tmp_path)
        assert list(result) == list(names)
        assert result == {k: checksum(k) for k in names}

    for name in names:
        (tmp_path / name).write_bytes(b"z" * len(name))
        with pytest.raises(ValueError):
            mesh.extended_assets(tmp_path)
        (tmp_path / name).write_bytes(name.encode())


def test_mesh_asset_download_stays_serial(monkeypatch, tmp_path):
    calls = []

    def download(key, root, verify_only):
        assert not verify_only and root == tmp_path
        assert threading.current_thread() is threading.main_thread()
        calls.append(key)

    monkeypatch.setattr(mesh.torch, "get_num_threads", lambda: 4)
    monkeypatch.setattr(mesh, "download_file", download)
    monkeypatch.setattr(mesh, "download_asset", download)
    result = mesh.extended_assets(tmp_path, download=True)
    assert list(result) == calls == [*mesh.WEIGHTS, *mesh.ATLAS]
