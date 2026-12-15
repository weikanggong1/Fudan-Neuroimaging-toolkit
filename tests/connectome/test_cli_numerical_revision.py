"""Old complete matrices must not skip newly corrected numerical code."""
from types import SimpleNamespace

from fnit.cli import _connectome_run_options
from fnit.connectome.bids import _fingerprint, _record, _reusable


def test_complete_old_matrix_cache_requires_new_numerical_revision(tmp_path):
    input_path, matrix_path = tmp_path / "input", tmp_path / "matrix.csv"
    input_path.write_bytes(b"unchanged-input")
    matrix_path.write_text("0,1\n1,0\n")
    args = SimpleNamespace(n_seeds=100000, seed=0, device="cuda:0",
                           eddy_gp_seed=12345, shell_bvals=None, dwi_to_t1_world=None,
                           tracking_threads=8, assignment_radius=4.)
    options = _connectome_run_options(args, ("fs-aparc",))
    assert "tracking" in options["core_source"]["files"]
    assert "native_runtime" not in options["core_source"]["files"]
    assert "tracking_runtime" not in options
    old_options = {name: value for name, value in options.items() if name != "numerical_revision"}
    state = tmp_path / "run_state.json"
    _record(state, _fingerprint((input_path,), old_options))
    current_key = _fingerprint((input_path,), options)
    assert not _reusable(state, current_key, (matrix_path,))
    # File existence alone is insufficient; an explicitly current completed
    # state can reuse its unchanged inputs and outputs.
    _record(state, current_key)
    assert _reusable(state, current_key, (matrix_path,))
    args.assignment_radius = 2.5
    radius_key = _fingerprint((input_path,), _connectome_run_options(args, ("fs-aparc",)))
    assert not _reusable(state, radius_key, (matrix_path,))


def test_completed_cli_matrices_invalidate_when_tracking_source_changes(tmp_path, monkeypatch):
    """The obsolete thread setting has no effect, but tracking code changes matter."""
    from fnit.connectome import checkpoints

    source, matrix, state = tmp_path / "dwi", tmp_path / "count.csv", tmp_path / "state.json"
    source.write_bytes(b"same-actual-input")
    matrix.write_text("0,3\n3,0\n")
    args = SimpleNamespace(n_seeds=10000, seed=0, device="cuda:0", eddy_gp_seed=None,
                           shell_bvals=None, dwi_to_t1_world="affine.csv", tracking_threads=8,
                           assignment_radius=4.)
    key = _fingerprint((source,), _connectome_run_options(args, ("fs-aparc",)))
    _record(state, key)
    assert _reusable(state, key, (matrix,))
    args.tracking_threads = 1
    assert _fingerprint((source,), _connectome_run_options(args, ("fs-aparc",))) == key
    original = checkpoints.sha256_file
    monkeypatch.setattr(checkpoints, "sha256_file",
                        lambda path: "1" * 64 if path.name == "tracking.py" else original(path))
    new_key = _fingerprint((source,), _connectome_run_options(args, ("fs-aparc",)))
    assert new_key != key
    assert not _reusable(state, new_key, (matrix,))
