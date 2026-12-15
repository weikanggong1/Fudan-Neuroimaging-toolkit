import pytest
from .fusion_regression import benchmark, load_graphs


def test_empty_incomplete_and_corrupt_records(tmp_path):
    with pytest.raises(ValueError, match="No stored"):
        load_graphs(tmp_path)
    (tmp_path / "3_1.faces").write_bytes(bytes(12))
    (tmp_path / "3_1.cost").write_bytes(bytes(64))
    (tmp_path / "3_1.answer").write_bytes(bytes([1, 0, 2]))
    with pytest.raises(ValueError, match="Invalid record"):
        load_graphs(tmp_path)


def test_replay_rejects_disagreement_and_unbalanced_order():
    records = [((b"", b"", 2), b"ok")]
    def ok(*args):
        return b"ok"
    def bad(*args):
        return b"no"
    with pytest.raises(ValueError, match="even number"):
        benchmark(records, ok, ok, 3)
    with pytest.raises(ValueError, match="Old extension"):
        benchmark(records, bad, ok, 2)
    with pytest.raises(ValueError, match="Candidate"):
        benchmark(records, ok, bad, 2)
