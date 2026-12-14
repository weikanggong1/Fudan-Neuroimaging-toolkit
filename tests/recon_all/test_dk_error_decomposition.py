"""Small count and geometry invariants. No benchmark is inferred from fixtures."""
import importlib.util
from itertools import product
from pathlib import Path

import numpy as np
import pytest

source = Path(__file__).resolve().parents[2] / "validation/recon_all/dk_error_decomposition.py"
spec = importlib.util.spec_from_file_location("dk_error_decomposition", source)
dk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dk)


def test_macro_partition_and_recall():
    # Rows and columns are outside, parcel A and parcel B.
    matrix = np.array([[6, 3, 2], [1, 9, 2], [4, 1, 5]])
    scores = dk.decompose(matrix, [1001, 2001])
    assert scores["macro_dice"] == pytest.approx((18 / 25 + 10 / 19) / 2)
    assert scores["missing"] == scores["extra"] == 5
    assert scores["wrong_shared"] == scores["wrong_hemisphere"] == 3
    assert scores["support_dice"] == pytest.approx(17 / 22)
    assert scores["shared_error"] == pytest.approx(3 / 17)
    assert scores["macro_loss"]["wrong_shared"] == pytest.approx((3 / 25 + 3 / 19) / 2)
    assert sum(scores["macro_loss"].values()) + scores["macro_dice"] == pytest.approx(1)
    assert scores["regions"][0]["recall"] == pytest.approx(9 / 12)
    assert scores["regions"][0]["support_recall"] == pytest.approx(11 / 12)
    assert scores["regions"][0]["recall_on_shared"] == pytest.approx(9 / 11)
    assert scores["correct_shared_keep_extra"] == pytest.approx((22 / 26 + 12 / 18) / 2)
    assert scores["correct_support_keep_shared"] == pytest.approx((20 / 23 + 18 / 21) / 2)


@pytest.mark.parametrize("candidate_support", [
    [True, True, True, False, False],
    [True, False, True, True, True],
    [False, False, True, True, False],
    [False, False, False, False, False],
])
def test_tight_bound_against_all_possible_voxel_assignments(candidate_support):
    reference = np.array([1, 1, 2, 0, 0])
    support = np.array(candidate_support)
    all_labels = [1, 2]
    oracle = []
    for allocation in product(all_labels, repeat=int(support.sum())):
        candidate = np.zeros_like(reference)
        candidate[support] = allocation
        oracle.append(np.mean([2 * ((reference == i) & (candidate == i)).sum() /
                               ((reference == i).sum() + (candidate == i).sum()) for i in all_labels]))
    a = [(reference == i).sum() for i in all_labels]
    c = [((reference == i) & support).sum() for i in all_labels]
    extra = ((reference == 0) & support).sum()
    assert dk.fixed_support_bound(a, c, extra) == pytest.approx(max(oracle))


def test_non_dk_classes_and_memory_order():
    a = np.asfortranarray([[1001, 1004, 2001], [1001, 2, 2001]])
    b = np.array([[1001, 2001, 1001], [0, 0, 2001]], dtype=np.uint16)
    matrix = dk.confusion(a, b, [1001, 2001])
    np.testing.assert_array_equal(matrix, [[1, 0, 1], [1, 1, 0], [0, 1, 1]])
    assert len(dk.LABELS) == 68 and 1004 not in dk.LABELS and 2004 not in dk.LABELS
    for bad in (a.astype(float), a - 5, np.zeros((2, 4), dtype=np.int64)):
        with pytest.raises(ValueError):
            dk.confusion(bad, b, [1001, 2001])


def test_reference_class_required_and_absent_candidate_class_retained():
    with pytest.raises(ValueError):
        dk.decompose(np.zeros((3, 3), dtype=int), [1, 2])
    results = dk.decompose(np.array([[1, 0, 0], [0, 2, 0], [1, 0, 0]]), [1, 2])
    assert results["macro_dice"] == pytest.approx(0.5)
    assert results["regions"][1]["recall"] == 0
    assert results["regions"][1]["recall_on_shared"] is None


def test_nearest_neighbors_use_same_anchor_and_exclude_unknowns():
    # The two white coordinates exchange places while sphere directions agree.
    pts = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [-1., 0., 0.]])
    base = (pts, pts, np.array([1, 2, 3, 5]), ["table"])
    other = (pts[[1, 0, 2, 3]], pts, np.array([1, 2, 3, -1]), ["table"])
    stats = dk.compare_anchors(base, other)
    assert stats["anchors"] == 4
    assert stats["missing_white"] == stats["missing_sphere"] == 1
    assert stats["common"] == dict(n=3, white_wrong=2, sphere_wrong=0)
    assert stats["only_white_wrong"] == 2 and stats["both_right"] == 1
    assert stats["strata_deg"]["ge_5"]["n"] == 2
    assert stats["registered_gap_deg_at_white_mismatch"] == pytest.approx(90)
    with pytest.raises(ValueError):
        dk.compare_anchors(base, (*other[:3], ["different"]))


def test_aggregate_denominators_and_missing_labels():
    x = np.diag(np.ones(69, dtype=np.int64))
    v = dk.decompose(x, dk.LABELS)
    v["ribbon"] = dict(support_dice=1., missing_with_ribbon_loss=0, extra_with_ribbon_gain=0)
    out = dk.aggregate([{"volume": v}])
    assert out["median"]["macro_dice"] == 1
    assert out["median"]["loss_fraction_wrong_shared"] is None
    assert out["median"]["missing_with_ribbon_loss"] is None
    assert out["median"]["extra_with_ribbon_gain"] is None
    assert len(out["regions"]) == 68
    with pytest.raises(ValueError, match="same mode"):
        dk.aggregate([{"volume": v}, {"volume": v, "surfaces": {}}])
    v["regions"].pop()
    with pytest.raises(ValueError, match="region order"):
        dk.aggregate([{"volume": v}])


def test_reject_duplicate_summary_and_write_inside_inputs(tmp_path, monkeypatch):
    p = tmp_path / "result.json"
    p.write_text("{}", encoding="utf-8")
    out = tmp_path / "out.json"
    monkeypatch.setattr("sys.argv", ["dk", "--aggregate", str(p), str(p), "--output", str(out)])
    with pytest.raises(ValueError, match="Duplicate"):
        dk.main()
    monkeypatch.setattr("sys.argv", ["dk", "--reference", str(tmp_path), "--candidate",
                                    str(tmp_path / "candidate"), "--output", str(out)])
    with pytest.raises(ValueError, match="independent"):
        dk.main()
    assert not out.exists()


def test_boundary_counts_keep_ribbon_exceptions_and_reverse_hemisphere():
    ids = np.asarray([1001, 1001, 1001, 1001, 2002, 2002, 2002, 2011], dtype=np.uint16)
    mask = np.array([True] * 7 + [False])
    inside = np.array([3, 3, 3, 0, 42, 42, 42, 42])
    other = np.array([2, 0, 3, 2, 41, 0, 42, 0])
    info = dk.boundary_counts(ids, mask, inside, other)
    assert info[1001] == dict(white=1, outside=1, other=2)
    assert info[2002] == dict(white=1, outside=1, other=1)
    assert sum(sum(d.values()) for d in info.values()) == 7
    assert info[2011] == dict(white=0, outside=0, other=0)


def test_pooled_error_totals_and_most_confused_direction():
    x = np.diag(np.ones(69, dtype=np.int64))
    x[1, 0], x[0, 1], x[1, 2], x[2, 1], x[1, 3] = 1, 2, 7, 6, 11
    v = dk.decompose(x, dk.LABELS)
    v["ribbon"] = dict(support_dice=0.9, missing_with_ribbon_loss=1, extra_with_ribbon_gain=2)
    for r in v["regions"]:
        r["missing_boundary"] = dict(white=r["missing"], outside=0, other=0)
        r["extra_boundary"] = dict(white=0, outside=r["extra"], other=0)
    regions = dk.aggregate([{"volume": v}])["regions"]
    top = regions[0]["pooled"]
    assert top["dk_confused"] == 24 and top["error_total"] == 27
    assert top["missing_white"] == 1 and top["extra_outside"] == 2
    assert top["most_confused_id"] == 1002
    assert top["ref_to_neighbor"] == 7 and top["neighbor_to_ref"] == 6
    assert regions[-1]["pooled"]["most_confused_id"] is None
    v["regions"][0]["missing_boundary"]["white"] = 0
    with pytest.raises(ValueError, match="boundary partition"):
        dk.aggregate([{"volume": v}])
