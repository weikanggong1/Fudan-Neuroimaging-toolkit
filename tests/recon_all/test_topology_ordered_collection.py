"""Source-order collection and internal diagnostic compatibility for GA candidates."""
import copy
import json
import pickle

import numpy as np
import pytest

from fnit.recon_all.topology_retessellation_dynamic import (
    BOTH, NEW, OUTSIDE, prepare_retessellation_base, retessellate_ordered_edges,
)


def _case():
    base = prepare_retessellation_base(
        canonical=np.array([[1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1],
                            [0, 0, 1], [1, 1, 1]], np.float32),
        base_faces=np.empty((0, 3), np.int32), neighbors=[[], [], [3], [2], [], []])
    return dict(canonical=base.canonical, base_faces=base.base_faces, neighbors=base.neighbors,
                base_context=base, blocker_scan_backend="numba", mode="all",
                candidate_edges=np.array([[0, 1], [1, 2], [4, 2], [2, 3],
                                          [0, 3], [3, 0], [1, 5], [4, 0]], np.int32),
                edge_used=np.array([0, 2, 0, 1, 0, 0, 3, 4], np.uint8),
                ordering=np.array([0, 5, 7, 2, 3, 4, 6, 1], np.uint64),
                inside_vertices=np.array([4, 1, 0], np.int32),
                inside_discarded=np.array([True, False, False]),
                border_vertices=np.array([3, 2], np.int32),
                hull_vertices=np.array([3, 2, 1], np.int32),
                vertex_rip=np.array([False, False, False, False, True, False]))


def _check_collection(result, kwargs):
    selected = [int(i) for i in kwargs["ordering"] if int(result["edge_used"][i]) in (NEW, BOTH)]
    vertices = set(kwargs["candidate_edges"][selected].ravel())
    inside = [int(v) for v, drop in zip(kwargs["inside_vertices"], kwargs["inside_discarded"])
              if not drop and v in vertices]
    expected = inside + kwargs["border_vertices"].tolist()
    assert result["selected_edges"].dtype == result["selected_vertices"].dtype == np.int32
    assert result["selected_edges"].tolist() == selected
    assert result["selected_vertices"].tolist() == expected
    assert result["ninside"] == len(inside)
    assert result["ndiscarded"] == int((~kwargs["inside_discarded"]).sum()) - len(inside)
    assert all(result["marks"][v] == OUTSIDE for v in expected)


def test_internal_order_and_full_decision_record_survive_caller_reuse():
    kwargs = _case()
    audited = retessellate_ordered_edges(**kwargs, blocker_scan_audit=True)
    actual = retessellate_ordered_edges(**kwargs, _ga_internal=True)
    _check_collection(actual, kwargs)
    assert actual["marks"].tolist() == audited["marks"].tolist()
    assert actual["marks"][4] == actual["marks"][5] == 5
    assert actual["edge_used"].tolist() == audited["edge_used"].tolist()
    assert [list(row) for row in actual["neighbors"]] == audited["neighbors"]
    expected = audited["retessellation_trace"]
    assert expected[0]["blocker"] == [3, 2]
    trace = actual["retessellation_trace"]
    assert len(trace) == len(expected)
    kwargs["ordering"][:] = 0
    kwargs["candidate_edges"][:] = 0
    kwargs["edge_used"][:] = 0
    assert json.dumps(trace, sort_keys=True, separators=(",", ":")) == json.dumps(
        expected, sort_keys=True, separators=(",", ":"))
    assert trace == expected and expected == trace
    assert type(audited["retessellation_trace"]) is list


def test_unread_internal_decisions_support_inspection_and_mutation():
    def history():
        return retessellate_ordered_edges(**_case(), _ga_internal=True)["retessellation_trace"]
    expected = retessellate_ordered_edges(**_case())["retessellation_trace"]
    assert type(expected) is list
    assert history()[::-1] == expected[::-1]
    assert history() == history()
    assert history().copy() == expected
    assert [] + history() == history() + [] == expected
    assert copy.deepcopy(history()) == expected
    assert pickle.loads(pickle.dumps(history())) == expected
    assert history().pop() == expected[-1]
    assert list(reversed(history())) == expected[::-1]


@pytest.mark.parametrize("mode", ("some", "all"))
def test_fallback_and_empty_input_keep_int32_order(mode):
    opts = _case()
    opts.update(mode=mode, candidate_edges=np.empty((0, 2), np.int32),
                edge_used=np.empty(0, np.int32), ordering=np.empty(0, np.int32))
    empty = retessellate_ordered_edges(**opts, _ga_internal=True)
    _check_collection(empty, opts)
    assert empty["retessellation_trace"] == []
    assert json.dumps(empty["retessellation_trace"]) == "[]"
    opts = _case()
    opts["edge_used"][0] = 6  # temporary state bypasses the append-only path
    opts["mode"] = mode
    bypass = retessellate_ordered_edges(**opts, _ga_internal=True)
    _check_collection(bypass, opts)
    assert type(bypass["retessellation_trace"]) is list


def test_internal_call_still_validates_before_scan():
    opts = _case()
    opts["ordering"][-1] = opts["ordering"][0]
    with pytest.raises(ValueError, match="ordering permutation"):
        retessellate_ordered_edges(**opts, _ga_internal=True)


def test_memo_validates_prepared_domain_even_before_the_first_query():
    from fnit.recon_all.topology_edge_predicate_cache import (
        EdgePredicateMemo, MemoizedOrderedBlockerScan,
    )
    opts = _case()
    xyz = opts["canonical"]
    other = np.frombuffer(xyz.tobytes(), dtype=xyz.dtype).reshape(xyz.shape)
    with EdgePredicateMemo(canonical=xyz) as memo:
        args = dict(scan_vertices=opts["inside_vertices"], neighbor_rows=opts["neighbors"],
                    memo=memo)
        with pytest.raises(ValueError, match="exact immutable canonical"):
            MemoizedOrderedBlockerScan(**args, canonical=other)
        assert MemoizedOrderedBlockerScan(**args, canonical=xyz).memo is memo
        assert MemoizedOrderedBlockerScan(**args).memo is memo
