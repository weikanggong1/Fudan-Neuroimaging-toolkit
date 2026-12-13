"""Host, timing and cohort integrity tests using generated receipt metadata only."""
from copy import deepcopy

import pytest

from .audit import TASKS, summarize, verify_pair


def sample():
    name = "FNIT_SynthStrip"
    record = dict(subject="sub-01", function=name, device="cuda:0", status="paired",
                  stage="complete", repeat=1, fnit_s=1.5)
    timing = dict(subject="sub-01", function=name, returncode=0, inputs=["hash"],
                  host="node", seconds=3., version="FreeSurfer 8.2.0")
    return [record, timing, dict(gpu="NVIDIA H200", gpu_uuid="GPU-xyz"),
            {(name, 1): 1.5}, "node", {"xyz"}, ["hash"]]


def test_h200_match():
    assert verify_pair(*sample()) == 2


@pytest.mark.parametrize("position,key,value", [
    (0, "stage", "score"), (0, "device", "cpu"), (0, "fnit_s", 1.4),
    (0, "repeat", 2), (0, "status", "failed"), (1, "host", "other"),
    (1, "returncode", 1), (1, "seconds", float("inf")), (1, "seconds", 0),
    (1, "inputs", ["other"]), (1, "subject", "sub-02"), (1, "version", "7.4.1"),
    (2, "gpu_uuid", "GPU-abc"), (2, "gpu", "NVIDIA H100")
])
def test_reject_mismatch(position, key, value):
    args = sample()
    args[position][key] = value
    with pytest.raises(ValueError):
        verify_pair(*args)


def test_no_duplicate_pairs():
    rows = [dict(case=i, function=name, fnit_s=2, reference_s=3, metric="dummy",
                 value=1, speedup=1.5, peak_bytes=1)
            for name in TASKS for i in range(1, 11)]
    assert len(summarize(rows)) == 5
    rows[0] = deepcopy(rows[1])
    with pytest.raises(ValueError):
        summarize(rows)
