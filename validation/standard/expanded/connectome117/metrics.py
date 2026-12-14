"""Portable numeric checks for real paired FNIT connectome outputs."""

import json
from hashlib import sha256

import nibabel as nib
import numpy as np


def check_file(path, expected):
    h = sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 23):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise ValueError(f"Changed input: {path.name}")


def stats(x, y):
    x, y = np.asarray(x), np.asarray(y)
    assert x.shape == y.shape
    x = x.ravel().astype("float64")
    y = y.ravel().astype("float64")
    good = np.isfinite(x) & np.isfinite(y)
    both_nan = int((np.isnan(x) & np.isnan(y)).sum())
    mismatch = int((~good).sum()) - both_nan
    assert mismatch == 0 and good.any(), f"Unmatched non-finite entries: {mismatch}"
    if both_nan:
        x, y = x[good], y[good]
    delta = np.abs(x - y)
    base = np.abs(y).sum()
    return dict(
        n=int(x.size),
        nan_both=both_nan,
        nonfinite_mismatch=mismatch,
        mae=float(delta.mean()),
        max_abs=float(delta.max()),
        different=int((delta > 0).sum()),
        r=float(np.corrcoef(x, y)[0, 1]) if x.std() and y.std() else None,
        relative_l1=float(delta.sum() / base) if base else None,
    )


def matrix_stats(x, y):
    assert x.shape == y.shape == (84, 84)
    assert np.array_equal(x, x.T) and np.array_equal(y, y.T)
    a, b = (arr[np.triu_indices(84, 1)] for arr in (x, y))
    use = (a != 0) | (b != 0)
    common = (a != 0) & (b != 0)
    assert common.any()
    return dict(
        all_offdiag=stats(a, b),
        nonzero_union=stats(a[use], b[use]),
        common=stats(a[common], b[common]),
        support_dice=float(2 * common.sum() / ((a != 0).sum() + (b != 0).sum())),
        diagonal=stats(np.diag(x), np.diag(y)),
    )


def raw_mif(path, shape, affine):
    with path.open("rb") as f:
        lines = f.read(65536).split(b"\nEND\n", 1)[0].decode().splitlines()

    def rows(name):
        return [s[len(name) + 2 :] for s in lines if s.startswith(name + ": ")]

    assert lines[0] == "mrtrix image" and rows("layout") == ["+1,+2,+3,+0"]
    assert (
        rows("datatype") == ["Float32LE"]
        and tuple(map(int, rows("dim")[0].split(","))) == shape
    )
    M = np.eye(4)
    M[:3, :] = np.asarray([list(map(float, r.split(","))) for r in rows("transform")])
    M[:3, :3] *= np.fromstring(rows("vox")[0], sep=",")[:3]
    assert np.allclose(M, affine, atol=1.0e-4)
    assert rows("file")[0].startswith(". ")
    off = int(rows("file")[0][2:])
    assert path.stat().st_size == off + np.prod(shape) * 4
    return np.memmap(
        path,
        mode="r",
        dtype="<f4",
        offset=off,
        shape=(shape[-1], *shape[:3]),
        order="F",
    ).transpose(1, 2, 3, 0)


def paired(candidate, reference):
    left, right = [
        json.loads((p / "final.json").read_text()) for p in (candidate, reference)
    ]
    assert left["binding"] == right["binding"] and left["case"] == right["case"]
    assert (
        right["seeds"] == 10000
        and right["seed"] == 0
        and right["threads"] == 2
        and right["tracking_threads"] == 1
    )
    assert left["max_reserved_bytes"] < 20 * 10**9 and left["matmul_tf32"]
    return left, right


def timed_pair(a, b):
    assert a > 0 and b > 0
    return dict(fnit_seconds=float(a), original_seconds=float(b), speedup=float(b / a))


def pre_metrics(candidate, reference, mask_file):
    left, right = paired(candidate, reference)
    measured = {}
    check_file(mask_file, right["input_files"]["brain_mask"])
    mask_image = nib.load(mask_file)
    brain = np.asarray(mask_image.dataobj) > 0
    assert brain.ndim == 3 and brain.any()
    for name in ("wm", "gm", "csf"):
        key = name + ".txt"
        for folder, doc in [(candidate, left), (reference, right)]:
            check_file(folder / key, doc["artifacts"][key])
        measured[name + "_response"] = stats(
            *(np.loadtxt(folder / key, ndmin=2) for folder in [candidate, reference])
        )
    for name in ["fa", "gmwmi_dwi", "five_dwi", "wm_raw", "wm_norm"]:
        key = name + ".nii"
        check_file(candidate / key, left["artifacts"][key])
        im = nib.load(candidate / key)
        a = np.asanyarray(im.dataobj)
        if name == "wm_raw":
            check_file(reference / "wm.mif", right["raw_fod"])
            b = raw_mif(reference / "wm.mif", im.shape, im.affine)
        else:
            check_file(reference / key, right["artifacts"][key])
            ref = nib.load(reference / key)
            assert np.allclose(im.affine, ref.affine, atol=1.0e-4)
            b = np.asanyarray(ref.dataobj)
        assert a.shape == b.shape
        if name in ("fa", "wm_norm", "wm_raw"):
            assert np.allclose(mask_image.affine, im.affine, atol=1e-4)
            use = brain
        else:
            use = (a != 0) | (b != 0)
            if a.ndim == 4:
                use = use.any(-1)
        measured[name] = stats(a[use], b[use])
    ls, rs = left["steps"], right["steps"]
    times = {
        k: timed_pair(ls[k], rs[k])
        for k in ("five", "gmwmi", "response", "fod", "normalise", "dilate", "erode")
    }
    times["tensor_fa"] = timed_pair(ls["tensor_fa"], rs["tensor"] + rs["fa"])
    times["prefix"] = timed_pair(
        left["seconds"],
        sum(
            rs[k]
            for k in (
                "gradients",
                "five",
                "gmwmi",
                "tensor",
                "fa",
                "dilate",
                "erode",
                "response",
                "fod",
                "normalise",
            )
        )
        + right["transform_header_seconds"],
    )
    return dict(
        metrics=measured, times=times, peak_reserved_bytes=left["max_reserved_bytes"]
    )


def post_metrics(candidate, reference, fixed=True):
    left, right = paired(candidate, reference)
    if fixed:
        check_file(reference / "tracks.tck", right["artifacts"]["tracks.tck"])
        check_file(reference / "final.json", left["official"])
        assert left["track_count"] == right["track_count"]
    measured = {}
    for name in ("count", "sift2_fbc", "mean_length", "mean_fa"):
        key = name + ".csv"
        for folder, doc in [(candidate, left), (reference, right)]:
            check_file(folder / key, doc["artifacts"][key])
        x, y = [
            np.loadtxt(folder / key, delimiter=",") for folder in (candidate, reference)
        ]
        measured[name] = matrix_stats(x, y)
        if name == "count":
            assigned = [int(np.triu(z).sum()) for z in (x, y)]
            assert (
                0 < assigned[0] <= left["track_count"]
                and 0 < assigned[1] <= right["track_count"]
            )
    ls, rs = left["steps"], right["steps"]
    tmat = sum(rs[n] for n in ["count", "mean_fa", "mean_length", "sift2_fbc"])
    if fixed:
        for key in ["sample.txt", "weights.txt"]:
            for folder, doc in [(candidate, left), (reference, right)]:
                check_file(folder / key, doc["artifacts"][key])
            x, y = (np.loadtxt(folder / key) for folder in (candidate, reference))
            assert x.shape == y.shape == (left["track_count"],)
            measured[key.split(".")[0]] = stats(x, y)
        times = {k: timed_pair(ls[k], rs[k]) for k in ("sift2", "sample")}
        times["matrices"] = timed_pair(ls["matrices"], tmat)
        times["suffix"] = timed_pair(left["seconds"], rs["sift2"] + rs["sample"] + tmat)
    else:
        times = {"complete": timed_pair(left["seconds"], right["seconds"])}
    return dict(
        metrics=measured,
        times=times,
        peak_reserved_bytes=left["max_reserved_bytes"],
        assigned=assigned,
        fnit_tracks=left["track_count"],
        reference_tracks=right["track_count"],
    )


def summary(docs):
    def reduce(items):
        first = items[0]
        if isinstance(first, dict):
            return {k: reduce([d[k] for d in items]) for k in first}
        if isinstance(first, list):
            return [reduce([d[k] for d in items]) for k in range(len(first))]
        if first is None or any(v is None for v in items):
            return None
        return float(np.median(items))

    return reduce(docs)
