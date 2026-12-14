"""Evaluate archived common TCK files only. No external imaging commands."""

import hashlib
import json
import socket
import sys
import time
from pathlib import Path as P

import nibabel as nib
import numpy as np
import torch
from fnit.connectome import assignment, sift2_mapping, tcksample_precise, tracking
from fnit.connectome.assignment import build_connectomes
from fnit.connectome.tcksample_precise import sample_streamline_mean_precise
from fnit.connectome.tracking import _load_tracks


def read(p):
    return json.loads(p.read_text())


def save(p, d):
    p.write_text(json.dumps(d, allow_nan=False, indent=2))


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


device = torch.device(sys.argv[1])
source = P(sys.argv[2]).resolve()
out = P(sys.argv[3]).resolve()
out.mkdir(exist_ok=False, parents=True)
torch.set_num_threads(1)
if device.type == "cuda":
    assert torch.cuda.device_count() == 1 and "H200" in torch.cuda.get_device_name(
        device
    )
    torch.cuda.set_per_process_memory_fraction(
        20000000000 / torch.cuda.get_device_properties(device).total_memory, device
    )
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def sync():
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def metrics(ref, alt):
    assert ref.shape == alt.shape and np.isfinite(ref).all() and np.isfinite(alt).all()
    a = ref.astype("f8")
    b = alt.astype("f8")
    if ref.ndim == 2:
        assert a.shape == (84, 84) and np.array_equal(a, a.T) and np.array_equal(b, b.T)
        i = np.triu_indices(84)
        a = a[i]
        b = b[i]
    active = (a != 0) | (b != 0)
    err = np.abs(a - b)
    return dict(
        n=int(a.size),
        n_used=int(active.sum()),
        different=int((err > 0).sum()),
        max_abs=float(err.max()),
        mae=float(err.mean()),
        active_mae=float(err[active].mean()),
        r=float(np.corrcoef(a, b)[0, 1]),
    )


def tensor(img, kind):
    return torch.as_tensor(np.ascontiguousarray(img.dataobj, dtype=kind), device=device)


@torch.inference_mode()
def compute(folder, ref, tag):
    path = folder / "shared.tck"
    sync()
    t0 = time.perf_counter()
    lines, ends, lengths, _ = _load_tracks(path, device)
    img = nib.load(ref["fa"])
    fa_tensor = tensor(img, "f4")
    values = sample_streamline_mean_precise(
        lines, fa_tensor, torch.as_tensor(img.affine, device=device)
    )
    data = values.cpu().numpy()
    np.savetxt(tag / "sample.txt", data, fmt="%.9g")
    sync()
    t1 = time.perf_counter()
    atlas = nib.load(ref["atlas"])
    allm = build_connectomes(
        ends,
        tensor(atlas, "i4"),
        torch.as_tensor(atlas.affine, device=device),
        lengths=lengths,
        fa=values,
        radius=4,
        node_count=84,
    )
    for k, v in allm.items():
        np.savetxt(
            tag / (k + ".csv"),
            v.cpu().numpy(),
            fmt="%d" if k == "count" else "%.9g",
            delimiter=",",
        )
    sync()
    t2 = time.perf_counter()
    return dict(sample=t1 - t0, matrix=t2 - t1, total=t2 - t0)


modules = (assignment, sift2_mapping, tracking, tcksample_precise)
summary = dict(
    mrtrix=read(source / "versions.json"),
    device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    torch=torch.__version__,
    sources={P(mod.__file__).name: sha(P(mod.__file__)) for mod in modules},
    cases=[],
)
for case in range(1, 11):
    name = "sub-%02d" % case
    folder = source / name
    ref = read(folder / "binding.json")
    assert ref["case"] == case and ref["host"] == socket.gethostname()
    assert all(sha(P(ref[x])) == ref[x + "_hash"] for x in ("fa", "atlas"))
    assert all(sha(folder / f) == h for f, h in ref["fixture"].items())
    native = read(folder / "calls.json")
    dest = out / name
    dest.mkdir()
    if case == 1:
        warm = out / "warm"
        warm.mkdir()
        summary["warmup"] = compute(folder, ref, warm)
    timing = compute(folder, ref, dest)
    error = {}
    for k in ("sample", "count", "mean_length", "mean_fa"):
        file = "sample.txt" if k == "sample" else k + ".csv"
        sep = None if k == "sample" else ","
        x = np.loadtxt(folder / file, delimiter=sep)
        y = np.loadtxt(dest / file, delimiter=sep)
        error[k] = metrics(x, y)
        if k == "count":
            refn = int(np.triu(x).sum())
            newn = int(np.triu(y).sum())
    native_s = {k: v["seconds"] for k, v in native.items()}
    native_s["matrix"] = sum(native_s[k] for k in ("count", "mean_fa", "mean_length"))
    native_s["total"] = native_s["matrix"] + native_s["sample"]
    row = dict(
        case=case,
        reference_s=native_s,
        fnit_s=timing,
        ratio=native_s["total"] / timing["total"],
        error=error,
        assigned_ref=refn,
        assigned_fnit=newn,
        accepted=error["sample"]["n"],
        inputs={
            k: v
            for k, v in ref.items()
            if k.endswith("hash") or k in ["fixture", "source"]
        },
        outputs={t.name: sha(t) for t in dest.glob("*")},
    )
    summary["cases"].append(row)
    save(dest / "metrics.json", row)
    print(
        name,
        refn,
        newn,
        row["accepted"],
        round(row["ratio"], 3),
        [(k, round(v["max_abs"], 7)) for k, v in error.items()],
        flush=True,
    )
if device.type == "cuda":
    summary["peak_bytes"] = torch.cuda.max_memory_allocated(device)
save(out / "results.json", summary)
