"""Paired benchmark on independently bound split-shell acquisitions."""

import argparse
import csv
import json
import os
import socket
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from validation.standard.anatomy import digest
from validation.standard.metrics import compare
from validation.standard import mmorf_gpu
from validation.standard.run import external, timed, write

from validation.standard.expanded.mmorf_native import native_pair


def read(f):
    return json.loads(f.read_text())


def require(cond, reason):
    if not cond:
        raise ValueError(reason)


def prepare(data, base):
    from validation.eddy.independent_1213.score import identify

    case = identify(data)
    require(str(case["case"]) == base.name, "subject differs from the frozen split")
    manifest = read(data / "provenance.json")
    inputs = {"dwi": data / "dwi.nii", "bval": data / "bval", "bvec": data / "bvec"}
    for f in inputs.values():
        require(digest(f) == manifest["sha256"][f.name], "input mismatch")
    b = np.loadtxt(inputs["bval"]).ravel()
    require(
        np.array_equal(np.unique(b), [0, 1000, 2000])
        and tuple(np.unique(b, return_counts=True)[1]) == (2, 20, 30),
        "expected 2+20+30 directions",
    )
    base.mkdir(parents=True, exist_ok=False)
    record = {
        "provenance": digest(data / "provenance.json"),
        "adapter": digest(Path(__file__).parents[1] / "expanded/mmorf_native.py"),
    }
    native_pair(inputs, base, "cuda:0", record, 4, expected_frames=52)
    require(
        len(record["split"]) == 2 and all(len(x) == 26 for x in record["split"]),
        "split",
    )
    for idx in record["split"]:
        require(
            tuple(np.unique(b[idx], return_counts=True)[1]) == (1, 10, 15),
            "shell balance",
        )
    record.update(
        inputs={
            str(f.relative_to(base)): digest(f)
            for f in [
                base / "identity.mat",
                *[
                    base / side / file
                    for side in ("mov", "ref")
                    for file in ("b0.nii", "mask.nii", "tensor.nii", "bval", "bvec")
                ],
            ]
        },
    )
    write(base / "ready.json", record)


def verify(base, *, regression=False):
    data = read(base / "ready.json")
    # Reuse prepared acquisitions only. No commands or execution receipts
    # from the archived CPU comparison participate in a GPU pair.
    study = "ds000114" if regression else "ds003138"
    with Path(__file__).with_name("mmorf.csv").open() as stream:
        cases = {r["case"]: r["input_digest"] for r in csv.DictReader(stream) if r["study"] == study}
    require(
        base.name in cases and data["input_sha256"]["dwi"] == cases[base.name],
        "unexpected acquisition for this case",
    )
    if regression:
        expected = {"ref/mask.nii"} | {
            f"{side}/{file}" for side in ("mov", "ref") for file in ("b0.nii", "tensor.nii")
        }
    else:
        expected = {"identity.mat"} | {
            side + "/" + key
            for side in ("mov", "ref")
            for key in ("b0.nii", "mask.nii", "tensor.nii", "bval", "bvec")
        }
    require(
        set(data["inputs"]) == expected
        and all(digest(base / k) == v for k, v in data["inputs"].items()),
        "changed shared inputs",
    )
    require(
        all(
            not (base / "ref" / k).samefile(base / "mov" / k)
            for k in ("tensor.nii", "b0.nii")
        ),
        "overlapping halves",
    )
    return data


def native(base, reference, *, regression=False):
    from fnit.mmorf import MMORFConfig

    verify(base, regression=regression)
    reference.mkdir(parents=True, exist_ok=False)
    np.savetxt(reference / "identity.mat", np.eye(4))
    rec = {
        "device": "cuda:0",
        "host": socket.gethostname(),
        "binding": digest(base / "ready.json"),
        "affinity": sorted(os.sched_getaffinity(0)),
        "matrix": digest(reference / "identity.mat"),
    }
    # Construct all arguments locally, ignoring any command saved in ready.json.
    command = mmorf_gpu.command(base, reference, MMORFConfig(), 4)
    sec = external(command, reference, rec, "FNIT_mmorf", 7200)
    rec.update(
        seconds=sec,
        outputs={
            k: digest(reference / k) for k in ("native_warp.nii", "native_jacobian.nii")
        },
    )
    write(reference / "native.json", rec)
    print(base.name, "MMORF GPU", sec, flush=True)


def candidate(base, target, *, regression=False):
    from fnit import FNIT_mmorf
    from fnit.mmorf import core

    verify(base, regression=regression)
    target.mkdir(parents=True, exist_ok=False)
    params = {
        k + "_" + modality: base / folder / name
        for k, folder in [("moving", "mov"), ("reference", "ref")]
        for modality, name in [("scalar", "b0.nii"), ("tensor", "tensor.nii")]
    }
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    sec, result = timed(
        lambda: FNIT_mmorf(
            **params,
            auto_linear=False,
            device="cuda:0",
            output_dir=target / "fnit",
        ),
        "cuda:0",
    )
    alloc = torch.cuda.max_memory_allocated()
    require(0 < alloc <= 20_000_000_000, "memory ceiling")
    props = torch.cuda.get_device_properties(0)
    info = {
        "seconds": sec,
        "allocated": alloc,
        "reserved": torch.cuda.max_memory_reserved(),
        "gpu": props.name,
        "uuid": str(props.uuid),
        "module": digest(core.__file__),
        "binding": digest(base / "ready.json"),
        "host": socket.gethostname(),
        "outputs": {
            p.name: digest(p) for p in sorted((target / "fnit").glob("*.nii.gz"))
        },
    }
    require(len(info["outputs"]) == 4, "missing outputs")
    report = target / "fnit/mmorf_report.json"
    details = read(report)
    require(
        len(details["levels"]) == 5
        and all(v["optimizer"] == "scg" for v in details["levels"]),
        "wrong optimizer",
    )
    info.update(backtracks=details["output_backtracks"], qc=digest(report))
    write(target / "timing.json", info)
    print(base.name, "FNIT", sec, alloc, flush=True)
    del result


def review(base, target, reference, *, regression=False, observation=None):
    verify(base, regression=regression)
    from fnit.mmorf import MMORFConfig

    a, b = read(target / "timing.json"), read(reference / "native.json")
    mmorf_gpu.check_receipt(b, a["uuid"], b["seconds"], observation=observation)
    expected = mmorf_gpu.command(base, reference, MMORFConfig(), 4)
    require(
        b["command"][1:] == expected[1:]
        and b["reference_gpu"] == a["gpu"]
        and digest(reference / "reference.log") == b["reference_log_sha256"]
        and digest(reference / "identity.mat") == b["matrix"]
        and np.array_equal(np.loadtxt(reference / "identity.mat"), np.eye(4))
        and digest(target / "fnit/mmorf_report.json") == a["qc"],
        "MMORF protocol or receipt changed",
    )
    require(
        a["binding"] == b["binding"] == digest(base / "ready.json")
        and a["host"] == b["host"],
        "unmatched pair",
    )
    require(
        np.isfinite(a["seconds"]) and a["seconds"] > 0 and b["seconds"] > 0 and 0 < a["allocated"] <= 20e9,
        "invalid timing or peak",
    )
    require(
        set(b["outputs"]) == {"native_warp.nii", "native_jacobian.nii"}
        and set(a["outputs"])
        == {
            f"mmorf_{k}.nii.gz"
            for k in ("warp", "jacobian", "warped_tensor", "warped_scalar")
        },
        "missing output receipt",
    )
    for r, folder in [(a, target / "fnit"), (b, reference)]:
        require(
            all(digest(folder / k) == v for k, v in r["outputs"].items()),
            "changed outputs",
        )
    metrics = {}
    for label, k, kind in [
        ("warp", "warp", "field"),
        ("jacobian", "jacobian", "image"),
    ]:
        x = target / "fnit" / f"mmorf_{k}.nii.gz"
        y = reference / f"native_{k}.nii"
        require(not x.samefile(y), "aliased outputs")
        for key, roi in [("full", None), ("foreground", base / "ref/mask.nii")]:
            metrics[label + "_" + key] = compare(x, y, kind, roi)
        if kind == "image":
            metrics["nonpositive"] = [
                int((np.asarray(nib.load(f).dataobj) <= 0).sum()) for f in [x, y]
            ]
    out = {
        "fnit_s": a["seconds"],
        "reference_s": b["seconds"],
        "ratio": b["seconds"] / a["seconds"],
        "case": base.name,
        "metrics": metrics,
        "allocated": a["allocated"],
        "source": a["module"],
        "candidate": digest(target / "timing.json"),
        "reference": digest(reference / "native.json"),
        "reference_version": b["reference_version"],
        "gpu": a["gpu"],
        "same_gpu": True,
        "inputs": read(base / "ready.json")["input_sha256"],
        "executable": b["executable"],
    }
    return out


def score(base, target, reference, *, regression=False):
    require(not (target / "paired.json").exists(), "already scored")
    out = review(base, target, reference, regression=regression)
    metrics = out["metrics"]
    write(target / "paired.json", out)
    print(
        base.name,
        out["ratio"],
        metrics["warp_foreground"]["mean_mm"],
        metrics["jacobian_foreground"]["r"],
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["prepare", "native", "gpu", "score"])
    p.add_argument("--inputs", type=Path, nargs="+")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--reference", type=Path, help="Separate per-case MMORF GPU results")
    p.add_argument("--cases", nargs="+", required=True)
    p.add_argument("--regression", action="store_true", help="Use the ten ds000114 split inputs")
    a = p.parse_args()
    if a.regression and a.mode == "prepare":
        p.error("regression requires the prepared ds000114 acquisitions")
    if a.mode in ("native", "score") and a.reference is None:
        p.error("missing --reference for GPU results")
    cases = {f"{i:02d}" for i in range(1, 11)} if a.regression else set("1234")
    if len(set(a.cases)) != len(a.cases) or not set(a.cases) <= cases:
        p.error("invalid case identifiers")
    if a.mode == "prepare" and (not a.inputs or len(a.inputs) != len(a.cases)):
        p.error("one input per case")
    if a.mode in ("gpu", "score") and a.out is None:
        p.error("missing output folder")
    if a.mode in ("native", "gpu", "prepare"):
        torch.cuda.set_device(0)
        props = torch.cuda.get_device_properties(0)
        torch.cuda.set_per_process_memory_fraction(min(1.0, 20e9 / props.total_memory))
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        torch.set_num_threads(4)
    for i, case in enumerate(a.cases):
        base = a.root.resolve() / case
        if a.mode == "prepare":
            prepare(a.inputs[i], base)
        elif a.mode == "native":
            native(base, a.reference.resolve() / case, regression=a.regression)
        elif a.mode == "gpu":
            candidate(base, a.out.resolve() / case, regression=a.regression)
        else:
            score(base, a.out.resolve() / case, a.reference.resolve() / case, regression=a.regression)


if __name__ == "__main__":
    main()
