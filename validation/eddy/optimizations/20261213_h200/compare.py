"""Verify matched EDDY runs and report medians, hashes and optional FSL scores."""
import argparse
import json
import statistics
from pathlib import Path

import numpy as np

from validation.eddy.gpu_reference import check_device
from validation.standard.anatomy import digest
from validation.standard.metrics import compare


def read(path):
    return json.loads(path.read_text())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def measurement(root):
    meta = read(root / "metadata.json")
    folder = root / "1"
    row = read(folder / "timing.json")
    check(row["seconds"] > 0, "invalid time")
    names = {x.name for x in folder.glob("fnit*") if x.is_file()}
    check(names == set(row["outputs"]), "different output inventory")
    for name, sha in row["outputs"].items():
        check(digest(folder / name) == sha, f"modified {name}")
    row["outputs"].pop("fnit.eddy_qc.json")
    check(len(row["outputs"]) == 9, "expected nine scientific outputs")
    return meta, row


def summary(rows):
    med = statistics.median
    return dict(seconds=[r["seconds"] for r in rows],
                median_s=med(r["seconds"] for r in rows),
                peak_allocated=max(r["allocated"] for r in rows),
                peak_reserved=max(r["reserved"] for r in rows),
                stages_s={k: med(r["stages_s"][k] for r in rows) for k in rows[0]["stages_s"]})


def score(folder, ref, mask):
    image = folder / "fnit.nii.gz"
    if not image.exists():
        image = folder / "fnit.nii"
    outputs = {"image": compare(image, ref / "native.nii", "image", mask),
               "motion": compare(folder / "fnit.eddy_parameters", ref / "native.eddy_parameters",
                                 "eddy_motion"),
               "bvecs": compare(folder / "fnit.eddy_rotated_bvecs", ref / "native.eddy_rotated_bvecs",
                                "matrix")}
    a, b = (np.loadtxt(path, skiprows=1) for path in
            (folder / "fnit.eddy_outlier_map", ref / "native.eddy_outlier_map"))
    check(a.shape == b.shape and np.isin(a, [0, 1]).all() and np.isin(b, [0, 1]).all(),
          "invalid slice outlier map")
    outputs["outliers"] = dict(n=int(a.size), fnit=int(a.sum()), fsl=int(b.sum()),
                               differing=int((a != b).sum()))
    return outputs


def verify_reference(folder, meta, *, backend='cuda'):
    # Accept a frozen standard-suite run or an isolated full-FOV run.
    if (folder / "reference.json").exists():
        doc = read(folder / "reference.json")
        check(doc["inputs"] == meta["inputs"], "mismatched native inputs")
        hashes = doc["outputs"]
        seconds = doc["seconds"]
    else:
        receipt = folder / "rescored.json"
        doc = read(receipt if receipt.exists() else folder / "record.json")
        hashes = {row["reference_file"]: row["reference_sha256"] for row in doc["metrics"].values()}
        seconds = doc["reference_s"]
        for option, name in [("imain", "dwi.nii"), ("mask", "mask.nii"), ("acqp", "acqparams.txt"),
                             ("index", "index.txt"), ("bvecs", "bvec"), ("bvals", "bval")]:
            path = next(arg.split("=", 1)[1] for arg in doc["command"] if arg.startswith("--"+option+"="))
            check(digest(path) == meta["inputs"][name], "different reference inputs")
    for name in ("native.nii", "native.eddy_parameters", "native.eddy_rotated_bvecs"):
        check(digest(folder / name) == hashes[name], f"modified {name}")
    flags = digest(folder / "native.eddy_outlier_map")
    check(hashes.get("native.eddy_outlier_map", flags) == flags, "modified outlier table")
    hashes["native.eddy_outlier_map"] = flags
    check(np.isfinite(seconds) and seconds > 0, "invalid native time")
    if backend == "cuda":
        check_device(doc)
        check(doc["gpu"]["name"] == meta["device"], "different GPU models")
        check((folder / "native.eddy_command_txt").read_text().split() == doc["command"],
              "native command log changed")
    else:
        check(backend == "cpu", "unknown EDDY reference")
    check(meta["iterations"] == 2 and not meta["topup"] and doc["reference"] == "eddy_" + backend,
          "reference must use the two-iteration EDDY protocol")
    options = [arg for arg in doc["command"] if arg.startswith("--") and "/" not in arg]
    check({"--niter=2", "--fwhm=4,0", "--initrand=12345", "--repol"}.issubset(options),
          "mismatched FSL settings")
    if backend == "cuda":
        check(options == ["--flm=quadratic", "--slm=linear", "--resamp=jac", "--niter=2",
                          "--fwhm=4,0", "--ff=10", "--initrand=12345", "--nvoxhp=1000",
                          "--repol", "--nthr=1"], "unexpected EDDY-CUDA protocol")
        return dict(seconds=seconds, executable=doc["executable"], options=options,
                    outputs=hashes, reference=doc["reference"], gpu=doc["gpu"])
    return dict(seconds=seconds, executable=doc["executable"], options=options, outputs=hashes)


def current(args):
    """Evaluate repeated independent invocations of the one released implementation."""
    meta = None
    rows = []
    implementation = Path(__file__).resolve().parents[4] / "src/fnit/eddy"
    sources = {str(p.relative_to(implementation)): digest(p) for p in implementation.rglob("*.py")}
    inputs = {key: digest(args.data / key) for key in
              ("dwi.nii", "mask.nii", "bval", "bvec", "index.txt", "acqparams.txt")}
    if args.topup:
        for suffix in ("_fieldcoef.nii.gz", "_movpar.txt"):
            inputs["topup" + suffix] = digest(Path(str(args.topup) + suffix))
    seen = set()
    for root in args.candidate:
        header, record = measurement(root)
        qc = read(root / "1/fnit.eddy_qc.json")
        clock = (root / "1/timing.json").stat()
        identity = (clock.st_dev, clock.st_ino)
        check(identity not in seen, "duplicate candidate receipt")
        seen.add(identity)
        check(header["inputs"] == inputs and header["source"] == sources and
              header["script"] == digest(Path(__file__).with_name("measure.py")),
              "unexpected source or measurement inputs")
        expected_check = "within_shell_each_iteration" if args.topup else "within_shell_after_registration"
        check(qc["outlier_check"] == header["outlier_check"] == expected_check
              and qc.get("outlier_inverse_jacobian_max") == 3.0
              and qc["gp_seed_override"] == 12345 and qc["tf32"] and header["output_fov"] == "fsl_cuda"
              and qc["output_fov"] == header["output_fov"] and header["topup"] == bool(args.topup)
              and header["iterations"] == (8 if args.topup else 2), "wrong EDDY configuration")
        if meta is None:
            meta = header
        check(header == meta and (not rows or record["outputs"] == rows[0]["outputs"]),
              "different metadata or scientific results across repeated measurements")
        rows.append(record)
    report = dict(meta=meta, current=summary(rows), outputs=rows[0]["outputs"],
                  checked_files=sum(len(row["outputs"]) for row in rows))
    if args.native:
        check(not args.topup, "Independent reference is for two iterations without TOPUP")
        receipt = read(args.native / "reference.json")
        check(all(digest(args.native / key) == value for key, value in receipt["outputs"].items()),
              "modified native results")
        for candidate in args.candidate:
            for suffix in (".nii", ".eddy_parameters", ".eddy_rotated_bvecs", ".eddy_outlier_map"):
                image = candidate / "1" / ("fnit" + suffix)
                if suffix == ".nii" and not image.exists():
                    image = image.with_suffix(".nii.gz")
                check(not image.samefile(args.native / ("native" + suffix)),
                      "candidate and reference share an output")
        report["fsl"] = verify_reference(args.native, meta, backend=args.backend)
        report["default"] = score(args.candidate[0] / "1", args.native, args.data / "mask.nii")
        report["native_over_current"] = report["fsl"]["seconds"] / report["current"]["median_s"]
    if args.cpu_fov:
        check(args.native is not None, "inclusive FOV scoring requires an independent reference")
        alternate, row = measurement(args.cpu_fov)
        check(alternate == dict(meta, output_fov="fsl_cpu"), "more than the FOV changed")
        check(all(row["outputs"][k] == v for k, v in report["outputs"].items() if not k.startswith("fnit.nii")),
              "non-image results differ between output FOV conventions")
        report["cpu_fov"] = dict(**score(args.cpu_fov / "1", args.native, args.data / "mask.nii"),
                                 seconds=row["seconds"], outputs=row["outputs"])
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("FNIT median seconds", report["current"]["median_s"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--candidate", type=Path, action="append",
                        help="One or more current FNIT invocations")
    inputs.add_argument("--pair", nargs=2, type=Path, action="append", metavar=("BASE", "NEW"),
                        help="Audit previously recorded lossless optimization pairs")
    parser.add_argument("--topup", type=Path, help="Common TOPUP prefix for the current eight-iteration protocol")
    parser.add_argument("--native", type=Path)
    parser.add_argument("--cpu-fov", type=Path)
    parser.add_argument("--backend", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.candidate:
        return current(args)
    if args.topup:
        parser.error("--topup requires --candidate")
    metadata = {}
    rows = {"before": [], "after": []}
    outputs = None
    for pair in args.pair:
        for label, folder in zip(rows, pair):
            meta, row = measurement(folder)
            check(metadata.setdefault(label, meta) == meta, "source or protocol changed between pairs")
            if outputs is None:
                outputs = row["outputs"]
            check(outputs == row["outputs"], "scientific outputs differ")
            rows[label].append(row)
    sources = {k: v.pop("source") for k, v in metadata.items()}
    meta = metadata["after"]
    check(metadata["before"] == meta and meta["output_fov"] == "fsl_cuda", "different protocols")
    for name, sha in meta["inputs"].items():
        if not name.startswith("topup"):
            check(digest(args.data / name) == sha, "different diffusion inputs")
    ratios = [a["seconds"]/b["seconds"] for a, b in zip(*rows.values())]
    report = dict(meta=meta, source=sources, before=summary(rows["before"]), after=summary(rows["after"]),
                  paired_speedup=ratios, median_speedup=statistics.median(ratios),
                  identical_files=len(outputs)*len(ratios), outputs=outputs)
    if args.native:
        mask = args.data / "mask.nii"
        report["fsl"] = verify_reference(args.native, meta, backend=args.backend)
        report["default"] = score(args.pair[0][1] / "1", args.native, mask)
        report["native_over_new"] = report["fsl"]["seconds"]/report["after"]["median_s"]
    if args.cpu_fov:
        check(args.native is not None, "--cpu-fov requires --native")
        alternate, row = measurement(args.cpu_fov)
        check(alternate == dict(meta, source=sources["after"], output_fov="fsl_cpu"),
              "more than the FOV changed")
        check(all(row["outputs"][k] == v for k, v in outputs.items() if not k.startswith("fnit.nii")),
              "unexpected non-image change")
        report["cpu_fov"] = dict(**score(args.cpu_fov / "1", args.native, mask),
                                 seconds=row["seconds"], outputs=row["outputs"])
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(report["before"]["median_s"], report["after"]["median_s"], report["median_speedup"])


if __name__ == "__main__":
    main()
