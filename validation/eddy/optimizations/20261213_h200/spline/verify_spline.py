"""Check the archived EDDY spline results, or compare a checkout with the fixed baseline."""
import argparse
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter


ARCHIVE = Path(__file__).with_name("report.public.json")
ROOT = ARCHIVE.resolve().parents[5]
SOURCE = ROOT / "src/fnit/eddy/fsl2111_strict"


def digest(path):
    h = sha256()
    with Path(path).open("rb") as src:
        for block in iter(lambda: src.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_record(record):
    total = 0
    for label in ("REDUCED", "EXTRAS"):
        obj = record[label]
        count = math.prod(obj["shape"])
        for axis in ("-3", "-2", "-1"):
            if obj["axes"][axis] != {"checked": count, "unequal": 0}:
                raise ValueError(f"{label}: unequal or missing axis {axis}")
        if 3 * count != obj["elements_checked"]:
            raise ValueError(f"{label}: incorrect total")
        total += 3 * count
        for key in ("coefficients", "periodic", "mirror"):
            item = obj[key]
            if not item["equal_before_timing"]:
                raise ValueError(f"{label}: unequal {key}")
            samples = [item["trials_ms"][side] for side in ("base", "fast")]
            if not all(len(vals) == 7 and all(0 < t < math.inf for t in vals)
                       for vals in samples):
                raise ValueError(f"{label}: incomplete {key} timings")
            if [median(vals) for vals in samples] != item["median_ms"]:
                raise ValueError(f"{label}: incorrect {key} median")
    print(f"Verified {total} intermediate values and 84 timed calls in the record")


def timed_pair(old, new, data):
    import torch

    if not torch.equal(old(data), new(data)):
        raise ValueError("Spline outputs differ before timing")
    times = {"base": [], "fast": []}
    calls = [("base", old), ("fast", new)]
    for _ in range(7):
        for name, fn in calls:
            torch.cuda.synchronize()
            start = perf_counter()
            output = fn(data)
            torch.cuda.synchronize()
            times[name].append(1000 * (perf_counter() - start))
            del output
        calls.reverse()
    return {"trials_ms": times, "median_ms": [median(v) for v in times.values()],
            "equal_before_timing": True}


def compare(path, expected, old, new):
    import nibabel as nib
    import numpy as np
    import torch

    bound = digest(path)
    if bound != expected["filesha256"]:
        raise ValueError(f"Unexpected input digest for {path}")
    x = nib.load(path).get_fdata(dtype=np.float32)
    data = torch.as_tensor(x, device="cuda").movedim(-1, 0).contiguous()
    if list(data.shape) != expected["shape"]:
        raise ValueError("Expected the measured volume dimensions")
    axes = {str(i): {"checked": 0, "unequal": 0} for i in (-3, -2, -1)}
    for batch in data.split(4):
        for axis in (-3, -2, -1):
            a = old._periodic_prefilter_axis(batch, axis)
            b = new._periodic_prefilter_axis(batch, axis)
            mismatches = int((a != b).sum())
            if a.dtype != b.dtype or not torch.equal(a, b):
                raise ValueError(f"Axis {axis} has {mismatches} differences")
            axes[str(axis)]["checked"] += a.numel()
            batch = b
    result = {"shape": list(data.shape), "filesha256": bound, "axes": axes,
              "elements_checked": sum(item["checked"] for item in axes.values())}
    result["coefficients"] = timed_pair(
        old.fsl_cubic_coefficients, new.fsl_cubic_coefficients, data[0])
    grid = torch.stack(torch.meshgrid(
        *(torch.arange(n, device="cuda", dtype=torch.float32) for n in data.shape[1:]),
        indexing="ij")) - 0.45
    coeff = old.fsl_cubic_coefficients(data[0])
    for edge in ("periodic", "mirror"):
        result[edge] = timed_pair(
            lambda c: old.sample_cubic_periodic_fast(c, grid, edge),
            lambda c: new.sample_cubic_periodic_fast(c, grid, edge), coeff)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-record", action="store_true")
    parser.add_argument("--baseline", type=Path, help="Unmodified spline.py from 760d6eea")
    parser.add_argument("--reduced", type=Path, help="Directory of the 22-volume input")
    parser.add_argument("--full", type=Path, help="Directory of the 52-volume input")
    parser.add_argument("--out", type=Path, help="New result JSON file")
    args = parser.parse_args()
    record = json.loads(ARCHIVE.read_text())
    check_record(record)
    if args.check_record:
        for file, value in [(SOURCE / "spline.py", record["candidate"]),
                            (SOURCE / "_spline_cuda.py", record["cuda"]),
                            (ROOT / "tests/eddy/test_spline_cuda.py",
                             record["tests"]["test_source_sha256"])]:
            if digest(file) != value:
                raise ValueError(f"Checkout differs from measured source: {file.name}")
        print("Measured source and test hashes match")
        return
    if not all((args.baseline, args.reduced, args.full, args.out)):
        parser.error("Provide --baseline, --reduced, --full and --out for a new measurement")
    if args.out.exists():
        raise FileExistsError(args.out)
    if digest(args.baseline) != record["base"]:
        raise ValueError("Wrong baseline spline.py")

    import torch
    from fnit.eddy.fsl2111_strict import spline, _spline_cuda

    if not Path(spline.__file__).samefile(SOURCE / "spline.py"):
        raise ValueError("Set PYTHONPATH to this checkout's src directory")
    spec = spec_from_file_location("eddy_spline_baseline", args.baseline)
    old = module_from_spec(spec)
    spec.loader.exec_module(old)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    props = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(min(1., 20e9 / props.total_memory))
    result = {"gpu": props.name, "torch": torch.__version__,
              "base_commit": record["base_commit"], "base": record["base"],
              "candidate": digest(spline.__file__), "cuda": digest(_spline_cuda.__file__)}
    for tag, directory in (("REDUCED", args.reduced), ("EXTRAS", args.full)):
        result[tag] = compare(directory / "dwi.nii", record[tag], old, spline)
    result["peak"] = torch.cuda.max_memory_allocated()
    check_record(result)
    with args.out.open("x", encoding="utf-8") as dst:
        json.dump(result, dst, allow_nan=False, indent=2)
        dst.write("\n")


if __name__ == "__main__":
    main()
