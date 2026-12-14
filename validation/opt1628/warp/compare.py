"""Compare two FNIT source directories on archived, independently scored BOLD cases."""
import argparse
import hashlib
import importlib
import json
import statistics
import sys
import time
import types
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import fnit


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def functions(root, baseline, task):
    name = "fnit." + ("_frozen_" if baseline else "") + task
    if baseline:
        module = types.ModuleType(name)
        module.__path__ = [str(root / "src/fnit" / task)]
        module.__package__ = name
        sys.modules[name] = module
    target = importlib.import_module(name + (".standalone" if task == "fnirt" else ".core"))
    assert Path(target.__file__).parent.resolve() == (root / "src/fnit" / task).resolve()
    return target.run_fnirt if task == "fnirt" else target.TorchInvWarp


def values(path):
    return nib.load(path).get_fdata()


def bench(args, task):
    before = functions(args.base, True, task)
    after = functions(args.candidate, False, task)
    cuda = args.device == "cuda"
    sync = torch.cuda.synchronize if cuda else lambda: None
    files = ["registration.py"] if task == "fnirt" else ["_simplex.py", "_simplex_cuda.py"]
    inputs = {k: {name: digest(root / "src/fnit" / task / name) for name in files}
              for k, root in [("old", args.base), ("new", args.candidate)]}
    for i in args.cases:
        case = f"sub-{i:02d}"
        src = args.data / f"batch{1 + (i - 1) % 5}" / case / "FNIT_fnirt/1"
        ref = args.reference / case
        target = args.out / task / case
        target.mkdir(parents=True)
        a, b = src / "first.nii", src / "remaining_mean.nii"
        warp = src / "native_coeff.nii"
        paths = {"old": [], "new": []}
        qc = {}
        metadata = dict(case=i, task=task, device=args.device, torch=str(torch.__version__),
                        source=inputs, test_sha256=digest(Path(__file__)), inputs=[digest(a)])
        if task == "invwarp":
            official = json.loads((ref / "timing.json").read_text())
            assert official["rc"] == 0 and official["forward"] == digest(warp)
            assert official["reference"] == digest(a) and official["output"] == digest(ref / "native.nii")
            metadata.update(official_s=official["time"], reference=official["output"])
            metadata["inputs"].append(digest(warp))
        else:
            official = json.loads((src / "record.json").read_text())
            assert official["status"] == "paired" and official["subject"] == case
            assert official["metrics"]["warped"]["reference_sha256"] == digest(src / "native.nii")
            assert official["metrics"]["jacobian"]["reference_sha256"] == digest(src / "native_jac.nii")
            metadata["inputs"].append(digest(b))
            metadata.update(official_s=official["reference_s"], reference=[digest(src / f) for f in
                            ("native.nii", "native_jac.nii", "native_coeff.nii")])
        if cuda:
            metadata["gpu"] = torch.cuda.get_device_name()
            torch.cuda.reset_peak_memory_stats()
        outputs = {}
        for iteration in range(args.repeat + 1):
            order = [("old", before), ("new", after)]
            if (iteration + i) % 2:
                order.reverse()
            for tag, call in order:
                out = target / tag
                out.mkdir(exist_ok=True)
                sync()
                start = time.perf_counter()
                if task == "invwarp":
                    result = call(args.device)(a, warp, warp_convention="relative")
                    result.save(out / "inv.nii")
                else:
                    result = call(input=a, reference=b, config="default", cout=out / "coef.nii",
                                  iout=out / "image.nii", jout=out / "jac.nii", device=args.device,
                                  overwrite=True)
                sync()
                elapsed = time.perf_counter() - start
                paths[tag].append(elapsed)
                file_sha = {f.name: digest(f) for f in sorted(out.glob("*.nii"))}
                assert len(file_sha) == (3 if task == "fnirt" else 1)
                if tag in outputs:
                    assert outputs[tag] == file_sha
                outputs[tag] = file_sha
                if task == "invwarp":
                    qc[tag] = result.qc
                else:
                    qc[tag] = [{key: level.get(key) for key in
                                ("attempts", "accepted_iterations", "cost", "topology_projection_required")}
                               for level in result.qc["levels"]]
                del result
        match = outputs["old"] == outputs["new"]
        if cuda:
            metadata.update(peak_allocated=torch.cuda.max_memory_allocated(),
                            peak_reserved=torch.cuda.max_memory_reserved())
            assert metadata["peak_reserved"] <= 20_000_000_000
        if task == "invwarp":
            diff = np.linalg.norm(values(target / "new/inv.nii") - values(ref / "native.nii"), axis=3)
            metrics = dict(mean_mm=float(diff.mean()), maximum_mm=float(diff.max()), ge_1mm=int((diff >= 1).sum()),
                           above=qc["new"]["returned_above_tolerance"],
                           outside=qc["new"]["outside_voxels"], solved=qc["new"]["solver_converged"])
        else:
            def corr(x, y):
                return float(np.corrcoef(values(target / "new" / x).ravel(), values(src / y).ravel())[0, 1])
            metrics = dict(warped=corr("image.nii", "native.nii"), jacobian=corr("jac.nii", "native_jac.nii"))
        old_s, new_s = [statistics.median(paths[t][1:]) for t in ("old", "new")]
        data = dict(**metadata, metrics=metrics, old_s=old_s, new_s=new_s, ratio=old_s/new_s, times=paths,
                    same=match, same_qc=qc["old"] == qc["new"], signatures=outputs, qc=qc)
        (target / "audit.json").write_text(json.dumps(data, indent=2, allow_nan=False))
        print(task, i, round(old_s, 5), round(new_s, 5), round(old_s / new_s, 3), match, data["same_qc"],
              metrics, flush=True)
        if not (match and data["same_qc"]):
            raise RuntimeError("Output or convergence changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "candidate", "data", "reference", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--task", choices=("invwarp", "fnirt"), required=True)
    parser.add_argument("--cases", nargs="+", type=int, choices=range(1, 11), default=list(range(1, 11)))
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    assert args.repeat > 0 and len(set(args.cases)) == len(args.cases)
    if args.device == "cuda":
        props = torch.cuda.get_device_properties(0)
        assert "H200" in props.name
        torch.cuda.set_per_process_memory_fraction(min(1., 20e9 / props.total_memory))
    bench(args, args.task)
