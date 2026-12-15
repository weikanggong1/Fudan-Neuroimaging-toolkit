"""Run from checkout: python -m validation.standard.run --help."""
import argparse
import hashlib
import gc
from contextlib import contextmanager
import json
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import time
import traceback

import fnit
from fnit._public_api import PUBLIC_APIS
import torch

from . import anatomy, tasks, advanced_dwi
from .anatomy import digest
from .inputs import prepare
from .metrics import compare
from .prepare_data import SUBJECTS, verify_subject, verify_fixed

EXTRA = {
    "FNIT_convert_space": "MNI volume or fsaverage surface and the corresponding projection templates",
    "FNIT_fs_segment_subregions": "atlas and matched subregion reference from a reconstructed subject",
    "FNIT_recon_all": "CUDA mesh weights, atlases, mesh assets and an independent recon-all reference",
    "FNIT_fslvbm": "standard-space template, priors and matched FSL VBM recipe",
    "FNIT_fMRIVolume_pipeline": "matched BIDS volume reference and T1 to template assets",
    "FNIT_fMRISurface_pipeline": "matched surface reconstruction and fsLR reference",
    "FNIT_newmsm": "cortical spheres, sulcal features and target mesh",
    "FNIT_mshbm": "fsLR32k sessions, group prior and CBIG reference",
    "FNIT_topup": "reverse phase-encoded b0 and validated acquisition table",
    "FNIT_eddy": "validated readout and phase-encoding metadata",
    "FNIT_noddi": "multi-shell diffusion acquisition and corresponding AMICO fit",
    "FNIT_dMRIPipeline": "reversed phase-encoding series and multi-shell inputs",
    "FNIT_UKBconnectomePipeline": "multi-shell data and matched atlas, segmentation and tracking reference",
    "FNIT_bwas": "group phenotype, covariates and aligned timeseries",
    "FNIT_bigflica": "aligned group modality matrices and original BigFLICA",
    "FNIT_superbigflica": "aligned group modality matrices, outcome and original SuperBigFLICA",
}


def write(path, obj):
    interim = path.with_suffix(".partial")
    interim.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False))
    interim.replace(path)


@contextmanager
def gpu_slot(gpu, path):
    if not gpu or not path:
        yield
        return
    import fcntl
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            torch.cuda.synchronize(gpu)
            torch.cuda.empty_cache()


def timed(fn, device=None):
    if device:
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    result = fn()
    if device:
        torch.cuda.synchronize(device)
    return time.perf_counter()-start, result


def external(argv, folder, record, name, timeout, custom=None):
    if name in ("FNIT_probtrackx2", "FNIT_bedpostx"):
        from .tracking_gpu import run_cuda
        return run_cuda(argv, folder, record, timeout)
    if name == "FNIT_eddy":
        from validation.eddy.gpu_reference import run_cuda
        return run_cuda(argv, folder, record, timeout)
    if name == "FNIT_mmorf":
        from . import mmorf_gpu
        return mmorf_gpu.run(argv, folder, record, timeout, record["device"])
    if callable(argv):
        import sklearn
        record.update(reference="sklearn", reference_version=sklearn.__version__)
        return timed(argv)[0]
    argv = list(map(str, argv))
    binary = shutil.which(argv[0])
    record["command"] = argv
    if not binary:
        raise FileNotFoundError(argv[0])
    fmt = "NIFTI_GZ" if name in ("FNIT_dtifit", "FNIT_melodic", "FNIT_melodic_bids") else "NIFTI"
    if custom:
        fmt = custom.get("format", fmt)
    env = dict(os.environ, FSLOUTPUTTYPE=fmt, CUDA_VISIBLE_DEVICES="")
    record.update(reference=argv[0], executable=digest(binary), FSLOUTPUTTYPE=fmt)
    with (folder / "reference.log").open("w") as stream:
        return timed(lambda: subprocess.run(argv, env=env, cwd=folder, check=True,
                                            stdout=stream, stderr=subprocess.STDOUT,
                                            timeout=timeout))[0]


def prepare_fs_gpu(args, name, subject, folder):
    """Generate one CUDA receipt when the user did not supply a reference directory."""
    from validation.fsgpu_1213.run import main as launch
    from .gpu_reference import devices

    props = torch.cuda.get_device_properties(args.device)
    uuid = 'GPU-' + str(props.uuid).removeprefix("GPU-")
    matches = [i for i, device in devices().items() if device[1] == uuid]
    if len(matches) != 1:
        raise ValueError("A single physical H200 must match the FNIT device")
    source = folder.resolve() / "official_gpu"
    options = ["--data", str(args.data), "--out", str(source),
               "--fs", os.environ["FREESURFER_HOME"], "--gpu", matches[0],
               "--function", name, "--subject", subject, "--timeout", str(args.timeout)]
    for flag, key in (("--torch-python","FNIT_FS_GPU_PYTHON"), ("--torch-path","FNIT_FS_GPU_PATH"),
                      ("--tf-python","FNIT_FS_TF_PYTHON"), ("--tf-libs","FNIT_FS_TF_LIBS")):
        if os.environ.get(key):
            options.extend([flag, os.environ[key]])
    launch(options)
    return source


def load_reference(source, inputs, name, subject, folder, record, *, historical=False):
    base = source / subject / name
    receipt = json.loads((base / "timing.json").read_text())
    filename = "native.lta" if name == "FNIT_mri_robust_register" else "native.nii.gz"
    output = base / filename
    hashes = [digest(inputs["raw_t1"])]
    if name in ("FNIT_SynthMorph", "FNIT_mri_robust_register"):
        hashes.append(digest(inputs["fixed"]))
    if (receipt["function"] != name or receipt["subject"] != subject
            or receipt["returncode"] or hashes != receipt["inputs"]
            or receipt["output"] != digest(output) or not receipt["seconds"] > 0):
        raise ValueError("invalid or mismatched external timing receipt")
    if historical and receipt.get("reference_device", "cpu") != "cpu":
        raise ValueError("Cannot relabel a GPU receipt as a CPU measurement")
    if name in anatomy.NAMES and not historical:
        from validation.fsgpu_1213 import validate_receipt
        validate_receipt(receipt, name, subject, base)
        record.update(reference_device="cuda", reference_gpu=receipt["reference_gpu"],
                      reference_gpu_uuid=receipt["gpu_uuid"], reference_proof=receipt["proof"])
    else:
        record["reference_device"] = "cpu"
    (folder / filename).symlink_to(output.resolve())
    record.update(reference=receipt["argv"][0], reference_version=receipt["version"],
                  executable=receipt["executable"], command=receipt["argv"],
                  separate_host=receipt.get("host") != platform.node(),
                  reference_receipt=digest(base / "timing.json"))
    return receipt["seconds"]


def evaluate(name, subject, inputs, folder, args, record):
    device = args.device
    gpu = device if device.startswith("cuda") else None
    record["device"] = device
    if name in anatomy.NAMES and not getattr(args, "historical_fs_cpu", False):
        if not gpu or name in args.plans:
            raise ValueError("Use CUDA with a verified FreeSurfer GPU reference")
    record["reference_device"] = "cpu"
    if name in ("FNIT_mmorf", "FNIT_eddy", "FNIT_probtrackx2", "FNIT_bedpostx"):
        if not gpu:
            raise ValueError(f"{name} paired validation requires CUDA")
        record["gpu_uuid"] = str(torch.cuda.get_device_properties(gpu).uuid)
        record["reference_device"] = "cuda"
    if name == "FNIT_WMHSynthSeg":
        record["full_view_blocks"] = bool(gpu)
        record["wmh_fp32"] = getattr(args, "wmh_fp32", False)
    if name == "FNIT_mri_robust_register":
        record["ordered_cpu_irls"] = getattr(args, "ordered_cpu_irls", False)
    if gpu:
        torch.cuda.set_device(gpu)
        torch.cuda.empty_cache()
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    record["stage"] = "prepare"
    plan = args.plans.get(name)
    if not plan and name in ("FNIT_SynthMorph", "FNIT_mri_robust_register"):
        verify_fixed(args.data, subject)
    start = time.perf_counter()
    with gpu_slot(gpu if name in ("FNIT_fslfast", "FNIT_mmorf", "FNIT_probtrackx2") else None, args.gpu_lock):
        if plan:
            from .recipes import build
            argv, run, pairs = build(name, inputs, folder, device, plan, subject,
                                     args.data.resolve(), record)
        elif name == "FNIT_WMHSynthSeg" and record["wmh_fp32"]:
            argv, run, pairs = anatomy.build(name, inputs, folder, device, wmh_fp32=True)
        elif name == "FNIT_mri_robust_register" and record["ordered_cpu_irls"]:
            from . import robust
            argv, run, pairs = robust.build(name, inputs, folder, device, ordered_cpu_irls=True)
        elif "extras" in inputs:
            argv, run, pairs = advanced_dwi.build(name, inputs, folder, device)
        else:
            argv, run, pairs = tasks.build(name, inputs, folder, device)
    record["setup_and_queue_s"] = time.perf_counter()-start
    if not pairs:
        raise ValueError("no outputs to score")
    fs = not plan and name in (*anatomy.NAMES, "FNIT_mri_robust_register") and args.fs_reference
    if not fs and name in anatomy.NAMES and not args.historical_fs_cpu:
        fs = prepare_fs_gpu(args, name, subject, folder)
    if fs:
        record["order"] = ["reference", "fnit"]
    for step in record["order"]:
        record["stage"] = step
        if step == "reference":
            with gpu_slot(gpu if name in ("FNIT_mmorf", "FNIT_eddy", "FNIT_probtrackx2", "FNIT_bedpostx") else None, args.gpu_lock):
                record["reference_s"] = (load_reference(fs, inputs, name, subject, folder, record, historical=args.historical_fs_cpu)
                                         if fs else external(argv, folder, record, name, args.timeout, plan))
        else:
            with gpu_slot(gpu, args.gpu_lock):
                if gpu:
                    torch.cuda.reset_peak_memory_stats(gpu)
                elapsed, result = timed(run, gpu)
                record["fnit_s"] = elapsed
                if hasattr(result, "converged"):
                    record["converged"] = bool(result.converged)
                if gpu:
                    record.update(allocated=torch.cuda.max_memory_allocated(gpu),
                                  reserved=torch.cuda.max_memory_reserved(gpu))
                del result
    record["stage"] = "score"
    record["metrics"] = {}
    for key, a, b, kind, *mask in pairs:
        if Path(a).samefile(b):
            raise ValueError("paired outputs must be independent")
        score = compare(a, b, kind, *mask)
        score.update(kind=kind, candidate_sha256=digest(a), reference_sha256=digest(b),
                     candidate_file=str(Path(a).relative_to(folder)), reference_file=str(Path(b).relative_to(folder)))
        record["metrics"][key] = score
    record.update(status="paired", stage="complete")


def summarize(rows):
    summary = {}
    for name in sorted({r["function"] for r in rows}):
        cases = [r for r in rows if r["function"] == name]
        pairs = [r for r in cases if r["status"] == "paired"]
        item = summary[name] = dict(paired=len(pairs), total=len(cases),
                                   subjects=len({r["subject"] for r in pairs}))
        if pairs:
            devices = {r.get("reference_device", "unknown") for r in pairs}
            if len(devices) != 1:
                raise ValueError("Do not mix GPU and CPU references in the same summary")
            item["reference_device"] = devices.pop()
            for key in ("fnit_s", "reference_s"):
                item[key] = statistics.median(r[key] for r in pairs)
            if not any(r.get("separate_host") for r in pairs):
                item["median_ratio"] = statistics.median(r["reference_s"]/r["fnit_s"] for r in pairs)
            item["metrics"] = {metric: {
                key: statistics.median(r["metrics"][metric][key] for r in pairs)
                for key in ("r", "mae", "rmse", "dice", "mean_abs_r", "mean_mm", "p99_abs", "max_abs")
                if all(key in r["metrics"][metric] for r in pairs)}
                for metric in pairs[0]["metrics"]}
    return summary


def provenance():
    source = Path(fnit.__file__).resolve().parent
    h = hashlib.sha256()
    for p in sorted(source.rglob("*.py")):
        h.update(str(p.relative_to(source)).encode()+b"\0"+digest(p).encode())
    return dict(source_sha256=h.hexdigest(), python=platform.python_version(),
                variables={k: os.getenv(k) for k in (
                    "MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TORCH_COMPILE_DISABLE")})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path)
    p.add_argument("--extras", type=Path, help="One independent multi-shell acquisition")
    p.add_argument("--out", type=Path)
    p.add_argument("--inputs", type=Path)
    p.add_argument("--function", nargs="+", choices=sorted(PUBLIC_APIS))
    p.add_argument("--subject", nargs="+", choices=SUBJECTS, default=SUBJECTS)
    p.add_argument("--fs-reference", type=Path)
    p.add_argument("--historical-fs-cpu", action="store_true",
                   help="Explicitly replay archived FreeSurfer CPU protocols")
    p.add_argument("--recipes", type=Path, help="Trusted local specs with external command arguments")
    p.add_argument("--gpu-lock", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--wmh-fp32", action="store_true",
                   help="Disable TF32 convolutions for full-view CUDA WMH")
    p.add_argument("--ordered-cpu-irls", action="store_true",
                   help="Use ordered CPU IRLS for CUDA robust registration only")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--timeout", type=int, default=3600)
    p.add_argument("--list", action="store_true")
    p.add_argument("--require-all", action="store_true")
    args = p.parse_args(argv)
    args.plans = json.loads(args.recipes.read_text()) if args.recipes else {}
    if not isinstance(args.plans, dict) or args.plans.keys() - PUBLIC_APIS.keys():
        p.error("unknown recipe names")
    if args.list:
        for name in PUBLIC_APIS:
            print(name, EXTRA.get(name, "standard"))
        return 0
    if bool(args.data) == bool(args.extras) or not args.out or args.repeat < 1 or args.timeout <= 0:
        p.error("specify exactly one of --data or --extras, --out and positive --repeat")
    if args.wmh_fp32 and (not args.device.startswith("cuda") or
                         args.function != ["FNIT_WMHSynthSeg"] or args.plans):
        p.error("--wmh-fp32 requires CUDA and only FNIT_WMHSynthSeg")
    if args.ordered_cpu_irls and (not args.device.startswith("cuda") or
                                  args.function != ["FNIT_mri_robust_register"] or args.plans):
        p.error("--ordered-cpu-irls requires CUDA and only FNIT_mri_robust_register")
    if args.extras:
        if args.subject is not SUBJECTS or args.plans:
            p.error("--extras selects its own acquisition without --subject or --recipes")
        args.function = args.function or list(advanced_dwi.NAMES)
        if set(args.function) - set(advanced_dwi.NAMES):
            p.error("--extras accepts TOPUP, EDDY and NODDI only")
        args.subject = [args.extras.resolve(strict=True).name]
    if len(set(args.subject)) != len(args.subject) or (args.function and
            len(set(args.function)) != len(args.function)):
        p.error("duplicate subjects or functions")
    root = (args.data or args.extras).resolve(strict=True)
    dest = args.out.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    functions = args.function or list(PUBLIC_APIS)
    cache = (args.inputs or dest / "inputs").resolve()
    meta = dict(**provenance(), fnit=fnit.__version__, source=fnit.__file__, torch=torch.__version__,
                host=platform.node(), hardware=platform.platform(), threads=torch.get_num_threads(),
                affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                functions=functions, subjects=args.subject, repeat=args.repeat,
                files={f.name: digest(f) for f in Path(__file__).parent.glob("*.py")})
    if args.device.startswith("cuda"):
        props = torch.cuda.get_device_properties(args.device)
        meta.update(gpu=props.name, gpu_uuid=str(getattr(props, "uuid", "")))
        torch.cuda.set_per_process_memory_fraction(min(1.0, 20e9/props.total_memory), args.device)
    write(dest / "environment.json", meta)
    rows = []
    for subject in args.subject:
        if args.extras:
            inputs = {"extras": str(root)}
            write(dest / "extra_inputs.json", {p.name: digest(p) for p in root.iterdir() if p.is_file()})
        else:
            verify_subject(root, subject)
            inputs = prepare(root, cache, subject)
        for name in functions:
            for rep in range(args.repeat):
                folder = dest / subject / name / str(rep+1)
                folder.mkdir(parents=True)
                order = ["reference", "fnit"]
                if ((0 if args.extras else SUBJECTS.index(subject))+rep) % 2:
                    order.reverse()
                row = dict(subject=subject, function=name, repeat=rep+1, order=order)
                if name in EXTRA and name not in args.plans and not args.extras:
                    row.update(status="unavailable", reason=EXTRA[name])
                else:
                    try:
                        evaluate(name, subject, inputs, folder, args, row)
                    except Exception as exc:
                        row.update(status="failed", reason=str(exc))
                        (folder / "error.txt").write_text(traceback.format_exc())
                    gc.collect()
                write(folder / "record.json", row)
                rows.append(row)
                print(subject, name, rep+1, row["status"], row.get("fnit_s", ""),
                      row.get("reference_s", ""), row.get("reason", ""), flush=True)
        write(dest / "summary.json", summarize(rows))
    print("Paired", sum(r["status"] == "paired" for r in rows), "/", len(rows),
          "Failed", sum(r["status"] == "failed" for r in rows),
          "Unavailable", sum(r["status"] == "unavailable" for r in rows))
    return int(any(r["status"] == "failed" or
                   ((args.function or args.require_all) and r["status"] != "paired") for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
