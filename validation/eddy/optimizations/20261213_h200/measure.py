"""Time the two-iteration matched diffusion protocol with independent outputs."""
import argparse
import json
import os
from pathlib import Path
import platform
import time
from collections import defaultdict
from functools import wraps

import torch

from fnit.eddy.fsl2111_strict import pipeline as pipe
from fnit import FNIT_eddy
from fnit.eddy import EDDYConfig
from validation.standard.anatomy import digest


def profile():
    """Measure non-overlapping top-level calls on the current CUDA stream."""
    events = defaultdict(list)

    def mark(owner, name, label):
        fn = getattr(owner, name)

        @wraps(fn)
        def timed(*a, **kw):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            result = fn(*a, **kw)
            end.record()
            events[label].append((start, end))
            return result
        setattr(owner, name, timed)

    for name in ("unwarp_scan_to_model", "model_to_scan", "parameter_update",
                 "detect_slice_outliers", "register_shell_mean", "_movement_displacement_rms"):
        mark(pipe, name, name)
    for name in ("fit", "predict"):
        mark(pipe.NewSphericalGP, name, "gp_" + name)
    return events


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--output-fov", choices=("fsl_cuda", "fsl_cpu"), default="fsl_cuda")
    p.add_argument("--default-iterations", action="store_true")
    p.add_argument("--topup", type=Path)
    p.add_argument("--outlier-statistics", choices=("pooled", "shell", "final_shell"))
    p.add_argument("--offset-model", choices=("linear", "none"))
    args = p.parse_args()
    if args.repeat < 1:
        p.error("repeat must be positive")
    data = args.data.resolve(strict=True)
    root = args.out.resolve()
    root.mkdir(exist_ok=False, parents=True)
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(min(1., 20e9 / props.total_memory), 0)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    inputs = {n: digest(data / n) for n in
              ("dwi.nii", "mask.nii", "index.txt", "acqparams.txt", "bvec", "bval")}
    if args.topup:
        for suffix in ("_fieldcoef.nii.gz", "_movpar.txt"):
            inputs["topup" + suffix] = digest(Path(str(args.topup) + suffix))
    options = {} if args.default_iterations else dict(niter=2, fwhm_mm=(4., 0.))
    if args.output_fov != "fsl_cuda":
        options["output_fov"] = args.output_fov
    for field in ("outlier_statistics", "offset_model"):
        value = getattr(args, field)
        if value is not None:
            options[field] = value
    src = Path(pipe.__file__).resolve().parents[1]
    hashes = {str(f.relative_to(src)): digest(f) for f in sorted(src.rglob("*.py"))}
    meta = dict(inputs=inputs, source=hashes, torch=torch.__version__, output_fov=args.output_fov,
                device=props.name, python=platform.python_version(),
                threads=torch.get_num_threads(), profile=args.profile,
                filetype=os.getenv("FSLOUTPUTTYPE"), script=digest(__file__),
                iterations=EDDYConfig(**options).niter, topup=bool(args.topup))
    if args.outlier_statistics is not None or args.offset_model is not None:
        config = EDDYConfig(**options)
        meta.update(outlier_statistics=config.outlier_statistics, offset_model=config.offset_model)
    print("Implementation", pipe.__file__, "threads", meta["threads"], flush=True)
    (root/"metadata.json").write_text(json.dumps(meta, indent=2))
    events = profile() if args.profile else {}
    for trial in range(1, args.repeat + 1):
        events.clear()
        dest = root / str(trial)
        dest.mkdir()
        cfg = EDDYConfig(**options)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        output = FNIT_eddy(device="cuda:0", config=cfg).run(
            data/"dwi.nii", data/"mask.nii", data/"acqparams.txt",
            data/"index.txt", data/"bvec", data/"bval", out=dest/"fnit",
            gp_seed=12345, ref_scan_no=0, topup=args.topup)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        peak = dict(allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
        times = {stage: sum(a.elapsed_time(b) for a, b in pairs_) / 1e3
                 for stage, pairs_ in events.items()}
        row = dict(seconds=seconds, **peak, stages_s=times,
                   outputs={f.name: digest(f) for f in dest.glob("fnit*") if f.is_file()})
        for name in ("fnit.eddy_parameters", "fnit.eddy_rotated_bvecs", "fnit.eddy_outlier_map"):
            assert name in row["outputs"]
        assert "fnit.nii.gz" in row["outputs"] or "fnit.nii" in row["outputs"]
        (dest / "timing.json").write_text(json.dumps(row, indent=2, allow_nan=False))
        print("WALL", trial, seconds, peak, times, flush=True)
        del output


if __name__ == "__main__":
    main()
