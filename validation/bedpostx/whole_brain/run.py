"""One complete masked BEDPOSTX benchmark from verified standard inputs."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


@contextmanager
def gpu_lock(path):
    if path is None:
        yield
    else:
        import fcntl
        with path.open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            yield


def run(args):
    if args.out.exists():
        raise FileExistsError(f"Choose a fresh output directory: {args.out}")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1")

    def task(name, *opts, gpu=False):
        settings = dict(env)
        if gpu:
            settings.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", NUMBA_NUM_THREADS="4")
        subprocess.run([sys.executable, str(HERE/name), *map(str, opts)], env=settings, check=True)

    root = args.out
    target = 960 if args.gradients else 580
    extra = ["--gradients", args.gradients] if args.gradients else []
    source = root/"standard" if args.mask == "synthstrip" else root
    task("prepare.py", "--data", args.data, "--out", source, *extra)
    if args.mask == "synthstrip":
        weights = ["--weights",args.weights] if args.weights else []
        with gpu_lock(args.gpu_lock):
            task("brain_input.py", "--source", source, "--out", root, *weights, gpu=True)
    case = ("--case", root)
    labels = ["fnit"]
    if args.previous_core:
        labels.append("previous")
    if args.repeat:
        labels.append("alternate")
    for label in labels:
        old = ("--previous-core", args.previous_core) if label == "previous" else ()
        seed = 8665905 if label == "alternate" else 8665904
        with gpu_lock(args.gpu_lock):
            task("fit.py", *case, "--out", root/label, "--seed", seed, *old, gpu=True)
        task("posterior.py", *case, "--label", label)
    for label, seed in [("fsl", 8665904), ("repeat", 8665905)][:1 + int(args.repeat)]:
        task("reference.py", *case, "--out", root/label, "--jobs", args.jobs,
             "--target", target, "--seed", seed)
        task("merge.py", *case, "--out", root/label)
        task("posterior.py", *case, "--label", label)
    shared = ("--fnit", root/"fnit", "--fsl", root/"fsl",
              "--mask", root/"input"/"nodif_brain_mask.nii.gz")
    task("score.py", *shared, "--audit-native", "--out", root/"metrics.json")
    if args.repeat:
        task("score.py", *shared, "--audit-native", "--repeat", root/"repeat", "--out", root/"paired.json")
        task("score.py", "--fnit", root/"alternate", "--fsl", root/"fnit",
             "--mask", root/"input/nodif_brain_mask.nii.gz", "--out", root/"fnit_repeat.json")
    task("plot.py", *shared, "--out", root/"brain.png")
    task("report.py", "--case", root, "--out", root/"summary.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--mask", choices=("synthstrip", "foreground"), default="synthstrip",
                   help="Run on the complete SynthStrip b0 mask or the original benchmark foreground")
    p.add_argument("--weights", type=Path, help="Verified synthstrip.1.pt file or weight directory")
    p.add_argument("--gradients", type=Path, help="ds000114 root with dwi.bval and dwi.bvec")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--repeat", action="store_true", help="Second seed for both FNIT and xfibres")
    p.add_argument("--previous-core", type=Path)
    p.add_argument("--gpu-lock", type=Path)
    args = p.parse_args()
    if args.jobs < 1:
        p.error("jobs must be positive")
    if args.weights and args.mask != "synthstrip":
        p.error("--weights requires --mask synthstrip")
    run(args)
