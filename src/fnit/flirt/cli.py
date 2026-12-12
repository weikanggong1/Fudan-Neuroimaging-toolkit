"""Command line interface for the supported PyTorch FLIRT path."""

import argparse
import sys


def run_flirt(*args, **kwargs):
    """Load the numerical implementation only when running a command."""
    from .standalone import run_flirt as run
    return run(*args, **kwargs)


def build_parser(prog="fnit-flirt"):
    parser = argparse.ArgumentParser(
        prog=prog,
        description=(
            "Run the source-derived PyTorch implementation of FLIRT's supported "
            "12-DOF correlation-ratio or 6-DOF normalized-mutual-information "
            "registration path, or apply a known transform with -applyxfm. "
            "Other profiles are rejected."
        ),
        allow_abbrev=False,
    )
    add_arguments(parser)
    return parser


def add_arguments(parser):
    """Shared arguments for ``fnit flirt`` and ``fnit-flirt``."""
    parser.add_argument("-in", "--in", dest="input", required=True,
                        help="input/moving 3D image")
    parser.add_argument("-ref", "--ref", dest="reference", required=True,
                        help="reference/fixed image defining the output grid")
    parser.add_argument(
        "-out", "--out", dest="output",
        help="warped input on the reference grid",
    )
    parser.add_argument(
        "-omat", "--omat",
        help="input-to-reference 4x4 matrix in FSL scaled-mm coordinates",
    )
    parser.add_argument(
        "-init", "--init",
        help="initial registration matrix, or the matrix applied by -applyxfm",
    )
    parser.add_argument(
        "-applyxfm", action="store_true",
        help="resample without estimating a new registration",
    )
    parser.add_argument(
        "-usesqform", action="store_true",
        help="with -applyxfm, align input and reference qform/sform world coordinates",
    )
    parser.add_argument(
        "-inweight", "--inweight",
        help="input-space voxelwise registration weight",
    )
    parser.add_argument(
        "-refweight", "--refweight",
        help="reference-space voxelwise registration weight",
    )
    parser.add_argument("-dof", type=int, choices=(6, 12), default=12,
                        help="degrees of freedom; choose 6 with -cost normmi")
    parser.add_argument(
        "-cost", choices=("corratio", "normmi"), default="corratio",
        help="cost function; choose normmi with -dof 6",
    )
    parser.add_argument(
        "--device", default=None,
        help="PyTorch device, for example cpu, cuda, or cuda:1; default: CUDA when available",
    )
    parser.add_argument(
        "--execution", choices=("auto", "reference", "batched", "cuda_fast"), default="auto",
        help="CUDA always uses the fused search. CPU auto uses reference, with optional batched execution",
    )
    parser.add_argument("--candidate-batch-size", type=int, default=128,
                        help="maximum independent affine candidates per GPU chunk")
    parser.add_argument("--memory-budget-gb", type=float, default=20.0,
                        help="GPU memory budget; chunks also adapt to available memory")
    parser.add_argument(
        "--overwrite", action="store_true",
        help="replace existing output files; outputs are otherwise protected",
    )
    return parser


def run_from_args(args, runner):
    """Forward the shared parsed arguments to the selected Python entry."""
    return runner(
        args.input,
        args.reference,
        output=args.output,
        omat=args.omat,
        init=args.init,
        inweight=args.inweight,
        refweight=args.refweight,
        dof=args.dof,
        cost=args.cost,
        applyxfm=args.applyxfm,
        usesqform=args.usesqform,
        device=args.device,
        execution=args.execution,
        candidate_batch_size=args.candidate_batch_size,
        memory_budget_gb=args.memory_budget_gb,
        overwrite=args.overwrite,
    )


def main(argv=None, *, prog="fnit-flirt"):
    parser = build_parser(prog=prog)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        run_from_args(args, run_flirt)
    except (FileExistsError, FileNotFoundError, ImportError,
            NotImplementedError, TypeError, ValueError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
