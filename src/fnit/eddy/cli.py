"""Command-line interface for TorchEDDY."""

import argparse
from . import EDDYConfig, TorchEDDY
from .ukb import run_ukb_eddy


def _arguments(parser):
    parser.add_argument("--raw-dir")
    parser.add_argument("--topup-dir")
    parser.add_argument("--output-dir")
    parser.add_argument("--synthstrip-weights", help="UKB mode: standard synthstrip.1.pt file/directory; default FNIT local resolver")
    parser.add_argument("--imain")
    parser.add_argument("--mask")
    parser.add_argument("--acqp")
    parser.add_argument("--index")
    parser.add_argument("--bvecs")
    parser.add_argument("--bvals")
    parser.add_argument("--topup")
    parser.add_argument("--out")
    parser.add_argument("--ref-scan-no", type=int,
                        help="0-based reference volume; default direct mode 0, UKB mode automatic b0 selection")
    parser.add_argument("--gp-seed", type=int)
    parser.add_argument("--output-fov", choices=("fsl_cuda", "fsl_cpu"),
                        help="Final mask convention: exclude (default fsl_cuda) or include (fsl_cpu) edge voxel centres")
    parser.add_argument("--outlier-statistics", choices=("pooled", "shell", "final_shell"),
                        help="Use pooled, per-shell or final-only per-shell DWI residual statistics")
    parser.add_argument("--offset-model", choices=("linear", "none"),
                        help="Fit a linear field offset (default) or omit it for data without TOPUP")
    parser.add_argument("--device")
    parser.add_argument("--overwrite", action="store_true")


def run(args):
    options = {name: getattr(args, name) for name in ("output_fov", "outlier_statistics", "offset_model")
               if getattr(args, name, None) is not None}
    settings = {"config": EDDYConfig(**options)} if options else {}
    if args.raw_dir:
        if not args.topup_dir or not args.output_dir:
            raise ValueError("--raw-dir requires --topup-dir and --output-dir")
        result, _ = run_ukb_eddy(
            args.raw_dir,
            args.topup_dir,
            args.output_dir,
            device=args.device,
            overwrite=args.overwrite,
            synthstrip_weights=args.synthstrip_weights,
            ref_scan_no=args.ref_scan_no,
            gp_seed=args.gp_seed,
            **settings,
        )
    else:
        required = (
            args.imain,
            args.mask,
            args.acqp,
            args.index,
            args.bvecs,
            args.bvals,
            args.out,
        )
        if any(v is None for v in required):
            raise ValueError(
                "direct mode requires --imain --mask --acqp --index --bvecs --bvals --out"
            )
        result = TorchEDDY(args.device, **settings).run(
            args.imain,
            args.mask,
            args.acqp,
            args.index,
            args.bvecs,
            args.bvals,
            topup=args.topup,
            out=args.out,
            ref_scan_no=0 if args.ref_scan_no is None else args.ref_scan_no,
            gp_seed=args.gp_seed,
            overwrite=args.overwrite,
        )
    print(result.qc)


def add_parser(commands):
    parser = commands.add_parser("eddy", help="UKB EDDY correction on PyTorch GPU")
    _arguments(parser)
    parser.set_defaults(_fnit_handler=run)
    return parser


def main(argv=None):
    parser = argparse.ArgumentParser(prog="fnit-eddy")
    _arguments(parser)
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
