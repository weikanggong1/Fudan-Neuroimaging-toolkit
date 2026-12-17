"""Compute tissue volumes from a single aligned T1 MRI visit."""
import argparse
from pathlib import Path
from . import run, run_skull, run_tissue


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anat", type=Path, required=True, help="Aligned T1 and tissue input directory")
    parser.add_argument("--assets", type=Path, required=True, help="Local MNI template directory")
    parser.add_argument("--out", type=Path, required=True, help="Separate result directory")
    parser.add_argument("--stage", choices=("all", "tissue", "skull"), default="all")
    args = parser.parse_args(argv)
    function = {"all": run, "tissue": run_tissue, "skull": run_skull}[args.stage]
    function(args.anat, args.assets, args.out)


if __name__ == "__main__":
    main()
