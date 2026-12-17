"""Run the native CUDA FIRST pipeline from a preprocessed T1w image."""

import argparse
from pathlib import Path

from .pipeline import run_first


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", dest="input_path", required=True, type=Path,
                        help="1 mm brain-extracted and bias-corrected 3D T1w NIfTI")
    parser.add_argument("--out", dest="output_dir", required=True, type=Path,
                        help="Independent output folder")
    parser.add_argument("--resources", required=True, type=Path,
                        help="Read-only data root with first/ and standard/ folders")
    parser.add_argument("--reuse-registration", action="store_true",
                        help="Reuse a matching local registration from the output folder")
    run_first(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
