"""Write regional cortical gray volumes from a saved TH3 vertex volume map."""
import argparse
import csv
from pathlib import Path

from .surface_roi_gpu import roi_th3_gray_volume


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vertex-volume", type=Path, required=True, help="TH3 .volume file in mm³")
    parser.add_argument("--annotation", type=Path, required=True, help="same hemisphere .annot file")
    parser.add_argument("--cortex-label", type=Path, required=True, help="same hemisphere cortex.label")
    parser.add_argument("--device", default="cuda:0", help="PyTorch device, defaults to cuda:0")
    parser.add_argument("--output", type=Path, required=True, help="new CSV file")
    args = parser.parse_args(argv)
    result = roi_th3_gray_volume(args.vertex_volume, args.annotation, args.cortex_label, device=args.device)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["region", "gray_volume_mm3"])
        writer.writerows(result.items())


if __name__ == "__main__":
    main()
