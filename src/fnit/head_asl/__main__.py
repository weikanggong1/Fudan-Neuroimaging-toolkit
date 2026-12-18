"""Write a de-identified audit of supported ASL series in one DICOM visit."""
import argparse
import json
import os
from pathlib import Path
import tempfile

from .uih_tags import audit_directory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dicom-dir", required=True, type=Path, help="Single visit DICOM directory")
    parser.add_argument("--out", required=True, type=Path, help="Destination JSON outside the DICOM directory")
    parser.add_argument("--workers", type=int, default=4, help="Header reader threads, 1 through 16")
    args = parser.parse_args(argv)
    if (args.out.suffix.lower() != ".json" or args.out.is_symlink()
            or args.dicom_dir.resolve() in args.out.resolve().parents):
        parser.error("Use an independent .json file outside the input directory")
    audit = audit_directory(args.dicom_dir, workers=args.workers)
    data = json.dumps(audit, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.out.parent, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(data)
            f.close()
            os.replace(temp, args.out)
        finally:
            temp.unlink(missing_ok=True)
    print(json.dumps({"mode": audit["mode"], "series": len(audit["series"]),
                      "missing": audit["missing"], "calibrated": audit["calibrated"]}))


if __name__ == "__main__":
    main()
