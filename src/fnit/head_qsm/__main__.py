"""Write or verify the HEAD scanner QSM sidecar from original UIH DICOM."""
import argparse
import json
from pathlib import Path

from .convert import annotate_uih_qsm, convert_uih_qsm


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dicom-dir", type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--bids", type=Path)
    group.add_argument("--nifti", type=Path)
    p.add_argument("--subject")
    p.add_argument("--session", default="01")
    p.add_argument("--supplemental", type=Path)
    p.add_argument("--series-number", type=int)
    p.add_argument("--check-only", action="store_true")
    a = p.parse_args(argv)
    opts = dict(series_number=a.series_number, check_only=a.check_only)
    if a.nifti:
        if a.subject or a.supplemental or a.session != "01":
            p.error("Use subject, session and supplemental only with --bids")
        result = annotate_uih_qsm(a.nifti, a.dicom_dir, **opts)
    else:
        if not a.subject:
            p.error("--bids requires --subject")
        result = convert_uih_qsm(a.dicom_dir, a.bids, a.subject, a.session,
                                 supplemental=a.supplemental, **opts)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
