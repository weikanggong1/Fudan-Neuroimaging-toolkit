"""FNIT multimodal BIDS preprocessing and 3D TOF angiography."""
import argparse
import json
from pathlib import Path

from . import FNIT_Head_fnit


def main(argv=None):
    parser = argparse.ArgumentParser(prog="FNIT_Head_fnit", description=__doc__)
    for name in ("bids", "work-root", "assets", "output-root", "supplemental",
                 "schema", "calibration", "anatomy"):
        parser.add_argument("--" + name, type=Path, required=name in ("bids", "work-root", "assets"))
    for name in ("site", "subject", "session"):
        parser.add_argument("--" + name)
    parser.add_argument("--batch", default="head")
    for name in ("check-only", "stage-only", "compact", "all-visits", "mra-only"):
        parser.add_argument("--" + name, action="store_true")
    sdc = parser.add_mutually_exclusive_group()
    sdc.add_argument("--allow-no-sdc", action="store_true", default=True)
    sdc.add_argument("--require-sdc", dest="allow_no_sdc", action="store_false")
    parser.add_argument("--pick", action="append", default=[], metavar="MODALITY=RUN_OR_FILE")
    args = vars(parser.parse_args(argv))
    pairs = [p.partition("=") for p in args.pop("pick")]
    args["picks"] = {key: value for key, _, value in pairs}
    if len(args["picks"]) != len(pairs) or any(not v for v in args["picks"].values()):
        parser.error("Specify each --pick once with a nonempty value")
    if not args.pop("all_visits"):
        if not args["subject"]:
            parser.error("Choose --subject or --all-visits")
        print(json.dumps(FNIT_Head_fnit(**args), ensure_ascii=False))
        return 0
    if args["session"] or args["calibration"] or args["anatomy"]:
        parser.error("Single-visit paths and --session cannot be shared across visits")
    root = args["bids"]
    subjects = [root / args["subject"]] if args["subject"] else sorted(root.glob("sub-*"))
    results, failures = [], []
    for subject in subjects:
        if not subject.is_dir():
            continue
        visits = sorted(p.name for p in subject.glob("ses-*") if p.is_dir()) or [None]
        for visit in visits:
            try:
                results.append(FNIT_Head_fnit(**dict(args, subject=subject.name, session=visit)))
            except Exception as exc:
                failures.append(dict(subject=subject.name, session=visit, error=str(exc)))
    if not results and not failures:
        parser.error("No visits found")
    print(json.dumps(dict(results=results, failed=failures), ensure_ascii=False))
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())

