"""Run the independent original-software workflow and export an FNIT-layout visit."""
import argparse
import csv
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from collections import Counter

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "reference"


def arguments(argv=None):
    root = Path(os.getenv("HEAD_REFERENCE_ROOT", ".")).expanduser().resolve()
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--subject", required=True, help="BIDS subject label, with or without sub-")
    p.add_argument("--session", default="01", help="BIDS session label, with or without ses-")
    p.add_argument("--bids", type=Path, default=root/"bids", help="Root containing dataset_description.json")
    p.add_argument("--supplemental", type=Path, default=root/"supplemental", help="Scanner products root")
    p.add_argument("--tools", type=Path, default=root/"tools", help="Installed reference resources")
    p.add_argument("--out", type=Path, default=root/"derivatives/head-reference", help="Independent archive root")
    output = p.add_mutually_exclusive_group()
    output.add_argument("--destination", type=Path, help="Output visit directory")
    output.add_argument("--output-root", type=Path, help="Delivery root, separate from --out")
    p.add_argument("--compact", action="store_true", help="Publish sub-<label>/ses-<visit> and reuse verified deliveries")
    p.add_argument("--cpus", type=int, default=8, help="Reference scheduler CPU budget")
    p.add_argument("--t1-fnirt-mm", choices=("1","2"), default=os.getenv("HEAD_T1_FNIRT_MM","1"))
    p.add_argument("--gradient-frame", choices=("rotated","ukb"), default="rotated")
    p.add_argument("--rmse", type=Path, help="Optional matching AMICO residual and model maps directory")
    p.add_argument("--blood-t1", type=float, help="Explicit conditional ASL blood T1 in seconds")
    p.add_argument("--label-duration", type=float, help="Explicit conditional ASL labelling duration in seconds")
    p.add_argument("--mra", type=Path, help="Separate verified TOF visit, only if absent from the archive")
    p.add_argument("--peer", type=Path, help="Optional peer visit for layout checks, never a processing input")
    p.add_argument("--qc", type=Path, help="Optional QC folder with a matching manifest")
    p.add_argument("--execute", action="store_true", help="Run after preflight. The default is read-only.")
    a = p.parse_args(argv)
    a.subject = "sub-" + a.subject.removeprefix("sub-")
    a.session = "ses-" + a.session.removeprefix("ses-")
    if not re.fullmatch(r"sub-[a-zA-Z0-9]+", a.subject) or not re.fullmatch(r"ses-[a-zA-Z0-9]+", a.session):
        p.error("Invalid BIDS labels")
    if not 1 <= a.cpus <= 128:
        p.error("--cpus must be in [1,128]")
    if a.blood_t1 is not None or a.label_duration is not None:
        if not all(v is not None and math.isfinite(v) and v > 0 for v in (a.blood_t1, a.label_duration)):
            p.error("Provide both --blood-t1 and --label-duration as finite positive seconds")
    for arg in ("bids","supplemental","tools","out","rmse","mra","peer","qc"):
        path = getattr(a, arg)
        if path is not None:
            setattr(a, arg, path.expanduser().resolve())
    a.source = a.out / a.subject / a.session
    label = a.subject if a.compact else a.subject + "-FNIT_Head_orig"
    if not a.destination:
        a.destination = (a.output_root or a.out.parent / "head") / label / a.session
    dest = a.destination.expanduser()
    if dest.is_symlink() or (a.execute and dest.exists() and not a.compact):
        p.error("--destination must be a new visit")
    a.destination = dest.resolve()
    if a.destination.parts[-2:] != (label, a.session):
        p.error("--destination does not match the requested visit")
    private = os.getenv("HEAD_IDP_DIR")
    protected = [HERE, a.bids, a.tools, a.supplemental]
    if private:
        protected.append(Path(private).expanduser().resolve())
    for target in (a.source,a.destination):
        for other in protected:
            if target == other or other in target.parents or target in other.parents:
                p.error("Keep results, inputs, software and private resources separate")
    if a.source == a.destination or a.source in a.destination.parents or a.destination in a.source.parents:
        p.error("The source and destination visits must be separate")
    return a


def note(message):
    print(message, file=sys.stderr, flush=True)


def conditional_options(a):
    if a.blood_t1 is None:
        return []
    asl = a.source / "asl"
    if not (asl/"differences.nii.gz").is_file() or not (asl/"pairs.tsv").is_file():
        note("Skipping conditional ASL: no raw pairs.")
        return []
    with (asl/"pairs.tsv").open(encoding="utf-8",newline="") as stream:
        counts = Counter(float(r["PLD_s"]) for r in csv.DictReader(stream,delimiter="\t"))
    if len(counts) < 3 or min(counts.values()) < 2 or not all(math.isfinite(t) and t >= 0 for t in counts):
        note("Skipping conditional ASL: need at least three delays with two pairs each.")
        return []
    try:
        from fnit.head_fnit.engine.src.asl_model import _design, _fit_block  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        note("Skipping conditional ASL: optional profile fit is not installed.")
        return []
    return ["--blood-t1", str(a.blood_t1), "--label-duration", str(a.label_duration)]


def tasks(a, stages):
    """Only offer tasks supported by the finalized reference visit."""
    if importlib.util.find_spec('scipy') is None:
        note('Skipping extra maps: SciPy unavailable.')
        return
    fsl = Path(os.environ["FSLDIR"])
    apply = os.access(fsl/"bin/applywarp", os.X_OK)
    if not apply:
        note("Skipping supplemental warps: applywarp unavailable.")
    if "anat" in stages and apply:
        yield "anatomy", []
    if "tbss" in stages and apply:
        if not os.access(fsl/"bin/fnirtfileutils", os.X_OK):
            note("Skipping diffusion supplement: fnirtfileutils unavailable.")
        elif "noddi" in stages and not ((a.rmse or a.source/"noddi")/"RMSE.nii.gz").is_file():
            note("Skipping diffusion supplement: no corresponding AMICO residual.")
        else:
            yield "diffusion", ["--rmse", str(a.rmse)] if a.rmse and "noddi" in stages else []
    if "bold" in stages:
        if apply:
            yield "functional", ["--jobs", str(min(12, a.cpus))]
        templates = a.tools / "templates/group"
        nt = json.loads((a.source/"func/qc.json").read_text())["n_volumes"]
        if nt > 101 and all((templates/f"melodic_IC_{k}.nii.gz").is_file() for k in (25,100)):
            yield "dual", []
        else:
            note("Skipping dual regression: absent group maps or insufficient time points.")
    if "asl_reg" in stages and apply:
        yield "perfusion", conditional_options(a)
    elif a.blood_t1 is not None:
        note("Skipping conditional ASL: no registered perfusion input or warp tool.")


def reusable(a):
    """Only resume the same archive and delivery. Never adopt a foreign visit."""
    if not a.destination.exists():
        return False
    from fnit.head_orig._layout import sha, verify
    if not a.compact or any(x is not None for x in (a.peer, a.mra, a.qc, a.rmse, a.blood_t1)):
        raise ValueError("Use a new destination for comparison or supplemental options")
    delivered = verify(a.destination)
    if (not delivered.get("compact") or delivered["subject"] != a.subject
            or delivered["session"] != a.session or delivered.get("custom_supplements")
            or delivered["source_sha256"] != sha(a.source / "mni/finalized.json")):
        raise ValueError("The existing delivery belongs to another source or mode")
    return True


def main(argv=None):
    os.umask(0o077)
    a = arguments(argv)
    common = [sys.executable, "-Bu"]
    driver = common + [REFERENCE/"pipeline.py", "--subject", a.subject, "--session", a.session,
                       "--bids", a.bids, "--supplemental", a.supplemental, "--tools", a.tools,
                       "--out", a.out, "--cpus", str(a.cpus), "--t1-fnirt-mm", a.t1_fnirt_mm,
                       "--gradient-frame", a.gradient_frame, "--steps", "all"]
    env = dict(os.environ, HEAD_COMPACT="1" if a.compact else "0")
    subprocess.run(driver, check=True, env=env)
    if not a.execute:
        return
    from fnit.head_orig import FNIT_Head_orig
    done = reusable(a)
    # The reference driver checks selection, inputs, code and archived maps on resume.
    subprocess.run(driver + ["--execute"], check=True, env=env)
    receipt = json.loads((a.source/"mni/finalized.json").read_text())
    if receipt["mni_outside"] or (receipt["idp"] is not None) != bool(os.getenv("HEAD_IDP_DIR")):
        raise RuntimeError("Archive layout or phenotype mode mismatch")
    if done:
        print("Verified existing output", a.destination, flush=True)
        return
    with tempfile.TemporaryDirectory(dir=a.out, prefix=".extra-") as tmp:
        extra = Path(tmp) / a.subject / a.session
        used = []
        threads = str(min(a.cpus, 4))
        env = dict(os.environ, OMP_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads, MKL_NUM_THREADS=threads)
        for task, options in tasks(a, set(receipt["stages"])):
            subprocess.run(common + [REFERENCE/"match_maps.py", "--source", a.source,
                           "--out", extra, "--tools", a.tools, "--task", task, *options], env=env, check=True)
            if not (extra/task/"complete.json").is_file():
                raise RuntimeError("Supplement did not complete: "+task)
            used.append(task)
        FNIT_Head_orig(a.source, a.destination, mra=a.mra, peer=a.peer, qc=a.qc,
                       supplement=extra if used else None, compact=a.compact)
    print("Output", a.destination, flush=True)


if __name__ == "__main__":
    main()
