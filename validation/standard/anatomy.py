"""Independent FreeSurfer CLI reference. Can run on a separate CPU machine."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time

NAMES = ("FNIT_SynthStrip", "FNIT_SynthSeg", "FNIT_SynthSegPlus", "FNIT_SynthSR",
         "FNIT_WMHSynthSeg", "FNIT_SynthMorph")


def digest(path):
    h = sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def command(name, t1, dest, fixed=None):
    if name == "FNIT_SynthStrip":
        return ["mri_synthstrip", "-i", t1, "-m", dest]
    if name in ("FNIT_SynthSeg", "FNIT_SynthSegPlus"):
        args = ["mri_synthseg", "--i", t1, "--o", dest, "--cpu", "--threads", "4"]
        return args + (["--parc"] if name.endswith("Plus") else [])
    if name == "FNIT_SynthMorph":
        return ["mri_synthmorph", "register", "-m", "affine", "-o", dest, t1, fixed]
    if name == "FNIT_SynthSR":
        return ["mri_synthsr", "--i", t1, "--o", dest, "--cpu", "--threads", "4"]
    if name == "FNIT_WMHSynthSeg":
        return ["mri_WMHsynthseg", "--i", t1, "--o", dest, "--device", "cpu", "--threads", "4"]
    raise KeyError(name)


def build(name, inputs, out, device, *, wmh_fp32=False):
    import fnit
    import nibabel as nib
    target = out / "fnit.nii.gz"
    attr, kind = {
        "FNIT_SynthSeg": ("segmentation", "labels"), "FNIT_SynthSegPlus": ("combined", "labels"),
        "FNIT_SynthStrip": ("mask", "mask"), "FNIT_SynthMorph": ("moved", "image"),
        "FNIT_SynthSR": ("image", "image"), "FNIT_WMHSynthSeg": ("segmentation", "labels"),
    }[name]
    fixed = inputs.get("fixed")
    argv = command(name, inputs["raw_t1"], out / "native.nii.gz", fixed)
    model = getattr(fnit, name)

    def run():
        if name == "FNIT_SynthMorph":
            result = model(device=device, model="affine")(inputs["raw_t1"], fixed)
        elif name == "FNIT_WMHSynthSeg" and str(device).startswith("cuda"):
            result = model(device=device, full_view_blocks=True,
                           cudnn_tf32=not wmh_fp32)(inputs["raw_t1"])
        elif name in ("FNIT_SynthSeg", "FNIT_SynthSegPlus"):
            # mri_synthseg without --keepgeom returns its working grid.
            result = model(device=device)(inputs["raw_t1"], keep_geometry=False)
        else:
            result = model(device=device)(inputs["raw_t1"])
        if name == "FNIT_SynthSR":
            result.image.save(target)
        else:
            nib.save(getattr(result, attr), target)
    return argv, run, [(attr, target, out / "native.nii.gz", kind)]


def acquire(root, output, subject, name):
    def t1(s):
        return root / s / "ses-test" / "anat" / f"{s}_ses-test_T1w.nii.gz"

    case = output / subject / name
    case.mkdir(parents=True, exist_ok=True)
    ref = case / "native.nii.gz"
    receipt = case / "timing.json"
    fixed = t1("sub-02" if subject == "sub-01" else "sub-01")
    hashes = [digest(t1(subject))]
    if name == "FNIT_SynthMorph":
        hashes.append(digest(fixed))
    argv = list(map(str, command(name, t1(subject), ref, fixed)))
    if receipt.exists():
        record = json.loads(receipt.read_text())
        if (record["returncode"] == 0 and record["inputs"] == hashes and
                record["argv"] == argv and ref.is_file() and record["output"] == digest(ref)):
            return
        raise ValueError(f"Use a clean output directory for changed case {case}")
    binary = shutil.which(argv[0])
    if not binary:
        raise FileNotFoundError(argv[0])
    stamp = Path(os.environ.get("FREESURFER_HOME", ".")) / "build-stamp.txt"
    record = dict(argv=argv, executable=digest(binary), inputs=hashes,
                  version=stamp.read_text().strip() if stamp.exists() else None,
                  host=platform.node(), function=name, subject=subject)
    with (case / "reference.log").open("w") as log:
        start = time.perf_counter()
        rc = subprocess.run(argv, cwd=case, stdout=log, stderr=subprocess.STDOUT).returncode
        record.update(seconds=time.perf_counter()-start, returncode=rc)
    if rc == 0 and ref.is_file():
        record["output"] = digest(ref)
        receipt.write_text(json.dumps(record, indent=2))
    else:
        (case / "error.json").write_text(json.dumps(record, indent=2))
    print(subject, name, rc, round(record["seconds"], 2), flush=True)
    return "output" in record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--function", choices=NAMES, nargs="+", default=NAMES)
    parser.add_argument("--subject", nargs="+", default=[f"sub-{i:02}" for i in range(1, 11)])
    args = parser.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                      TF_NUM_INTEROP_THREADS="1", TF_NUM_INTRAOP_THREADS="4", OPENBLAS_NUM_THREADS="1")
    with ThreadPoolExecutor(args.jobs) as pool:
        tasks = [pool.submit(acquire, args.data.resolve(), args.out.resolve(), sub, name)
                 for name in args.function for sub in args.subject]
        results = [task.result() for task in tasks]
    raise SystemExit(int(False in results))
