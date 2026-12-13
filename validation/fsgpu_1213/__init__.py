"""Independent validation of the six FreeSurfer GPU reference commands."""

import hashlib
import json
import math
import re
from pathlib import Path


# The scalar inputs and affine target match validation.standard.anatomy.
JOBS = {
    "FNIT_SynthStrip": ("mri_synthstrip", "torch", ("synthstrip.1.pt",)),
    "FNIT_WMHSynthSeg": ("mri_WMHsynthseg", "torch", ("WMH-SynthSeg_v10_231110.pth",)),
    "FNIT_SynthSeg": ("mri_synthseg", "tensorflow", ("synthseg_2.0.h5",)),
    "FNIT_SynthSegPlus": (
        "mri_synthseg", "tensorflow", ("synthseg_2.0.h5", "synthseg_parc_2.0.h5"),
    ),
    "FNIT_SynthSR": ("mri_synthsr", "tensorflow", ("synthsr_v20_230130.h5",)),
    "FNIT_SynthMorph": ("mri_synthmorph", "tensorflow", ("synthmorph.affine.2.h5",)),
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def command(name, t1, fixed=None):
    """Return the actual CLI arguments. The process runs inside its case directory."""
    exe = JOBS[name][0]
    dest = "native.nii.gz"
    if name == "FNIT_SynthStrip":
        return [exe, "-i", str(t1), "-m", dest, "-g"]
    if name == "FNIT_SynthMorph":
        if fixed is None:
            raise ValueError("SynthMorph needs a fixed T1 image")
        return [exe, "register", "-g", "-m", "affine", "-o", dest, str(t1), str(fixed)]
    args = [exe, "--i", str(t1), "--o", dest, "--threads", "4"]
    if name == "FNIT_WMHSynthSeg":
        args += ["--device", "cuda"]
    if name == "FNIT_SynthSegPlus":
        args += ["--parc"]
    return args


def validate_receipt(receipt, name, subject, base):
    """Reject CPU fallbacks, mismatched command identities and unverified outputs."""
    base = Path(base)
    if name not in JOBS or not re.fullmatch(r"sub-(?:0[1-9]|10)", subject):
        raise ValueError("Unknown FreeSurfer task or standard subject")
    exe, framework, models = JOBS[name]
    try:
        proof = receipt["proof"]
        limit = receipt.get("reference_limit_bytes", 20_000_000_000)
        if limit != 20_000_000_000:
            free = receipt["free_mib_samples"]
            if (name != "FNIT_WMHSynthSeg" or limit != 48 * 2**30
                    or proof.get("reference_limit_bytes") != limit
                    or proof.get("tf32") is not False or proof.get("conv_dtype") != "float32"
                    or not 0 < proof["allocated"] <= proof["reserved"] <= limit
                    or receipt["gpu_uuid_samples"] != [receipt["gpu_uuid"]] * 2
                    or receipt["no_active_compute"] is not True
                    or len(receipt["utilization_samples"]) != 2
                    or not all(type(x) is int and 0 <= x < 24 for x in receipt["utilization_samples"])
                    or len(free) != 2 or not all(type(x) is int and x >= 81920 for x in free)):
                raise ValueError("Invalid extended WMH reference budget")
        uuid = receipt["gpu_uuid"]
        inputs = receipt["inputs"]
        argv = receipt["argv"]
        launch = receipt["cmd"]
        files = receipt["models"]
        t1 = argv[-2] if name == "FNIT_SynthMorph" else argv[2]
        target = argv[-1] if name == "FNIT_SynthMorph" else None
        script = "inference.py" if name == "FNIT_WMHSynthSeg" else exe
        signature = (
            receipt["executable"], receipt["script"], receipt["wrapper"],
            receipt["log"], receipt["output"], *inputs, *files.values(),
        )
        valid = (
            receipt["subject"] == subject
            and receipt["function"] == name
            and receipt["reference_device"] == "cuda"
            and receipt["reference_gpu"] == proof["gpu"] == "NVIDIA H200"
            and proof["framework"] == framework
            and proof["visible"] == uuid
            and re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", uuid)
            and type(proof["conv3d"]) is int and proof["conv3d"] > 0
            and 0 < proof["allocated"] <= limit
            and 0 < proof.get("reserved", proof["allocated"]) <= limit
            and isinstance(proof["tf32"], bool) and proof["version"]
            and receipt["returncode"] == 0
            and math.isfinite(receipt["seconds"]) and receipt["seconds"] > 0
            and receipt["host"] and "8.2.0" in receipt["version"]
            and argv == command(name, t1, target)
            and Path(t1).name == f"{subject}_ses-test_T1w.nii.gz"
            and (not target or Path(target).name == (
                ("sub-02" if subject == "sub-01" else "sub-01") + "_ses-test_T1w.nii.gz"
            ))
            and Path(launch[2]).name == script
            and launch[3] == framework and launch[4:] == argv[1:]
            and len(inputs) == (2 if name == "FNIT_SynthMorph" else 1)
            and set(files) == set(models)
            and all(re.fullmatch(r"[0-9a-f]{64}", h) for h in signature)
            and receipt["output"] == digest(base / "native.nii.gz")
            and receipt["log"] == digest(base / "reference.log")
            and json.loads((base / "execution.json").read_text()) == proof
        )
    except (OSError, KeyError, AttributeError, TypeError, IndexError, ValueError) as exc:
        raise ValueError("Incomplete FreeSurfer GPU receipt") from exc
    if not valid:
        raise ValueError("Invalid FreeSurfer CUDA receipt or execution evidence")
    return receipt
