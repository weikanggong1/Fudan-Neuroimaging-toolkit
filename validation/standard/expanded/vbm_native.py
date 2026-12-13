"""Independent GPU SynthStrip and CPU FSL reference for raw-T1 VBM, without importing FNIT."""

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path


from validation.standard.gpu_reference import run_gpu


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for line in iter(lambda: f.read(2**20), b""):
            h.update(line)
    return h.hexdigest()


def run(case, data, template, refmask, fsl, fast, fsenv, out):
    dest = out / case
    dest.mkdir(parents=True, exist_ok=False)
    raw = data / case / "ses-test/anat" / f"{case}_ses-test_T1w.nii.gz"
    cfg = fsl / "etc/flirtsch/GM_2_MNI152GM_2mm.cnf"
    sources = {a.name: sha(a) for a in [raw, template, refmask, cfg]}
    if (
        sha(template) != "ab933db7455d7c4b88624d54f41a3065be4ba4289d00b9230daec0cdb1597a77"
        or sha(refmask) != "342d41e1c445d87a812ca288786a116306e96a5595a198e46ba7e7515d4f221c"
    ):
        raise ValueError("Unexpected reference geometry")
    params = dict(s.split("=", 1) for s in cfg.read_text().splitlines() if s.startswith("--"))
    params.pop("--ref", None)
    params.update({"--refmask": str(refmask), "--applyinmask": "1,1,1,1", "--minmet": "lm"})
    # Source the user's FreeSurfer setup in a separate shell. Keep its launch
    # environment out of the FSL subprocesses and the public receipts.
    fs_setup = subprocess.check_output(
        ["bash", "-c", 'source "$1" >/dev/null && printf "%s\\0%s" "$FREESURFER_HOME" "${FS_LICENSE:-}"',
         "fs", fsenv], text=True,
    )
    home, license_path = fs_setup.split("\0")
    if not home or not Path(home).is_absolute():
        raise ValueError("The FreeSurfer setup must provide an absolute FREESURFER_HOME")
    strip = Path(home) / "python/scripts/mri_synthstrip"
    weights = Path(home) / "models/synthstrip.1.pt"
    if sha(strip) != "bbc2ff8f8779862039401b05d5cd6039fb4f3583e0032a793ac9adb3f4521590":
        raise ValueError("Expected the FreeSurfer 8.2.0 SynthStrip script")
    if sha(weights) != "37417f802196186441aae3e7f385d94f8a98c64a88acaeaa2723af995c653e33":
        raise ValueError("Unexpected SynthStrip model weights")
    argv = [
        [
            strip, "-g", "-i", raw, "-o", "T1_brain.nii.gz", "-m", "brain_mask.nii.gz",
            "--model", weights,
        ],
        [fast, "-t", "1", "-n", "3", "-b", "-B", "-o", "T1_brain", "T1_brain.nii.gz"],
        [
            fsl / "bin/flirt",
            "-in",
            "T1_brain_pve_1.nii.gz",
            "-ref",
            template,
            "-dof",
            "12",
            "-cost",
            "corratio",
            "-omat",
            "aff.mat",
        ],
        [
            fsl / "bin/fnirt",
            "--in=T1_brain_pve_1.nii.gz",
            f"--ref={template}",
            "--aff=aff.mat",
            "--cout=coef.nii.gz",
            "--jout=T1_GM_JAC_nl.nii.gz",
            "--iout=T1_GM_to_template_GM.nii.gz",
            "--splineorder=3",
            "--interp=linear",
            "--logout=reg.log",
            *[k + "=" + v for k, v in params.items()],
        ],
        [
            fsl / "bin/fslmaths",
            "T1_GM_to_template_GM.nii.gz",
            "-mul",
            "T1_GM_JAC_nl.nii.gz",
            "T1_GM_to_template_GM_mod.nii.gz",
            "-odt",
            "float",
        ],
    ]
    exe = {
        p.name: sha(p)
        for p in [fast, *[fsl / "bin" / name for name in ["flirt", "fnirt", "fslmaths"]]]
    }
    exe["mri_synthstrip"] = sha(strip)
    exe["python"] = sha(os.environ["FNIT_FS_GPU_PYTHON"])
    gpu = {}
    timings = {}
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        FSLOUTPUTTYPE="NIFTI_GZ",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
    )
    for key, cmd in zip(("strip", "fast", "flirt", "fnirt", "modulate"), argv):
        with (dest / (key + ".log")).open("w") as log:
            e = env.copy()
            if key == "strip":
                e.update(FREESURFER_HOME=home)
                if license_path:
                    e["FS_LICENSE"] = license_path
                status = run_gpu(list(map(str, cmd)), dest, e, log, gpu)
                if status:
                    raise subprocess.CalledProcessError(status, cmd)
                timings[key] = gpu["seconds"]
                (dest / "strip.json").write_text(json.dumps(gpu, indent=2))
                print(case, key, timings[key], flush=True)
                continue
            if key == "fast":
                # FAST resolves internal paths via FSLDIR even without priors.
                # This binary can belong to a separate FSL install from FNIRT.
                e.update(FSLDIR=str(fast.parent.parent))
            else:
                e.update(
                    FSLDIR=str(fsl),
                    LD_LIBRARY_PATH=str(fsl / "lib"),
                    PATH=str(fsl / "bin") + ":" + e["PATH"],
                )
            if key == "fnirt":
                e["OMP_NUM_THREADS"] = "1"
            t = time.perf_counter()
            subprocess.run(
                cmd, env=e, cwd=dest, stdout=log, stderr=subprocess.STDOUT, timeout=3600, check=True
            )
            timings[key] = time.perf_counter() - t
        print(case, key, timings[key], flush=True)
    seconds = sum(timings.values())
    outputs = {p.name: sha(p) for p in dest.glob("*.nii.gz")}
    if len(outputs) != 14:
        raise ValueError(f"Expected 13 images and one coefficient field, got {list(outputs)}")
    record = dict(
        subject=case,
        inputs=sources,
        seconds=seconds,
        stages=timings,
        strip_gpu=gpu,
        reference="FreeSurfer SynthStrip CUDA + FSL CPU",
        weights=sha(weights),
        gpu_helper=sha(Path(__file__).resolve().parents[1] / "gpu_reference.py"),
        script=sha(__file__),
        executables=exe,
        outputs=outputs,
        commands=[list(map(str, x)) for x in argv],
        cpu=sorted(os.sched_getaffinity(0)),
    )
    tmp = dest / "reference.partial"
    tmp.write_text(json.dumps(record, indent=2))
    tmp.rename(dest / "reference.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("data", "template", "refmask", "fsl", "fast", "fsenv", "out"):
        parser.add_argument("--" + key, required=True, type=lambda x: Path(x).resolve())
    parser.add_argument(
        "--subject", nargs="+", required=True, choices=[f"sub-{i:02}" for i in range(1, 11)]
    )
    a = vars(parser.parse_args())
    subjects = a.pop("subject")
    if len(set(subjects)) != len(subjects):
        parser.error("duplicate subject")
    for name in ("FNIT_FS_GPU_PYTHON", "FNIT_FS_GPU_PATH", "FNIT_GPU_INDEX"):
        if not os.environ.get(name):
            parser.error("Set " + name + " in the independent reference environment")
    for case in subjects:
        run(case, **a)
