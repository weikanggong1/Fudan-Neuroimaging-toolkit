"""Independent CPU reference for raw-T1 VBM, without importing FNIT."""

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path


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
    argv = [
        [
            "bash",
            "-c",
            'source "$1" && exec mri_synthstrip -i "$2" -o T1_brain.nii.gz -m brain_mask.nii.gz',
            "strip",
            fsenv,
            raw,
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
    strip = subprocess.check_output(
        ["bash", "-c", 'source "$1" && command -v mri_synthstrip', "fs", fsenv], text=True
    ).strip()
    exe["mri_synthstrip"] = sha(strip)
    timings = {}
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        FSLOUTPUTTYPE="NIFTI_GZ",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
    )
    start = time.perf_counter()
    for key, cmd in zip(("strip", "fast", "flirt", "fnirt", "modulate"), argv):
        with (dest / (key + ".log")).open("w") as log:
            e = env.copy()
            if key not in ("strip", "fast"):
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
    seconds = time.perf_counter() - start
    outputs = {p.name: sha(p) for p in dest.glob("*.nii.gz")}
    if len(outputs) != 14:
        raise ValueError(f"Expected 13 images and one coefficient field, got {list(outputs)}")
    record = dict(
        subject=case,
        inputs=sources,
        seconds=seconds,
        stages=timings,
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
    for case in a.pop("subject"):
        run(case, **a)
