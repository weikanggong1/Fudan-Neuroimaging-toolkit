"""Validate frozen T1w and parcellation bindings, then run anatomy pairs."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from validation.standard.anatomy import digest
from validation.standard.prepare_data import SUBJECTS, verify_subject


def preflight(root, subjects_dir, manifest, cases):
    if len(cases) != len(set(cases)):
        raise ValueError("Repeated subject")
    checked = {}
    for case in cases:
        verify_subject(root, case)
        entry = manifest[case]
        raw = root / case / "ses-test/anat" / (case + "_ses-test_T1w.nii.gz")
        if entry["subject"] != case or entry["t1"] != digest(raw):
            raise ValueError(f"Source mismatch for {case}")
        key = "mri/aparc+aseg.mgz"
        seg = subjects_dir / case / key
        ref = entry["files"][key]
        if seg.stat().st_size != ref["fs_bytes"] or digest(seg) != ref["fs_sha256"]:
            raise ValueError(f"Parcellation mismatch for {case}")
        checked[case] = raw.resolve()
    return checked


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "subjects", "out", "mrtrix", "lut"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--python", type=Path, default=Path(sys.executable),
                   help="Compatible Python interpreter for the official 5ttgen command")
    p.add_argument("--manifest", type=Path, default=Path(__file__).with_name("bindings.json"))
    p.add_argument("--subject", choices=SUBJECTS, nargs="+", default=SUBJECTS)
    p.add_argument("--check-only", action="store_true", help="Only validate inputs and installations")
    a = p.parse_args()
    manifest = json.loads(a.manifest.read_text())
    checked = preflight(a.data, a.subjects, manifest, a.subject)
    for binary in ("5ttgen", "5tt2gmwmi", "labelconvert"):
        executable = a.mrtrix / "bin" / binary
        command = [a.python, executable] if binary == "5ttgen" else [executable]
        subprocess.run([*command, "-version"], stdout=subprocess.DEVNULL, check=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
    for path in (a.lut, a.mrtrix / "share/mrtrix3/labelconvert/fs_default.txt",
                 a.mrtrix / "share/mrtrix3/_5ttgen/FreeSurfer2ACT_sgm_amyg_hipp.txt"):
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(path)
    if a.check_only:
        print("Verified", len(checked), "subjects and reference prerequisites")
        return
    a.out.mkdir(parents=True, exist_ok=False)
    store = a.out / "inputs"
    store.mkdir()
    for case, source in checked.items():
        (store / source.name).symlink_to(source)
        (store / (case + "-binding.json")).write_text(json.dumps(manifest[case]))
    common = ["--data", a.data, "--subjects", a.subjects, "--bindings", store,
              "--download", store, "--subject", *a.subject]
    env = dict(os.environ, MKL_NUM_THREADS="2", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    base = [sys.executable, "-m", "validation.connectome_1213.anatomy"]
    cpu, gpu = a.out / "cpu", a.out / "gpu"
    subprocess.run([*base, "cpu", *common, "--mrtrix", a.mrtrix, "--python", a.python,
                    "--lut", a.lut, "--out", cpu], env=dict(env, CUDA_VISIBLE_DEVICES=""), check=True)
    subprocess.run([*base, "gpu", *common, "--out", gpu], env=env, check=True)
    subprocess.run([sys.executable, "-m", "validation.connectome_1213.score", *common,
                    "--cpu", cpu, "--gpu", gpu, "--out", a.out / "anatomy.json"],
                   env=dict(env, CUDA_VISIBLE_DEVICES=""), check=True)


if __name__ == "__main__":
    main()
