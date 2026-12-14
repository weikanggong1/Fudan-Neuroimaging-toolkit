"""Run the published BWAS CLI, with a non-invasive timestamp at its last statistical write."""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import nibabel as nib
import numpy as np

CPU_SHA = "1b78a98efb04ae5c1b764b101ec434ed8c8277f815481ae0ca940ebd910323c2"
MAIN_SHA = "e0c45a25d9e702a0522d37a2f1c285f22a9bdc9e3efaa33dab29a3534d6e5af6"


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def prepare(data, root):
    with (data / "participants.tsv").open(encoding="utf-8-sig") as fp:
        rows = list(csv.DictReader(fp, delimiter="\t"))
    (mask,) = data.glob("*analysis_mask.nii.gz")
    grid = nib.load(mask)
    if (
        len(rows) != 32
        or len({r["participant_id"] for r in rows}) != 32
        or np.count_nonzero(grid.dataobj) != 512
    ):
        raise ValueError("Expected 32 distinct participants and the 512-voxel mask")
    design = np.array([[r["case"], r["age"], r["sex"]] for r in rows], dtype=np.float64)
    if (
        not np.isfinite(design).all()
        or np.linalg.matrix_rank(np.column_stack([design, np.ones(len(rows))])) != 4
    ):
        raise ValueError("Invalid design")
    inputs = root / "ordered"
    inputs.mkdir()
    hashes = [sha(data / "participants.tsv"), sha(mask)]
    for i, row in enumerate(rows):
        participant = row["participant_id"]
        if not participant.startswith("sub-") or Path(participant).name != participant:
            raise ValueError("Invalid participant ID")
        (bold,) = (data / participant).glob(
            "**/*_space-MNI152NLin6Asym_res-2_desc-clean_bold.nii.gz"
        )
        img = nib.load(bold)
        if img.shape[:3] != grid.shape or not np.allclose(
            img.affine, grid.affine, atol=1e-4, rtol=0
        ):
            raise ValueError("Grid mismatch")
        (inputs / f"{i:03d}.nii.gz").symlink_to(bold)
        hashes.append(sha(bold))
    np.save(root / "target.npy", design[:, 0])
    np.save(root / "cov.npy", design[:, 1:])
    return mask, hashlib.sha256("".join(hashes).encode()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--toolbox", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    root, data, tb = a.out.resolve(), a.data.resolve(), a.toolbox.resolve()
    if sha(tb / "BWAS_cpu.py") != CPU_SHA or sha(tb / "BWAS_main.py") != MAIN_SHA:
        raise ValueError("Unexpected upstream sources")
    os.umask(0o077)
    root.mkdir(parents=True, exist_ok=False)
    mask, binding = prepare(data, root)
    dest = root / "original"
    dest.mkdir()
    cmd = [
        sys.executable,
        "-B",
        str(tb / "BWAS_main.py"),
        "-toolbox_dir",
        str(tb),
        "-image_dir",
        str(root / "ordered"),
        "-output_dir",
        str(dest),
        "-mask_file",
        str(mask),
        "-target_file",
        str(root / "target.npy"),
        "-cov_file",
        str(root / "cov.npy"),
        "-CDT",
        "3",
        "-memory_limits",
        "1",
        "-ncore",
        "4",
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["BWAS_TIMING_DIR"] = str(root)
    env["PYTHONPATH"] = (
        str(Path(__file__).parent.resolve() / "ref_only")
        + os.pathsep
        + env.get("PYTHONPATH", "")
    )
    start = perf_counter()
    with (root / "original.log").open("w") as log:
        subprocess.run(
            cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=60
        )
    end = perf_counter()
    begin = float((root / "begin.txt").read_text())
    saved = float((root / "stat_end.txt").read_text())
    if not start < begin < saved < end:
        raise RuntimeError("Non-monotonic timestamps")
    d = dest / "glm_results000"
    for name in [
        "BWAS_result_CDT=3.0.mat",
        "BWAS_result_CDT=3.0.npz",
        "MA_CDT=3.0.nii.gz",
        "BWAS_FC_clusters_plot.pdf",
        "brain_gl_negative.cxls",
        "brain_gl_positive.cxls",
        *[f"MA_CDT=3.0_{axis}.jpg" for axis in "xyz"],
    ]:
        if (
            not (d / name).is_file()
            or (d / name).stat().st_size == 0
            and not name.endswith(".cxls")
        ):
            raise RuntimeError(f"Missing upstream output {name}")
    report = dict(
        cli_sha256=MAIN_SHA,
        source_sha256=CPU_SHA,
        binding=binding,
        template_sha256=sha(tb / "MNI152_T1_1mm_brain.nii.gz"),
        total_s=end - start,
        statistics_s=saved - begin,
        setup_s=begin - start,
        process_to_statistics_s=saved - start,
        post_statistics_s=end - saved,
        threads=4,
        cdt=3,
        subjects=32,
        mask_voxels=512,
        node=__import__("platform").node(),
    )
    (root / "reference.json").write_text(json.dumps(report, indent=2))
    print({k: v for k, v in report.items() if k.endswith("_s")})


if __name__ == "__main__":
    main()
