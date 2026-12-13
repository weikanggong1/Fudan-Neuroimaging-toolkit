"""一次准备、评估或重算四结构分割的同机配对结果。"""

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from contextlib import nullcontext

from .aggregate import cohort
from .bind import prepare
from .score import COHORT, digest, read, require


def atlas_source(source, weights, dest, mode):
    from fnit._release_assets import release_asset_metadata
    from fnit.gems.setup import prepare_subregion_atlases
    from fnit.recon_all.assets import ASSET_FILES
    from fnit.weights import verify_file
    records = {}
    for family in ("BrainstemSS", "HippoSF", "ThalamicNuclei"):
        for file in ("AtlasMesh.gz", "AtlasDump.mgz", "compressionLookupTable.txt"):
            key = f"average/{family}/atlas/{file}"
            size, sha = ASSET_FILES[key][:2]
            require(release_asset_metadata(sha, size) and verify_file(source / key, size, sha),
                    f"图谱校验失败 {key}")
            records[key] = dict(size=size, sha256=sha)
    if mode == "raw":
        require(weights is not None, "原始 T1 模式需要已校验的 SynthSeg 权重")
        table = COHORT.parents[2] / "standard/weights.txt"
        for row in table.read_text().splitlines():
            key, size, sha = row.split()
            if key.startswith("synthseg"):
                require(release_asset_metadata(sha, int(size)) and verify_file(weights / key, int(size), sha),
                        f"模型校验失败 {key}")
                records[key] = dict(size=int(size), sha256=sha)
        require(len(records) == 14, "缺少固定版本的模型文件")
    (dest / "assets.json").write_text(json.dumps(records, indent=2) + "\n")
    return prepare_subregion_atlases(dest / "atlas", asset_dir=source, device="cpu")


def run(args):
    plan = read(COHORT)
    names = {item["id"]: item for item in plan["cases"]}
    ids = args.subject or list(names)
    require(len(ids) == len(set(ids)), "被试重复")
    dest = args.out.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    subjects = args.subjects or dest / "subjects"
    native = args.native or dest / "native"
    gpu = args.gpu or dest / "gpu"
    scores = dest / "scores"
    atlas = atlas_source(args.atlas_source, args.weights, dest, args.mode)
    for case in ids:
        t1 = args.data / case / "ses-test" / "anat" / f"{case}_ses-test_T1w.nii.gz"
        require(digest(t1) == names[case]["raw_t1"]["sha256"], "固定原始 T1 校验失败")
        if args.cases:
            prepare(args.cases / case / "official", case, subjects)
        receipt = read(subjects / case / "binding.json")
        require(receipt["subject"] == case and receipt["t1"] == digest(t1), "重建与原始 T1 不符")
        for stem in ("norm", "aseg", "wmparc"):
            key = f"mri/{stem}.mgz"
            require(receipt["commands"]["reconall"]["files"][key] == digest(subjects / case / key),
                    "重建输入变化")
    if args.prepare_only:
        return
    base = [sys.executable, "-m"]
    for case in ids:
        if args.mode == "stage" and not args.native:
            subprocess.run(base + [__package__ + ".native", "--case", case, "--subjects", subjects,
                                   "--out", native], check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        if not args.gpu:
            clean = {k: v for k, v in os.environ.items() if k not in
                     ("SUBJECTS_DIR", "FS_LICENSE", "FREESURFER_HOME", "FREESURFER", "FSLDIR")}
            with (args.gpu_lock.open("a") if args.gpu_lock else nullcontext()) as lock:
                if lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                subprocess.run(base + [__package__ + ".candidate", "--case", case, "--mode", args.mode,
                                       "--subjects", subjects, "--data", args.data, "--atlas", atlas,
                                       "--weights", args.weights or atlas, "--out", gpu], check=True, env=clean)
        subprocess.run(base + [__package__ + ".score", "--case", case, "--mode", args.mode,
                               "--subjects", subjects, "--data", args.data, "--native", native,
                               "--gpu", gpu, "--atlas", atlas, "--out", scores], check=True)
    result = cohort(scores, args.mode, len(ids) < len(names))
    (dest / "results.json").write_text(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
    if args.mode == "stage":
        from .plot import render
        render(subjects, gpu, native, scores, ids[0], dest / "brain.png")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode", choices=["stage", "raw"], default="stage")
    cli.add_argument("--subject", nargs="+", choices=[f"sub-{i:02d}" for i in range(1, 11)])
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--subjects", type=Path, help="已整理的逐人重建输入和原版回执")
    group.add_argument("--cases", type=Path, help="既有 ten_public_t1 评估的 cases 目录")
    for key in ("data", "atlas-source", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--weights", type=Path)
    cli.add_argument("--gpu-lock", type=Path)
    cli.add_argument("--native", type=Path, help="复用同机独立原版子区分割结果")
    cli.add_argument("--gpu", type=Path, help="复用同机 FNIT 文件和时间")
    cli.add_argument("--prepare-only", action="store_true")
    run(cli.parse_args())
