"""复核两种子区分割的证据，逐人计算原生网格与高分辨率网格指标。"""

import argparse
import json
import math
import platform
import statistics
import subprocess
from pathlib import Path

import nibabel as nib
import numpy as np

from validation.subregions.reproducibility_20261002 import analyze_repeatability as analysis

COHORT = Path(analysis.__file__).resolve().parents[1] / "ten_public_t1_20261002/cohort_manifest.json"
STRUCTURES = {
    "brainstem": ("brainstem", "brainstemSsLabels", ["brainstemSsLabels.volumes.txt"]),
    "thalamus": ("thalamus", "ThalamicNuclei", ["ThalamicNuclei.volumes.txt"]),
    "hippo-amygdala-left": ("hippo-amygdala", "lh.hippoAmygLabels",
                             ["lh.hippoSfVolumes.txt", "lh.amygNucVolumes.txt"]),
    "hippo-amygdala-right": ("hippo-amygdala", "rh.hippoAmygLabels",
                              ["rh.hippoSfVolumes.txt", "rh.amygNucVolumes.txt"]),
}
digest = analysis.sha256


def require(value, detail):
    if not value:
        raise ValueError(detail)


def read(path):
    return json.loads(path.read_text())


def verify_hashes(root, hashes):
    require(bool(hashes), "空文件列表")
    for name, expected in hashes.items():
        path = (root / name).resolve(strict=True)
        require(path.is_relative_to(root.resolve()) and path.is_file() and digest(path) == expected,
                f"文件位置或哈希不一致 {name}")


def check_clock(seconds):
    require(math.isfinite(seconds) and seconds > 0, "无效时间")
    return seconds


def archive_binding(subject, identity, hashes):
    """历史全链只用于原始 T1 精度，禁止混入同机加速比。"""
    record = read(subject / "binding.json")
    require(record["subject"] == identity["id"] and record["t1"] == identity["raw_t1"]["sha256"],
            "历史参考 T1 不匹配")
    jobs = record["commands"]
    require(set(jobs) == {"reconall", "official_brainstem", "official_thalamus", "official_hippo_amygdala"},
            "缺少原版全流程记录")
    for job in jobs.values():
        require(job["input_sha256"] == record["t1"] and job["exit_code"] == 0, "原版命令失败或输入不符")
        check_clock(job["seconds"])
        verify_hashes(subject, job["files"])
    files = jobs["reconall"]["files"]
    for key, stem in (("t1", "norm"), ("coarse_segmentation", "aseg"), ("wmparc", "wmparc")):
        require(files[f"mri/{stem}.mgz"] == hashes[key], "原版前处理哈希不符")
    return record


def local_reference(root, case, hashes):
    timing = read(root / "native.json")
    require(timing["case"] == case and timing["host"] == platform.node() and "8.2.0" in timing["version"],
            "同机原版主机或版本不符")
    require(timing["input_sha256"] == hashes and timing["threads"] == 4, "原版输入或线程不符")
    jobs = timing["jobs"]
    require(set(jobs) == {v[0] for v in STRUCTURES.values()}, "缺少原版子命令")
    for name, job in jobs.items():
        cmd = job["command"]
        require(job["returncode"] == 0 and Path(cmd[0]).name == "segment_subregions"
                and cmd[1:4] == [name, "--cross", case] and cmd[-2:] == ["--threads", "4"],
                "原版命令或返回码不符")
        verify_hashes(root / name, job["output_sha256"])
    require(timing["seconds"] == sum(check_clock(j["seconds"]) for j in jobs.values()), "原版总计时错误")
    return timing


def candidate(root, case, mode, hashes, catalog, atlas):
    timing = read(root / "candidate.json")
    gpu_list = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader"], text=True)
    uuids = {u.strip().removeprefix("GPU-").lower() for u in gpu_list.splitlines()}
    require(timing["gpu"] == "NVIDIA H200" and timing["host"] == platform.node()
            and timing["uuid"].removeprefix("GPU-").lower() in uuids and timing["tf32"], "未确认同机 GPU")
    require(timing["case"] == case and timing["mode"] == mode and timing["input_sha256"] == hashes
            and timing["threads"] == 4, "候选输入或线程不符")
    check_clock(timing["seconds"])
    verify_hashes(root, timing["output_sha256"])
    verify_hashes(atlas, timing["atlas_sha256"])
    report = read(root / "report.json")
    require(report["labels"] == catalog and set(report["structures"]) == set(STRUCTURES)
            and set(report["volumes"]) == set(catalog), "候选并非四结构完整输出")
    require(set(report["fit_min_jacobians"]) == set(STRUCTURES)
            and all(x is not None and math.isfinite(x) and x > 0 for x in report["fit_min_jacobians"].values()),
            "拟合网格的最小雅可比行列式无效")
    prep = report["initialization"]["shared_preprocessing"]
    require(prep["model_calls"] == {"SynthSeg": 0, "SynthSegPlus": int(mode == "raw")}
            and prep["wmparc_source"] == ("proxy" if mode == "raw" else "provided"),
            "粗分割或白质分区来源不符")
    return timing, report


def summarize_metrics(rows):
    valid = [r for r in rows if r["dice"] is not None]
    require(bool(valid), "所有标签均为空")
    passed = sum(r["dice"] >= 0.95 and r["hard_volume_relative_difference"] <= .05 for r in valid)
    soft = [r["soft_volume_relative_difference"] for r in rows if r["soft_volume_relative_difference"] is not None]
    return dict(total=len(rows), evaluated=len(valid), both_empty=len(rows) - len(valid),
                passed=passed, failed=len(valid) - passed,
                mean_dice=statistics.mean(r["dice"] for r in valid),
                weighted_dice=2 * sum(r["intersection_voxels"] for r in valid) /
                              sum(r["first_voxels"] + r["second_voxels"] for r in valid),
                median_hard_relative=statistics.median(r["hard_volume_relative_difference"] for r in valid),
                soft_n=len(soft), median_soft_relative=statistics.median(soft) if soft else None)


def evaluate_grid(case, resolution, grid_source, reference, root, report, catalog):
    rows = []
    for region, (directory, stem, files) in STRUCTURES.items():
        atlas_ids = sorted(int(key) for key, value in catalog.items() if value["source"] == region)
        names = {str(key): catalog[str(key)]["name"] for key in atlas_ids}
        native = resolution == "native"
        official = reference / directory / (stem + (".FSvoxelSpace.mgz" if native else ".mgz"))
        image = root / ("subregions_native.nii.gz" if native else f"highres/{region}.nii.gz")
        require(not image.samefile(official), "参考和候选指向同一个文件")
        values = np.asarray(nib.load(official).dataobj)
        require(np.isfinite(values).all() and (values >= 0).all(), "原版标签无效")
        if region.endswith("right"):
            require(not np.isin(values, atlas_ids).any(), "官方右侧标签已偏移")
        if native:
            a, b = nib.load(grid_source), nib.load(image)
            require(a.shape == b.shape and np.allclose(a.affine, b.affine, rtol=0, atol=1e-4),
                    "候选偏离输入网格")
        group = dict(id=f"{case}_{region}_{resolution}", family=region, space=resolution,
                     label_ids=atlas_ids, label_names=names,
                     grid={"like": str(grid_source)} if native else {"union_like": str(official)},
                     official=[dict(id="original", labels=str(official),
                                    label_offset=10000 if region.endswith("right") else 0,
                                    soft_volumes_files=[str(reference / directory / name) for name in files])],
                     fnit=[dict(id="candidate", labels=str(image),
                                soft_volumes_mm3={s: report["volumes"][s]["soft_volume_mm3"] for s in names})])
        pair, = analysis.audit_group(group, root)["pairs"]
        rows.extend(pair["regions"])
    require(len(rows) == 110 and {str(r["label"]) for r in rows} == set(catalog), "标签集不完整")
    return dict(summary=summarize_metrics(rows), rows=rows)

def score(args):
    frozen = read(COHORT)
    identity, = [s for s in frozen["cases"] if s["id"] == args.case]
    catalog = frozen["canonical_label_metadata"]
    require(len(catalog) == 110, "基线标签数量错误")
    t1 = args.data / args.case / "ses-test" / "anat" / f"{args.case}_ses-test_T1w.nii.gz"
    t1_hash = digest(t1)
    require(t1_hash == identity["raw_t1"]["sha256"], "与固定标准受试者输入不匹配")
    subject = args.subjects / args.case
    hashes = {key: digest(subject / "mri" / (stem + ".mgz")) for key, stem in
              (("t1", "norm"), ("coarse_segmentation", "aseg"), ("wmparc", "wmparc"))}
    binding = archive_binding(subject, identity, hashes)
    raw = args.mode == "raw"
    folder = args.gpu / args.mode / args.case
    gpu, report = candidate(folder, args.case, args.mode, {"t1": t1_hash} if raw else hashes,
                            catalog, args.atlas)
    reference = subject / "subregions" if raw else args.native / args.case
    cpu = binding if raw else local_reference(reference, args.case, hashes)
    job_times = {k: v["seconds"] for k, v in cpu["commands" if raw else "jobs"].items()}
    init = report["initialization"]
    row = dict(case=int(args.case[4:]), mode=args.mode, development_seen=identity["development_seen"],
               same_host=not raw, gpu_s=gpu["seconds"],
               cpu_s=cpu["pipeline_s"] if raw else cpu["seconds"], cpu_steps=job_times,
               speedup=None if raw else cpu["seconds"] / gpu["seconds"],
               gpu_steps=gpu["steps"], preprocessing_s=init["shared_preprocessing"]["seconds"],
               gpu_reserved_max_bytes=gpu["max_reserved_bytes"],
               candidate_sha256=digest(folder / "candidate.json"),
               reference_sha256=digest(subject / "binding.json" if raw else reference / "native.json"),
               inputs=gpu["input_sha256"], t1_sha256=t1_hash,
               cohort_sha256=digest(COHORT), score_sha256=digest(Path(__file__)))
    row["structure_seconds"] = {name: init[name]["timing_seconds"]["total"] if name == "brainstem"
                                else init[name]["seconds"] for name in STRUCTURES}
    row["allocated_peak_gib"] = max(value["peak_gpu_gib"] for value in init.values()
                                    if isinstance(value, dict) and "peak_gpu_gib" in value)
    for resolution in ("native", "hr"):
        row[resolution] = evaluate_grid(args.case, resolution, t1 if raw else subject / "mri/norm.mgz",
                                        reference, folder, report, catalog)
        print(resolution, row[resolution]["summary"], flush=True)
    return row


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--case", required=True, choices=[f"sub-{i:02d}" for i in range(1, 11)])
    cli.add_argument("--mode", required=True, choices=["stage", "raw"])
    for key in ("data", "subjects", "gpu", "native", "atlas", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    options = cli.parse_args()
    target = options.out / options.mode / (options.case + ".json")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(target)
    result = score(options)
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temporary.replace(target)
