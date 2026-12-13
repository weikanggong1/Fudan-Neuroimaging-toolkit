"""按官方四条 CPU 回执生成用于本次子区评估的可移植目录。"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def prepare(official, subject, dest):
    report = json.loads((official / "official_report.json").read_text())
    if (report["case_id"] != subject or report["state"] != "completed"
            or report["reference_from_previous_subject_or_timing"]):
        raise ValueError("缺少独立完整的原版记录")
    root = dest / subject
    root.mkdir(parents=True, exist_ok=False)
    binding = dict(subject=subject, t1=report["input"]["sha256"],
                   pipeline_s=report["complete_pipeline_wall_seconds"], commands={})
    for name in ("reconall", "official_brainstem", "official_thalamus", "official_hippo_amygdala"):
        record = report["components"][name]
        if (record["case_id"] != subject or record["exit_code"] != 0 or not record["cpu_only"]
                or record["threads"] != 4 or record["input_sha256"] != binding["t1"]):
            raise ValueError(f"原版回执异常 {name}")
        if name == "reconall":
            relative = Path("mri")
            source = official / "subjects" / subject / relative
            outputs = [record["outputs"][f"{label}.mgz"] for label in ("norm", "aseg", "wmparc")]
        else:
            relative = Path("subregions") / name.removeprefix("official_").replace("_", "-")
            source = official / relative
            outputs = record["output_files"]
        files = {}
        (root / relative).mkdir(parents=True)
        for entry in outputs:
            filename = Path(entry["path"]).name
            path = root / relative / filename
            shutil.copyfile(source / filename, path)
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if path.stat().st_size != entry["bytes"] or actual != entry["sha256"]:
                raise ValueError(f"原版产物内容变化 {filename}")
            files[(relative / filename).as_posix()] = actual
        binding["commands"][name] = dict(seconds=record["process_wall_seconds"], exit_code=record["exit_code"],
                                          input_sha256=record["input_sha256"], files=files)
    (root / "binding.json").write_text(json.dumps(binding, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--subjects", type=Path, required=True)
    parser.add_argument("--case", required=True, choices=[f"sub-{i:02d}" for i in range(1, 11)])
    args = parser.parse_args()
    prepare(args.cases / args.case / "official", args.case, args.subjects)
