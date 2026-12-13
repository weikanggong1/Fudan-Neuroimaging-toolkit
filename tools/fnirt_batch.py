#!/usr/bin/env python3
r"""在同一个进程中按清单顺序调用 FNIT_fnirt，首例直接计时，无预热。

    python tools/fnirt_batch.py --manifest cases.json --output-dir results --device cuda:0

--manifest 是 UTF-8 JSON 数组，文件路径相对于清单所在目录，也可用绝对路径。

    [
      {"name": "sub-01", "input": "a.nii.gz", "reference": "b.nii.gz"},
      {"name": "sub-02", "input": "c.nii", "reference": "mni.nii", "config": "t1",
       "affine": "c_to_mni.mat", "refmask": "mni_mask.nii"}
    ]

name 是唯一的子目录名。input 和 reference 是已准备的三维 NIfTI 图像。
affine 是从输入到参考的 FLIRT scaled-mm 矩阵，省略时使用单位矩阵。
config 可选 default（默认）、gm、t1 或 tbss。gm 和 t1 必须提供参考网格上的
二值 refmask。--device 默认 cuda:0，也可用 cpu。

--output-dir 必须是新目录。每例写入样条系数 coef.nii、配准图 out.nii、
不含仿射的 Jacobian 行列式 jac.nii 和 summary.json。根目录 summary.json
逐例记录包含影像读写的耗时，GPU 在每次调用前后同步。batch_seconds 从清单
校验完成后开始，不含解释器启动、模块导入和进程退出。失败时记录错误并停止。
"""

import argparse
import json
from pathlib import Path
import re
import time

import torch

from fnit import FNIT_fnirt


def read_cases(manifest):
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("清单必须是非空 JSON 数组")
    seen = set()
    cases = []
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict) or set(row) - {"name", "input", "reference", "affine", "refmask", "config"}:
            raise ValueError(f"第 {index} 项不是对象或包含未知参数")
        name = row.get("name")
        if (not isinstance(name, str) or not re.fullmatch(r"[\w-][\w.-]*", name)
                or name.endswith(".") or name.casefold() in seen | {"summary.json"}
                or re.fullmatch(r"con|prn|aux|nul|com[1-9]|lpt[1-9]", name.split(".")[0], re.I)):
            raise ValueError(f"第 {index} 项名称不安全或重复 {name!r}")
        seen.add(name.casefold())
        config = row.get("config", "default")
        if config not in ("default", "gm", "t1", "tbss"):
            raise ValueError(f"{name} 的 config 无效")
        inputs = {}
        for key in ("input", "reference", "affine", "refmask"):
            value = row.get(key)
            if value is None and (key == "affine" or key == "refmask" and config not in ("gm", "t1")):
                continue
            if not isinstance(value, str) or not value or not (manifest.parent/value).is_file():
                raise ValueError(f"{name} 缺少有效的 {key} 文件")
            inputs[key] = (manifest.parent/value).resolve()
        cases.append((name, config, inputs))
    return cases


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        parser.error("--device 需要 cpu 或 cuda 设备")
    cases = read_cases(args.manifest)
    root = args.output_dir
    started = time.perf_counter()
    root.mkdir(parents=True, exist_ok=False)
    report = {"device": str(device), "cases": [], "sum_case_seconds": 0.}
    for name, config, inputs in cases:
        folder = root/name
        folder.mkdir()
        record = {"name": name, "config": config, "ok": False}
        begin = None
        try:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            begin = time.perf_counter()
            FNIT_fnirt(**inputs, config=config, device=device, cout=folder/"coef.nii",
                       iout=folder/"out.nii", jout=folder/"jac.nii", overwrite=False)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            record["ok"] = True
        except Exception as exc:
            record["error"] = repr(exc)
            raise
        finally:
            if begin is not None:
                record["seconds"] = time.perf_counter() - begin
                report["sum_case_seconds"] += record["seconds"]
            report["cases"].append(record)
            line = json.dumps(record, ensure_ascii=False)
            (folder/"summary.json").write_text(line+"\n", encoding="utf-8")
            report["batch_seconds"] = time.perf_counter() - started
            (root/"summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
            print(line, flush=True)


if __name__ == "__main__":
    main()
