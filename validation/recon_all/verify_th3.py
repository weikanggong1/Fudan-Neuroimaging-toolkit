"""核验十例真实表面的四套分区 GrayVol。只读已有输入，输出汇总 JSON。"""
from pathlib import Path
from statistics import median
from time import perf_counter
import argparse
import hashlib
import json
import math

import numpy as np
import torch

from fnit.recon_all.surface_roi_gpu import roi_th3_gray_volume
from fnit.recon_all.surface_stats_cache import SurfaceStatsCache


ATLASES = ("aparc", "aparc.DKTatlas", "aparc.a2009s", "BA_exvivo")
SIDES = ("lh", "rh")


def sha(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
        return digest.hexdigest()


def check_inputs(native, reference):
    for side in SIDES:
        names = ["surf/" + side + "." + k for k in ("white", "pial", "area", "thickness", "volume")]
        names += [f"label/{side}.cortex.label"] + [f"label/{side}.{k}.annot" for k in ATLASES]
        for name in names:
            if sha(native / name) != sha(reference / name):
                raise ValueError("两个流程使用的网格或顶点文件不同")
    if sha(native / "mri/wm.mgz") != sha(reference / "mri/wm.mgz"):
        raise ValueError("两个流程使用的白质体积不同")


def tables(folder, reference=False):
    rows = {}
    for side in SIDES:
        for atlas in ATLASES:
            source = folder / "stats" / f"{side}.{atlas}.stats"
            columns = None
            th3 = False
            for line in source.read_text().splitlines():
                if line.startswith("# cmdline "):
                    th3 = "-th3" in line.split()
                elif line.startswith("# ColHeaders "):
                    columns = line.split()[2:]
                elif line.strip() and not line.startswith("#") and columns:
                    row = dict(zip(columns, line.split(), strict=True))
                    key = side, atlas, row["StructName"]
                    if key in rows:
                        raise ValueError("重复分区")
                    rows[key] = float(row["GrayVol"])
            if reference and not th3:
                raise ValueError("缺少 -th3 参考选项")
    if len(rows) != 306:
        raise ValueError("十例核查采用的四套双侧分区应有 306 行")
    return rows


def seconds(folder):
    elapsed = 0.
    for side in SIDES:
        for atlas in ATLASES:
            path = folder / f"{side}.{atlas}.time.json"
            if not path.is_file():
                return None
            data = json.loads(path.read_text())
            value = float(data["seconds"])
            if data["status"] != 0 or not math.isfinite(value) or value <= 0:
                raise ValueError("参考调用失败或耗时无效")
            elapsed += value
    return elapsed


def volumes(folder, device, th3):
    rows = {}
    with SurfaceStatsCache(device=device) as cache:
        for h in SIDES:
            surf = folder / "surf"
            cortex = folder / "label" / f"{h}.cortex.label"
            if not th3:
                old = cache.no_th3_volume(surf / f"{h}.white", surf / f"{h}.pial", surf / f"{h}.thickness")
                mask = cache.cortex(cortex, len(old))
            for atlas in ATLASES:
                annotation = folder / "label" / f"{h}.{atlas}.annot"
                if th3:
                    data = roi_th3_gray_volume(surf / f"{h}.volume", annotation, cortex,
                                               device=device, cache=cache)
                else:
                    ids, _, names = cache.annotation(annotation)
                    valid = (ids >= 0) & mask
                    index = torch.as_tensor(ids[valid].astype(np.int64), device=device)
                    values = old[torch.as_tensor(valid, device=device)]
                    region = old.new_zeros(len(names)).index_add_(0, index, values).cpu().tolist()
                    count = np.bincount(ids[valid], minlength=len(names))
                    data = {n.decode(): region[i] for i, n in enumerate(names)
                            if count[i] and n.decode().lower() not in {"unknown", "corpuscallosum", "medial_wall"}}
                for region, value in data.items():
                    rows[h, atlas, region] = round(value)
    return rows


def score(delta):
    d = np.abs(np.asarray(delta, dtype=np.float64))
    return dict(regions=len(d), mae_mm3=float(d.mean()), maximum_mm3=float(d.max()),
                exact=int((d == 0).sum()), exact_fraction=float((d == 0).mean()))


@torch.inference_mode()
def validate(native: Path, reference: Path, device="cuda:0"):
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError("需要 CUDA 设备")
    visits = sorted(p for p in native.iterdir() if (p / "recon/surf/lh.volume").is_file())
    if len(visits) != 10:
        raise ValueError("该验证集需要十例完成重建的输入")
    labels = ("legacy_saved", "legacy_recomputed", "th3_from_map")
    diff = {k: {atlas: [] for atlas in (*ATLASES, "all")} for k in labels}
    runtime = {k: [] for k in (*labels, "reference_eight_commands")}
    torch.cuda.synchronize(device)
    for visit in visits:
        src, ref = visit / "recon", reference / visit.name
        check_inputs(src, ref)
        truth = tables(ref, reference=True)
        elapsed = seconds(ref)
        if elapsed is not None:
            runtime["reference_eight_commands"].append(elapsed)
        for key in labels:
            torch.cuda.synchronize(device)
            start = perf_counter()
            actual = tables(src) if key == "legacy_saved" else volumes(src, device, key == "th3_from_map")
            torch.cuda.synchronize(device)
            runtime[key].append(perf_counter() - start)
            if actual.keys() != truth.keys():
                raise ValueError("分区或半球名称不一致")
            for name, target in truth.items():
                err = actual[name] - target
                diff[key][name[1]].append(err)
                diff[key]["all"].append(err)
    results = {key: {k: score(v) for k, v in parts.items()} for key, parts in diff.items()}
    timing = {key: dict(total=sum(v), median=median(v)) for key, v in runtime.items() if len(v) == 10}
    return dict(visits=10, volumes=results, seconds=timing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    print(json.dumps(validate(args.native, args.reference, args.device), indent=2, allow_nan=False))
