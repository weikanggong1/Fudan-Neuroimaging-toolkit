#!/usr/bin/env python3
r"""在相同输入上复测 FNIRT CUDA。只读取已有 FSL 结果，不运行 FSL。

    python tools/benchmark_fnirt_cuda.py --config gm \
        --moving gm.nii --ref template.nii --aff gm2template.mat --mask mask.nii \
        --iout native/out.nii --jout native/jac.nii --cout native/coef.nii \
        --fsl-seconds 45.6 45.8 --work-dir bench01 --repeats 3 --warp-rms

--moving 和 --ref 分别是三维待配准影像和参考影像。--config 可选 default、
gm、t1、tbss。--aff 是输入到参考的 FLIRT scaled-mm 矩阵，省略时用单位矩阵。
--mask 是参考网格二值掩膜，gm 和 t1 需要提供。--device 默认 cuda:0。

--iout、--jout、--cout 依次为同一配置的 FSL 配准图、排除仿射的 Jacobian 和
三次样条系数。--fsl-seconds 提供包含三项文件读写的原版完整进程耗时，可给多个值。
输出沿用各对照文件的压缩格式。--work-dir 必须是新目录，保留各轮影像、进程日志
和 report.json。进程与预热 API 各测 --repeats 次，可用 --process-repeats
单独指定新进程次数。新进程计时含启动、导入和退出，API 先完整预热一次，正式计时
前后同步 GPU。加速比为 FSL 耗时中位数除以对应 FNIT 耗时中位数。

计时后在全图计算 Pearson r、MAE、相对 RMSE 及 Jacobian ≤ 0 的体素数。
--warp-rms 另在 CPU 上以双精度展开两组系数，加入各自的逆仿射，计算参考网格
全部体素对应的源采样位置之差的均方根距离，单位为 mm。
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

import nibabel as nib
import numpy as np
import torch

from fnit.applywarp.core import _expand_cubic_coefficients
from fnit.fnirt import load_fsl_coefficients
from fnit.fnirt.standalone import run_fnirt


OUTPUTS = ("iout", "jout", "cout")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    parser.add_argument("--moving", "--input", "--in", type=Path, required=True)
    parser.add_argument("--ref", "--reference", type=Path, required=True)
    parser.add_argument("--aff", "--affine", type=Path)
    parser.add_argument("--mask", "--refmask", type=Path)
    parser.add_argument("--config", choices=("default", "gm", "t1", "tbss"), default="default")
    for name in OUTPUTS:
        parser.add_argument("--"+name, type=Path, required=True, help="已有的 FSL 对照文件")
    parser.add_argument("--fsl-seconds", type=float, nargs="+", required=True)
    parser.add_argument("--work-dir", "--output-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--process-repeats", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warp-rms", action="store_true")
    args = parser.parse_args(argv)
    if args.process_repeats is None:
        args.process_repeats = args.repeats
    if min(args.repeats, args.process_repeats) < 1:
        parser.error("重复次数必须为正整数")
    if not all(math.isfinite(t) and t > 0 for t in args.fsl_seconds):
        parser.error("FSL 耗时必须是有限正数")
    if args.config in ("gm", "t1") and not args.mask:
        parser.error("gm 和 t1 需要 --mask")
    if torch.device(args.device).type != "cuda":
        parser.error("需要 CUDA 设备")
    for key in ("moving", "ref", "aff", "mask", *OUTPUTS):
        path = getattr(args, key)
        if path is not None:
            path = path.expanduser().resolve()
            if not path.is_file():
                parser.error(f"文件不存在 {path}")
            setattr(args, key, path)
    args.work_dir = args.work_dir.expanduser().resolve()
    if args.work_dir.exists():
        parser.error("--work-dir 已存在，请指定新目录")
    return args


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def scores(actual, native):
    if actual.shape != native.shape:
        raise ValueError("两组输出形状不同")
    a, b = (np.asarray(v, dtype=np.float64).ravel() for v in (actual, native))
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("影像含非有限值")
    diff = a - b
    u, v = a-a.mean(), b-b.mean()
    denom = np.linalg.norm(u) * np.linalg.norm(v)
    scale = np.linalg.norm(b)
    return dict(n=int(a.size), r=float(u @ v / denom) if denom else None,
                mae=float(np.abs(diff).mean()), max_abs=float(np.abs(diff).max()),
                relative_rmse=float(np.linalg.norm(diff)/scale) if scale else None)


def warp_rms_mm(actual, native):
    """FSL scaled-mm pull: inverse embedded affine plus spline residual."""
    if (actual.field_shape != native.field_shape or
            not np.allclose(actual.field_voxel_sizes, native.field_voxel_sizes, rtol=0, atol=1e-5)):
        raise ValueError("系数的参考网格不同")
    delta = _expand_cubic_coefficients(actual.image, "cpu")[0]
    delta -= _expand_cubic_coefficients(native.image, "cpu")[0]
    affine = torch.from_numpy(np.linalg.inv(actual.affine_forward) - np.linalg.inv(native.affine_forward))
    delta += affine[:3, 3, None, None, None]
    for axis, (size, spacing) in enumerate(zip(actual.field_shape, actual.field_voxel_sizes)):
        shape = [1, 1, 1]
        shape[axis] = size
        coord = torch.arange(size, dtype=torch.float64).reshape(shape) * spacing
        delta += affine[:3, axis, None, None, None] * coord
    return float(delta.square().sum(0).mean().sqrt())


def read_outputs(paths, reference):
    arrays = {}
    for key in ("iout", "jout"):
        image = nib.load(paths[key])
        if image.shape != reference.shape or not np.allclose(
                image.affine, reference.affine, atol=1e-4, rtol=0):
            raise ValueError(f"{key} 与参考网格不匹配")
        arrays[key] = np.asarray(image.dataobj)
        if not np.isfinite(arrays[key]).all():
            raise ValueError(f"{key} 含非有限值")
    coefficients = load_fsl_coefficients(paths["cout"])
    if coefficients.field_shape != reference.shape or not np.allclose(
            coefficients.field_voxel_sizes, reference.header.get_zooms()[:3], atol=1e-5, rtol=0):
        raise ValueError("系数文件与参考网格不匹配")
    return arrays, coefficients


def compare(paths, reference, native, expand):
    arrays, coefficients = read_outputs(paths, reference)
    baseline, original = native
    result = {key: scores(arrays[key], baseline[key]) for key in arrays}
    result["jout"]["nonpositive_fnit"] = int((arrays["jout"] <= 0).sum())
    result["jout"]["nonpositive_fsl"] = int((baseline["jout"] <= 0).sum())
    if coefficients.knot_spacing == original.knot_spacing:
        result["cout"] = scores(coefficients.coefficients, original.coefficients)
    if expand:
        result["warp_rms_mm"] = warp_rms_mm(coefficients, original)
    return result


def command(args, paths):
    flags = dict(config=args.config, device=args.device, ref=args.ref,
                 aff=args.aff, refmask=args.mask, **paths)
    return [sys.executable, "-m", "fnit.fnirt", f"--in={args.moving}"] + [
        f"--{key}={value}" for key, value in flags.items() if value is not None]


def measure(args, directory, process):
    directory.mkdir()
    paths = {key: directory/(key + (".nii.gz" if getattr(args, key).name.endswith(".nii.gz")
                                   else ".nii")) for key in OUTPUTS}
    record = {"directory": directory.name}
    if process:
        cmd = command(args, paths)
        with (directory/"process.log").open("x") as log:
            start = time.perf_counter()
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
            record["seconds"] = time.perf_counter()-start
    else:
        torch.cuda.synchronize(args.device)
        torch.cuda.reset_peak_memory_stats(args.device)
        start = time.perf_counter()
        result = run_fnirt(args.moving, args.ref, args.aff, config=args.config,
                           refmask=args.mask, device=args.device, **paths)
        torch.cuda.synchronize(args.device)
        record.update(seconds=time.perf_counter()-start,
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(args.device),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(args.device),
                      pcg_steps=[sum(p["iterations"] for p in level["pcg"])
                                 for level in result.qc["levels"]])
    print(directory.name, f"{record['seconds']:.4f} s", flush=True)
    return record, paths


def main(argv=None):
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用")
    reference = nib.load(args.ref)
    if reference.ndim != 3 or nib.load(args.moving).ndim != 3:
        raise ValueError("moving 和 ref 必须为三维影像")
    native = read_outputs({key: getattr(args, key) for key in OUTPUTS}, reference)
    root = args.work_dir
    root.mkdir(parents=True, exist_ok=False)
    report = dict(config=args.config, device=args.device, gpu=torch.cuda.get_device_name(args.device),
                  torch=str(torch.__version__), python=sys.version.split()[0],
                  input_sha256={key: sha256(path) for key, path in vars(args).items()
                                if isinstance(path, Path) and path.is_file()},
                  fsl_seconds=args.fsl_seconds, fsl_median_seconds=median(args.fsl_seconds))
    for mode, count in (("process", args.process_repeats), ("warm_api", args.repeats)):
        if mode == "warm_api":
            report["warmup"], _ = measure(args, root/"warmup", False)
        runs = [measure(args, root/f"{mode}_{i+1:02d}", mode == "process") for i in range(count)]
        elapsed = median(r["seconds"] for r, _ in runs)
        for record, paths in runs:
            record["sha256"] = {k: sha256(p) for k, p in paths.items()}
            record["scores"] = compare(paths, reference, native, args.warp_rms)
        report[mode] = dict(median_seconds=elapsed, speedup=report["fsl_median_seconds"]/elapsed,
                            runs=[record for record, _ in runs])
        (root/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        print(f"{mode}: {elapsed:.4f} s, {report[mode]['speedup']:.2f}x", flush=True)
    print(root/"report.json")


if __name__ == "__main__":
    main()
