#!/usr/bin/env python3
r"""在同一输入上比较本仓库的 CUDA 线性配准和独立安装的 FSL。

仅本对照工具调用 --fsl-dir 指定的原程序。先激活 FNIT 环境，在仓库根目录运行。
下列命令假设已将 FSLDIR 设为含 bin/ 和 etc/ 的安装根目录。

    run_case() {
        python tools/benchmark_linear_registration.py "$@" \
            --fsl-dir "$FSLDIR" --output-dir ./bench --repeats 3
    }
    run_case t1    --input T1.nii --reference template.nii
    run_case dwi   --input mean_b0.nii --reference T1.nii
    run_case epi   --input mean_epi.nii --reference T1.nii
    run_case bbr   --input mean_epi.nii --reference T1.nii --wmseg wm.nii --init init.mat
    run_case chain --input mean_epi.nii --reference T1.nii --wmseg wm.nii
    run_case mc    --input bold.nii

t1 使用 12 自由度 CorRatio。dwi 和 epi 输入单张三维参考图，使用 6 自由度
NormMI。wmseg 是同一 T1 网格的白质掩膜。bbr 双方读取同一 EPI→T1 scaled-mm
矩阵。chain 双方各自估计初值，FSL 第一次 FLIRT 只写矩阵。mc 输入四维 BOLD，
用中间帧、三阶段优化，输出校正序列、逐帧矩阵和运动参数。

每次调用均新建私有子目录，保留影像、矩阵、日志和 report.json。各预热一次，
再交替先后顺序重复计时。加速比为 FSL 与 FNIT 墙钟时间中位数之比。两侧均计入
读取和写盘，统一写未压缩 NIfTI。FSL 含命令启动，FNIT 在已加载的 Python 进程中
调用并同步 CUDA。每轮输出比较在计时之外。阶段耗时是主机墙钟，异步 CUDA 工作
可能跨阶段完成，不能与总时间相加。峰值为 PyTorch 分配器统计，单位为字节。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
import time


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("case", choices=["t1", "dwi", "epi", "bbr", "chain", "mc"])
    for name in ("input", "reference", "wmseg", "init", "fsl-dir", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=name in ("input", "fsl-dir", "output-dir"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1, help="PyTorch、OMP、MKL、OpenBLAS 的 CPU 线程数")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--execution", choices=["cuda_fast", "batched", "reference"], default="cuda_fast",
                        help="FLIRT 和 BBR 执行策略。mc 固定使用 fast_cuda=True")
    args = parser.parse_args()
    if min(args.repeats, args.threads) < 1:
        parser.error("--repeats 和 --threads 必须为正整数")
    if args.case == "mc" and args.execution != "cuda_fast":
        parser.error("mc 仅支持 --execution cuda_fast，以保证双方都输出未压缩的 .nii")
    required = dict(input=True, reference=args.case != "mc", wmseg=args.case in ("bbr", "chain"),
                    init=args.case == "bbr")
    for key, needed in required.items():
        path = getattr(args, key)
        if needed != (path is not None):
            parser.error(f"{args.case} {'需要' if needed else '不接受'} --{key}")
        if needed:
            path = path.expanduser().resolve()
            if not path.is_file():
                parser.error(f"--{key} 文件不存在: {path}")
            setattr(args, key, path)
    args.fsl_dir = args.fsl_dir.expanduser().resolve()
    args.binary = args.fsl_dir / "bin" / ("mcflirt" if args.case == "mc" else "flirt")
    if not args.binary.is_file() or not os.access(args.binary, os.X_OK):
        parser.error(f"找不到可执行文件 {args.binary}")
    args.schedule = args.fsl_dir / "etc/flirtsch/bbr.sch"
    if args.wmseg and not args.schedule.is_file():
        parser.error(f"缺少 BBR 搜索文件 {args.schedule}")
    return args


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_inputs(args):
    import nibabel as nib
    import numpy as np

    moving = nib.load(args.input)
    if moving.ndim != (4 if args.case == "mc" else 3):
        raise ValueError("mc 要求 4D BOLD，其他任务要求 3D 影像")
    if args.reference:
        reference = nib.load(args.reference)
        if reference.ndim != 3:
            raise ValueError("--reference 必须是 3D 影像")
    if args.wmseg:
        wm = nib.load(args.wmseg)
        if wm.shape != reference.shape or not np.allclose(wm.affine, reference.affine, atol=1e-4, rtol=0):
            raise ValueError("--wmseg 必须与 --reference 的形状和 affine 一致")
    if args.init:
        init = np.loadtxt(args.init)
        if (init.shape != (4, 4) or not np.isfinite(init).all()
                or not np.allclose(init[3], (0, 0, 0, 1)) or abs(np.linalg.det(init[:3, :3])) < 1e-10):
            raise ValueError("--init 必须是可逆的 4×4 FLIRT 文本矩阵")
    return moving.shape if args.case == "mc" else reference.shape


def native_run(args, folder):
    env = dict(os.environ, FSLDIR=str(args.fsl_dir), FSLOUTPUTTYPE="NIFTI",
               PATH=str(args.binary.parent) + os.pathsep + os.environ.get("PATH", ""))
    base = [args.binary, "-in", args.input]
    commands = {}
    if args.case == "mc":
        commands["mcflirt"] = base + ["-out", "out", "-mats", "-plots", "-stages", "3"]
    else:
        t1 = args.case == "t1"
        base += ["-ref", args.reference, "-dof", "12" if t1 else "6"]
        output = ["-out", "out.nii", "-omat", "out.mat"]
        if args.wmseg:
            init = args.init
            if args.case == "chain":
                init = "initial.mat"
                commands["initial_flirt"] = base + ["-cost", "normmi", "-omat", init]
            commands["bbr"] = base + ["-cost", "bbr", "-wmseg", args.wmseg, "-init", init,
                                       "-schedule", args.schedule] + output
        else:
            commands["flirt"] = base + ["-cost", "corratio" if t1 else "normmi"] + output

    phases = {}
    with (folder / "fsl.log").open("xb") as log:
        start = time.perf_counter()
        for name, command in commands.items():
            step = time.perf_counter()
            subprocess.run(command, cwd=folder, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
            phases[name] = time.perf_counter() - step
        elapsed = time.perf_counter() - start
    return dict(seconds=elapsed, command_seconds=phases)


def fnit_run(args, folder):
    import torch
    from fnit.flirt import run_flirt
    from fnit.fmri.bbr import register_bbr
    from fnit.mcflirt import TorchMCFLIRT

    output, matrix = folder / "out.nii", folder / "out.mat"
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    if args.case == "mc":
        result = TorchMCFLIRT(device=args.device).run(
            args.input, stages=3, output=output, mats=True, plots=True, fast_cuda=True)
        phases, evaluations = None, result.cost_evaluations
    elif args.wmseg:
        result = register_bbr(args.input, args.reference, args.wmseg, init=args.init,
                              device=args.device, execution=args.execution)
        result.save(output=output, omat=matrix)
        phases, evaluations = result.phase_timings, result.cost_evaluations
    else:
        t1 = args.case == "t1"
        result = run_flirt(input=args.input, reference=args.reference, output=output, omat=matrix,
                           dof=12 if t1 else 6, cost="corratio" if t1 else "normmi",
                           device=args.device, execution=args.execution)
        phases = result.qc["phase_timings_seconds"]
        evaluations = result.qc["cost_evaluations"]
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return dict(seconds=elapsed, phase_seconds=phases, cost_evaluations=int(evaluations),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved())


def read_matrices(folder, frames, motion):
    import numpy as np

    path = folder / "out.mat"
    if motion:
        files = sorted(path.glob("MAT_*"), key=lambda item: int(item.name[4:]))
        if [int(p.name[4:]) for p in files] != list(range(frames)):
            raise ValueError(f"逐帧矩阵缺失或编号不连续: {path}")
        parameters = np.loadtxt(folder / "out.par", ndmin=2)
        if parameters.shape != (frames, 6) or not np.isfinite(parameters).all():
            raise ValueError(f"运动参数维度或数值错误: {folder}")
    else:
        files = [path]
    matrices = np.stack([np.loadtxt(p) for p in files])
    if matrices.shape != (frames, 4, 4) or not np.isfinite(matrices).all():
        raise ValueError(f"矩阵维度或数值错误: {path}")
    return matrices


def compare(folder, motion, expected_shape):
    import nibabel as nib
    import numpy as np

    directories = [folder / "fsl", folder / "fnit"]
    a, b = [nib.load(p / "out.nii") for p in directories]
    grid = dict(shape=a.shape == b.shape,
                affine=bool(np.allclose(a.affine, b.affine, rtol=0, atol=1e-4)),
                zooms=a.ndim == b.ndim and bool(np.allclose(a.header.get_zooms(), b.header.get_zooms())))
    if not grid["shape"] or a.shape != expected_shape:
        raise ValueError(f"输出形状不匹配: {a.shape}, {b.shape}, 期望 {expected_shape}")
    frames = a.shape[3] if motion else 1
    native, fnit = [read_matrices(p, frames, motion) for p in directories]
    # Uniform sphere of radius 80 mm centred in the reference scaled-mm grid.
    delta = fnit @ np.linalg.inv(native) - np.eye(4)
    centre = (np.asarray(a.shape[:3]) - 1) * np.asarray(a.header.get_zooms()[:3]) / 2
    at_centre = delta[:, :3, :3] @ centre + delta[:, :3, 3]
    rms = np.sqrt(np.sum(at_centre ** 2, axis=1) +
                  (80. ** 2 / 5.) * np.sum(delta[:, :3, :3] ** 2, axis=(1, 2)))

    # Merge per-frame centred moments. Avoid loading two complete 4D series.
    n = mean_x = mean_y = xx = yy = xy = squared_error = signal = 0.
    for i in range(frames):
        x, y = [np.asarray(im.dataobj[..., i] if motion else im.dataobj,
                           dtype=np.float64).ravel(order="F") for im in (a, b)]
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("输出影像包含非有限值")
        signal += x @ x
        difference = x - y
        squared_error += difference @ difference
        mx, my = x.mean(), y.mean()
        dx, dy = mx - mean_x, my - mean_y
        weight = n * x.size / (n + x.size)
        x, y = x - mx, y - my
        xx += x @ x + weight * dx * dx
        yy += y @ y + weight * dy * dy
        xy += x @ y + weight * dx * dy
        n += x.size
        mean_x += dx * x.size / n
        mean_y += dy * x.size / n
    return dict(frames=frames, grid=grid, grid_equal=all(grid.values()),
                dtype=[str(im.get_data_dtype()) for im in (a, b)],
                matrix_rms80_mm=dict(mean=float(rms.mean()), p95=float(np.quantile(rms, .95)),
                                     maximum=float(rms.max())),
                matrix_max_abs=float(np.max(np.abs(native - fnit))),
                pearson=float(xy / np.sqrt(xx * yy)) if xx and yy else None,
                rrmse=float(np.sqrt(squared_error / signal)) if signal else None)


def main():
    args = parse_args()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = str(args.threads)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    import torch
    import fnit

    if torch.device(args.device).type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("本工具需要 CUDA")
    torch.cuda.set_device(torch.device(args.device).index or 0)
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    gpu = torch.cuda.get_device_properties(torch.cuda.current_device())
    torch.cuda.set_per_process_memory_fraction(min(1., 19.5e9 / gpu.total_memory))
    expected_shape = validate_inputs(args)
    parent = args.output_dir.expanduser().resolve()
    parent.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix=args.case + "-", dir=parent))
    print(root, flush=True)
    files = {name: getattr(args, name) for name in ("input", "reference", "wmseg", "init", "binary")}
    if args.wmseg:
        files["schedule"] = args.schedule
    report = dict(case=args.case, execution=args.execution, repeats=args.repeats, threads=args.threads,
                  gpu=gpu.name, torch=torch.__version__, fnit=fnit.__version__, tf32=True,
                  sha256={key: sha256(path) for key, path in files.items() if path},
                  timing="FSL process vs CUDA-synchronized FNIT API, including file I/O, excluding comparison.",
                  phases="FSL command walls and FNIT host scopes. MCFLIRT exposes no internal phase timings.",
                  accuracy="FNIT vs FSL. All voxels pooled across frames. RRMSE = ||FNIT - FSL|| / ||FSL||.",
                  runs=[])
    for i in range(args.repeats + 1):
        folder = root / ("warmup" if i == 0 else f"repeat_{i:03d}")
        pair = {}
        order = [("fsl", native_run), ("fnit", fnit_run)]
        if i and i % 2 == 0:
            order.reverse()
        for name, run in order:
            (folder / name).mkdir(parents=True)
            pair[name] = run(args, folder / name)
            print(folder.name, name, pair[name]["seconds"], flush=True)
        pair["accuracy"] = compare(folder, args.case == "mc", expected_shape)
        if i:
            report["runs"].append(pair)
        else:
            report["warmup"] = pair
    runs = report["runs"]
    native, gpu_time = [median(run[name]["seconds"] for run in runs) for name in ("fsl", "fnit")]
    summary = dict(fsl_median_seconds=native, fnit_median_seconds=gpu_time, speedup=native / gpu_time,
                   peak_allocated_bytes=max(r["fnit"]["peak_allocated_bytes"] for r in runs),
                   peak_reserved_bytes=max(r["fnit"]["peak_reserved_bytes"] for r in runs),
                   all_grids_equal=all(r["accuracy"]["grid_equal"] for r in runs))
    for name, field in (("fsl", "command_seconds"), ("fnit", "phase_seconds")):
        keys = runs[0][name][field]
        summary[name + "_median_" + field] = (
            {k: median(r[name][field][k] for r in runs) for k in keys} if keys else None)
    report["summary"] = summary
    with (root / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(dict(summary=summary, accuracy=[r["accuracy"] for r in runs]), indent=2))


if __name__ == "__main__":
    main()
