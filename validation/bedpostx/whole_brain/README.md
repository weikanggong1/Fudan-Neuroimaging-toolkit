# BEDPOSTX 全脑验证

[一键评估一人](#一键评估一人) · [函数与参数](../../../docs/bedpostx/README.md) · [双壳单例记录](brain_dual.json) · [单壳逐人记录](brain_single.json) · [原前景和换种子结果](foreground.md)

2026-12-13，使用 [d1b40d2f](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/commit/d1b40d2f536af70671d20a2c20986d97f33d9a43) 的 BEDPOSTX 在 11 人的完整 SynthStrip 脑掩膜上处理 2,603,873 个体素。双壳默认模型和单壳短链分别统计。分块逐一检查原始坐标、信号、方向和覆盖次数，未缩放网格或沿用中央裁切的计时。

## 端到端与分步骤速度

| 完整脑掩膜 | 人数 | 掩膜体素合计 | FNIT 秒 | FSL CPU 秒 | 配对提速 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 双壳 52 帧，模型 2，三纤维默认长链 | 1 | 169,140 | 167.28 | 511.81 | 3.06× |
| 单壳 71 帧，模型 1，双纤维短链 | 10 | 2,434,733 | 22.18 | 67.05 | 2.80× |

FNIT 使用一张共享 H200，计入读取、建模和压缩写盘。FSL 使用 64 个单线程 xfibres 进程，计入分块拟合、回填和未压缩写盘。两端均不计上游 EDDY、脑掩膜准备、输入校验和评分。单壳耗时和精度取逐人中位数，速度比先逐人相除再取中位数。

| 阶段，秒 | 双壳单例 | 单壳 10 人中位数 |
| --- | ---: | ---: |
| FNIT 初始化 / 采样 / 读写与后处理 | 0.488 / 145.323 / 21.466 | 0.500 / 12.601 / 9.760 |
| FSL 读取与规划 / 分块拟合 / 合并写盘 | 1.431 / 494.713 / 15.664 | 2.013 / 56.134 / 9.075 |

FNIT 的 PyTorch 分配与保留峰值，双壳为 1.239 / 2.997 GB，单壳为 1.207 / 4.968 GB。

## 与原软件的精度比较

| 全脑指标 | 双壳单例 | 单壳 10 人 |
| --- | ---: | ---: |
| 第一纤维分数 r / MAE | 0.98666 / 0.00990926 | 0.95560 / 0.0314848 |
| 第二纤维分数 r / MAE | 0.85002 / 0.0126432 | 0.47951 / 0.030427 |
| 第三纤维分数 r / MAE | 0.34789 / 0.00198173 | 未拟合 |
| 总纤维分数 r / MAE | 0.97703 / 0.0159149 | 0.92891 / 0.0439529 |
| 扩散率 d 的 r / MAE | 0.92337 / 0.000103171 | 0.98220 / 6.54431e-05 |
| 扩散率标准差 d_std 的 r / MAE | 0.57553 / 0.000172773 | 未拟合 |
| 基线信号 S0 的 r / MAE | 0.99992 / 0.702721 | 0.99979 / 10.8936 |

| 方向轴 | 双壳共同体素 / 中位角 / P95 | 单壳共同体素合计 / 中位角 / P95 |
| --- | ---: | ---: |
| 第一纤维 | 84,262 / 1.58° / 21.51° | 1,348,465 / 6.12° / 42.65° |
| 第二纤维 | 17,227 / 3.26° / 73.06° | 95,815 / 15.28° / 84.21° |
| 第三纤维 | 163 / 15.33° / 68.37° | 未拟合 |

分数按全部掩膜体素评价。方向按同序号比较，取单位方向点积绝对值的反余弦，正负方向等价。上表只统计两端分数都 ≥0.10 的有效方向。单壳体素数按人求和，角度分别取逐人中位角和逐人第 95 百分位数的中位数。

双壳第二纤维有 3,391 个体素仅 FNIT 达标，3,231 个体素仅 FSL 达标。在两端均能识别前两条纤维的 17,227 个体素中，有 2,022 个互换编号后总夹角更小。同一组 34,454 对方向轴的 P95 从 64.25° 变为 28.71°。这仅分析排序的影响，主表不重新匹配。

单壳第二纤维有 141,148 个体素仅 FNIT 达标，100,931 个体素仅 FSL 达标。双壳的第三纤维分数超过阈值的共同体素很少。主方向较接近，并不意味着所有交叉纤维方向都可靠。

![双壳默认模型的完整掩膜对照](brain_dual.png)

## 单壳逐人结果

| 序号 | 体素数 | FNIT 秒 | FSL 秒 | 提速 | f1 r | f2 r | f2 MAE | f2 共同体素 | 中位角 | FSL 超界 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 01 | 159,592 | 19.81 | 52.22 | 2.64× | 0.9436 | 0.3675 | 0.02477 | 2,610 | 18.31° | 96 |
| 02 | 182,742 | 22.79 | 63.03 | 2.77× | 0.9589 | 0.5297 | 0.03163 | 8,985 | 13.34° | 110 |
| 03 | 177,703 | 21.57 | 63.81 | 2.96× | 0.9530 | 0.4694 | 0.03011 | 6,193 | 15.78° | 116 |
| 04 | 222,623 | 19.53 | 77.84 | 3.99× | 0.9507 | 0.4795 | 0.03021 | 8,115 | 15.08° | 130 |
| 05 | 221,663 | 19.15 | 76.05 | 3.97× | 0.9626 | 0.4795 | 0.02859 | 7,567 | 15.47° | 71 |
| 06 | 206,755 | 24.72 | 67.02 | 2.71× | 0.9532 | 0.4255 | 0.02960 | 5,602 | 18.62° | 96 |
| 07 | 169,716 | 20.76 | 62.17 | 3.00× | 0.9563 | 0.5157 | 0.03156 | 7,496 | 13.81° | 130 |
| 08 | 212,535 | 24.86 | 67.09 | 2.70× | 0.9642 | 0.5602 | 0.03272 | 12,871 | 12.97° | 79 |
| 09 | 214,517 | 25.19 | 71.40 | 2.83× | 0.9549 | 0.4591 | 0.03121 | 7,876 | 15.53° | 143 |
| 10 | 666,887 | 84.44 | 217.22 | 2.57× | 0.9577 | 0.5271 | 0.03065 | 28,500 | 13.54° | 413 |

图中固定展示单壳第 1 人，切片为掩膜中心轴位。分数图使用相同色标，方向图中灰色表示至少一端分数不足 0.10，右侧为全掩膜统计。

![单壳首例的完整掩膜对照](brain_single.png)

以平均纤维分数总和大于 1.00001 为超界。FNIT 在两组均未出现此情况。FSL 双壳有 17 个超界体素，单壳合计 1,384 个。全部有限原值均进入主分析，未截断。仅在参考值未超界的体素上复算时，双壳 f2 相关系数由 0.850022 变为 0.850021，单壳中位数由 0.479511 变为 0.479621。

## 为什么重新拟合脑掩膜

最初沿用标准基准的 b0 前景。检查真实切片后发现，该前景可能包含脑外信号，同时没有覆盖自动提取的全部脑组织。因此保留原结果，另对每人 SynthStrip 的完整掩膜在两端重新拟合。两个输入范围属于同一批人，不能按 22 人合计。

| 组别 | 原前景 | 完整脑掩膜 | 交集 | 原前景覆盖脑掩膜 | 原前景 f2 r | 仅重评交集 f2 r | 重新拟合脑掩膜 f2 r |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 双壳 | 148,946 | 169,140 | 143,340 | 84.75% | 0.87099 | 0.87165 | 0.85002 |
| 单壳 | 2,412,893 | 2,434,733 | 2,303,649 | 94.62% | 0.49733 | 0.49787 | 0.47951 |

[交集统计](intersection.json)使用同一份原前景预测，仅改变评分范围。重新拟合会改变体素批次和随机数分配。两次拟合的差异同时受掩膜和随机采样影响。换种子、旧版速度和参考超界复查均在[原前景](foreground.md)完成，不能当成完整 SynthStrip 掩膜的重复测量。

## 输入和协议

数据均来自公开采集。对每份输入核对 DWI、掩膜、b 值和梯度方向的 SHA-256。保留原始仿射、全空间网格和全部帧。计数使用输入掩膜，不根据拟合结果或纤维强度缩小主分析范围。

- 双壳使用 [OpenNeuro ds003138 v1.0.1](https://openneuro.org/datasets/ds003138/versions/1.0.1) 第 1 人同一次采集的 120×120×68×52 DWI。沿用[冻结的两轮 EDDY 输出和旋转梯度](../../eddy/optimizations/20261213_h200/README.md)。首层 125 个掩膜体素的全部信号为零，两端共同排除。保留 148,946 个体素，包括有负插值信号的 4,402 个体素。默认模型 2，三纤维，预热 1,000 步后再跑 1,250 步，每 25 步保留一次，共 50 个样本。
- 单壳使用 [OpenNeuro ds000114 v1.0.2](https://doi.org/10.18112/openneuro.ds000114.v1.0.2) 的 10 人，每人 7 帧 b0 和 64 帧 b≈1000。前 9 人为 128×128×72，2 mm 各向同性。第 10 人为 256×256×72，1×1×2 mm。采用[标准基准](../../standard/inputs.py)由 b0 均值经强度截断、Otsu 阈值、最大连通域及填孔得到的前景。所有 2,412,893 个掩膜体素均参与，含 3 个 b0 均值为零但其他帧有信号的体素。沿用原基准的未校正 DWI、模型 1、双纤维短链，预热 200 步再跑 200 步，每 10 步保留一次，共 20 个样本。

上述原前景计数对应 `--mask foreground`。主分析默认 `--mask synthstrip`，将全部 b≤50 的帧求均值，用 [FNIT SynthStrip](../../../docs/synthstrip/README.md) 在原始网格上提取脑掩膜，包含脑脊液，边界参数 1 mm。两端使用完全相同的掩膜，重新执行完整拟合。双壳主分析保留 169,140 个体素，其中 7,696 个含负插值值。单壳 10 人保留 2,434,733 个体素。两个主分析中都没有全帧零值。保留平均 b0 不为正但存在其他信号的体素，双壳 15 个，单壳共 264 个。该掩膜由模型估计，不能视为人工标注。两组的采集、预处理、模型和链长均有差别，不能用组间差异估计延长采样的效果。

## 一键评估一人

在仓库根目录运行，先激活 [FNIT 环境](../../../README.md)。运行 FNIT 本身无需 FSL。对照程序需另行在 PATH 中配置原版 `xfibres`。以下示例选择一张 GPU，按实际可用 CPU 数设置并发数。结果目录必须为新目录。

只有脑掩膜准备需要外置权重。可用 `fnit-setup-weights --model synthstrip --dest /data/fnit-weights` 获取并登记 [assets-v1](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/releases/tag/assets-v1) 中的标准权重。实测使用的 `synthstrip.1.pt` 共 30,851,709 字节，SHA-256 为 `37417f802196186441aae3e7f385d94f8a98c64a88acaeaa2723af995c653e33`。已按[项目清单](../../../src/fnit/weights.py)核验大小和哈希。

```bash
set -eo pipefail
export PYTHONPATH="$PWD/src:$PWD"
export CUDA_VISIBLE_DEVICES=0
export FSLOUTPUTTYPE=NIFTI_GZ
validation_dir=validation/bedpostx/whole_brain
work_dir=$(mktemp -d)
cpu_jobs=64

# 下载并核验双壳公开输入，生成与基准一致的全视野校正信号和旋转梯度。
dual_dir=$(python -m validation.standard.prepare_advanced_dwi \
  --cache "$work_dir/bids" --out "$work_dir/inputs" --case 1 \
  --make-correction --device cuda:0 | tail -n 1)

# 主分析使用完整的自动脑掩膜。另用原前景做双种子复核。
python "$validation_dir/run.py" --data "$dual_dir" --out "$work_dir/dual" \
  --jobs "$cpu_jobs"
python "$validation_dir/run.py" --data "$dual_dir" --out "$work_dir/dual_fg" \
  --jobs "$cpu_jobs" --mask foreground --repeat
```

如需复核旧版速度和逐文件一致性，在有相应 Git 历史的仓库中执行 `git show 760d6eea8b92750520e550832e6e720bbfbde445:src/fnit/bedpostx/core.py > "$work_dir/core_before.py"`，再在上面的 `run.py` 命令中加入 `--previous-core "$work_dir/core_before.py"`。旧版默认 Inductor 编译在本机报错，基线使用[相同源码的逐算子 CUDA 路径](../optimizations/20261213_h200/README.md)，校验文件哈希后才会载入。

### 复测单壳标准队列

```bash
# 继续使用上面的环境变量，生成标准输入及其校验记录。
data_dir="$work_dir/ds000114"
python -m validation.standard.prepare_data --data "$data_dir" --workers 3
python - "$data_dir" "$work_dir/standard" <<'PY'
from pathlib import Path
import sys
from validation.standard.inputs import prepare
from validation.standard.prepare_data import SUBJECTS

data_root, input_cache = map(Path, sys.argv[1:])
for subject in SUBJECTS:
    prepare(data_root, input_cache, subject)
PY

# 只评一人时，用 subject=sub-01 执行循环体内的命令。
for subject in sub-{01..10}; do
  python "$validation_dir/run.py" --data "$work_dir/standard/$subject" \
    --gradients "$data_dir" --out "$work_dir/$subject" --jobs "$cpu_jobs"
done
python "$validation_dir/report.py" --case "$work_dir"/sub-{01..10} \
  --out "$work_dir/single.json"

# 如需重现原前景的超界复查，先用首例的原前景重新拟合。
python "$validation_dir/run.py" --data "$work_dir/standard/sub-01" \
  --gradients "$data_dir" --out "$work_dir/foreground-01" --jobs "$cpu_jobs" --mask foreground
python "$validation_dir/diagnose.py" --case "$work_dir/foreground-01" --out "$work_dir/diagnostic"
```

| 参数 | 用途 |
| --- | --- |
| `--data` | 双壳数据目录含 `corrected.nii`、`corrected.bvec`、`bval` 和 `mask.nii`。单壳数据目录含 `dwi.nii`、`mask.nii` 和 `inputs.json`。 |
| `--gradients` | 仅单壳时提供，指向含 `dwi.bval`、`dwi.bvec` 的目录。提供时核对单壳输入摘要并使用双纤维短链。 |
| `--out` | 未被占用的结果目录。`report.py` 单独调用时指向新 JSON 文件。 |
| `--jobs` | 最大单线程 xfibres 进程数，默认 1。本文为 64。更改并发数不改变分块和种子。 |
| `--mask` | 默认 `synthstrip` 在平均 b0 上生成脑掩膜，`foreground` 采用原前景。两种模式都只排除全帧零信号。 |
| `--weights` | 可选的标准 SynthStrip 权重或其目录。仅 `--mask synthstrip` 适用。 |
| `--repeat` | 两端各用第二个种子复测一次，主计时始终取第一组。 |
| `--previous-core` | 可选的旧版 `core.py`，只用于新旧 FNIT 对比。 |
| `--gpu-lock` | 可选的共享 GPU 锁文件，Linux 上由协同进程使用同一条路径。设备由 `CUDA_VISIBLE_DEVICES` 指定。 |

## 输出和重算

- `input/` 是两端共用的 `data.nii.gz`、`nodif_brain_mask.nii.gz`、`bvals`、`bvecs`。`inputs.json` 记录原始和实际拟合体素数、零值和负值计数、网格及文件哈希。
- `fnit/` 保存 [FNIT 后验输出](../../../docs/bedpostx/README.md#输出)、`run.json` 与计时记录。`fsl/` 包含各个独立分块、原始日志、`fit.json` 和全网格 NIfTI。`alternate/`、`repeat/`、`previous/` 分别是第二次 FNIT、第二次 FSL 和旧版对照。
- `*_qc.json` 按帧检查后验文件的维度、仿射、有限值、背景、分数和及样本均值。`metrics.json` 记录全掩膜连续量和方向误差，`paired.json` 与 `fnit_repeat.json` 用于种子对照。`brain.png` 显示掩膜中心轴位和全脑统计。`summary.json` 汇总输入、计时、逐文件哈希和评分。
- [分块及方向测试](test_blocks.py)和[评分测试](test_score.py)在本目录用 `python -m unittest -q test_blocks test_score` 运行。测试数据仅用于检查实现，所有公开速度和精度数字来自真实采集。

要单独核对掩膜覆盖率，可用 `python "$validation_dir/brain.py" --case "$work_dir/dual_fg" --out "$work_dir/overlap"`。输入必须是已完成的原前景结果。多例目录可在 `--case` 后以空格分隔。程序在 b0 图上生成独立掩膜并在交集内重算原前景结果，输出 `brain.json`。主分析使用独立脑掩膜重新拟合，未将原前景交集外的体素置零后充作预测。

## 独立原版命令和计时

FSL 的 [xfibres](https://git.fmrib.ox.ac.uk/fsl/fdt) 只在验证进程中运行，版本标识为 2412.6-dirty，报告保存可执行文件哈希。以下为双壳首块的等价命令。后续块沿用相同梯度表和采样参数。真实运行命令由 [reference.py](reference.py) 构造。

```bash
case_dir="$work_dir/dual"
part_dir="$case_dir/fsl/part-0000"
replay_dir="$work_dir/check_reference"
mkdir "$replay_dir"
FSLOUTPUTTYPE=NIFTI OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
xfibres -k "$part_dir/data.nii" -m "$part_dir/mask.nii" \
  -b "$case_dir/input/bvals" -r "$case_dir/input/bvecs" \
  --ld="$replay_dir" --forcedir --nospat --nf=3 --model=2 --fudge=1 \
  --burnin=1000 --njumps=1250 --sampleevery=25 --seed=8665904
```

`--nospat` 使用独立的张量初始化。逐轴位按原网格分块，双壳每块最多 580 个、单壳最多 960 个前景体素。保留原始空间坐标和全部梯度。首组块种子为 8665904 加两倍零起始块号，第二组从 8665905 开始。FNIT 每次运行使用相应的起始种子和独立 GPU 随机流，每批最多 16,384 个体素。两端的随机数序列不同。

[合并程序](merge.py)逐块核对输入信号、体素位置、掩膜和仿射，在整幅图上逐体素核查掩膜内恰好覆盖一次、掩膜外零次。原版时长为读取与规划、并行分块写入和计算、回填全网格及写盘三个阶段用时之和，不含排队等待，不将 64 个进程用时相加。该数值对应 CPU xfibres 加这里的调度与合并程序，不对应 FSL GPU 或完整的 bedpostx 调度脚本。

[FNIT 计时](fit.py)从调用公开 API 前开始，包含读取、采样、方向轴估计和 NIfTI 压缩写盘，按批同步 GPU。共享 H200，PyTorch 允许 TF32，模型保持 float32，分配器上限 19 GB，辅助 CPU 线程 4。两端均排除输入下载、上游 EDDY、解释器载入、事后校验和评分。原版写未压缩 NIfTI，FNIT 写压缩 NIfTI。两端可在不同硬件上并行执行，主测量在同一软件内部逐人进行。端到端时间会受共享负载和文件缓存影响。

## 参考资料

[FSL BEDPOSTX 使用说明](https://fsl.fmrib.ox.ac.uk/fsl/docs/diffusion/bedpostx.html) · [FDT 代码库](https://git.fmrib.ox.ac.uk/fsl/fdt) · [Behrens 等，2007，多纤维模型](https://doi.org/10.1016/j.neuroimage.2006.09.018) · [Jbabdi 等，2012，多壳层模型](https://doi.org/10.1002/mrm.24204)
