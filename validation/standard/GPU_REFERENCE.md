# 原软件 GPU 对照

从 2026-12-13 起，MMORF 只与官方 CUDA 版本比较。其他已提供 NVIDIA GPU 实现的软件优先使用官方 GPU。单独保存 CPU 历史记录，混合流程按步骤注明实际设备。缺少原版 GPU 证据时，该项保留为未完成。所有外部程序仅供 `validation` 独立测量，FNIT 计算入口保持不变。

| 输出或任务 | 首选原版与调用 | 计时、输入与评分 |
|---|---|---|
| [MMORF 位移及 Jacobian](../mmorf/README.md) | `mmorf_cuda` 1.0.1 | 标准十人与独立四人分别汇总。原网格五级 SCG，报告前景位移均距、P99、Jacobian 误差与相关。三层快速检查单列 |
| [EDDY 校正及异常切片](../eddy/gpu_reference.md) | `eddy_cuda diffusion --nthr=1` 2602.0 | 同一多壳输入、梯度、采集参数、脑掩膜、随机种子。汇总校正图、旋转梯度和切片级识别 |
| [BEDPOSTX](tracking.md) | FSL 2603.0 的 `split_parts_gpu`、`xfibres_gpu`、`merge_parts_gpu` | 用同一 DWI、梯度和脑掩膜。单卡一分区，原版计拆分、拟合、合并及输出均值与方向图。全脑与中央 8³ 体素分开。比较 f1、f2、d、S0 及全脑方向偏差 |
| [ProbtrackX2](expanded/README.md) | `probtrackx2_gpu` 2602.0 | 共用同一套后验、掩膜和种子。比较脑内路径密度及 waytotal。后验制备时间另列 |
| [FreeSurfer 六项](../fsgpu_1213/README.md) | SynthStrip、SynthMorph、WMH-SynthSeg、SynthSeg、SynthSeg 加皮层分区、SynthSR | 原模型及官方脚本。检查输入摘要、设备、实际三维卷积和输出摘要。跨机只报告精度 |
| [117 帧扩散](pipeline117/README.md) | 原版 SynthStrip、EDDY 和 MMORF 用 GPU，其余原版工具按实际设备执行 | TBSS 比较独立全流程。MMORF 与 TBSS 共享原生空间图，单列非线性计算及配准段时间 |
| [VBM](expanded/README.md) | 原版 GPU SynthStrip 加 CPU FAST、FLIRT、FNIRT 等 | 从 T1w 至调制灰质，分别记录步骤实耗和 GPU 排队，按混合流程汇总 |

## 软件与资源

使用项目主页 Conda 环境运行 FNIT。原软件需要独立合法安装，仅在评估时指定路径。保持默认浮点精度，不启用半精度。使用 [FSL 官方 Linux 软件源](https://fsl.fmrib.ox.ac.uk/fsldownloads/fslconda/public/linux-64/) 的固定包，核对文件大小、压缩包与程序 SHA-256。以下散列针对压缩包。CUDA 运行库和原软件本身不随仓库发布。

| 包文件 | 字节数 | SHA-256 |
|---|---:|---|
| fsl-mmorf-cuda-1.0.1-h09ddff3_2.conda | 1649924 | `7f9897a71a493dd289bf841513a852f194d0e894d9baa994c19dff4731773078` |
| fsl-eddy-cuda-2602.0-h1a432fe_2.conda | 112307341 | `578ab128353f240284a726323b41197a6908e6f3ffbf1fb055f58455e81e20d3` |
| fsl-fdt-cuda-2603.0-h14d3cd9_2.conda | 2274433 | `d10122ee3ef63a78794b98d8dacf981bbe3f701fd98fd79569bf76b8f0aa7342` |
| fsl-ptx2-cuda-2602.0-h0f4d6b5_0.conda | 4561050 | `4d1d504aed199045f2be1414c6ff17bad63c1ad93c42e8dd9610a76a1eb2276f` |

[FSL MMORF 说明](https://fsl.fmrib.ox.ac.uk/fsl/docs/registration/mmorf.html)说明通用启动器会在找不到适用 CUDA 环境时选择 CPU。当前入口校验 GPU 二进制本身。早期 FSL 6.0.7.4 的复现实验曾把 GPU 程序命名为 `mmorf`，该协议只接收与当时 GPU 程序散列相符的文件。

## 单项或分组复测

示例在仓库根目录执行。标准数据清单及准备方法见[主说明](README.md)。`DATA` 传入同一份只读标准队列，`OUT` 为本次独立输出目录。令 CUDA 可见卡编号对应物理 H200。GPU 锁仅协调本机采用相同锁的作业，其他进程仍可能影响耗时。

```bash
export PYTHONPATH="$PWD/src:$PWD"
export PATH="$FSLDIR/bin:$PATH"
export FNIT_MMORF_CUDA="$FSLDIR/bin/mmorf_cuda"
export CUDA_VISIBLE_DEVICES=0
export FNIT_GPU_INDEX="$CUDA_VISIBLE_DEVICES"
export FNIT_BENCH_GPU_LOCK="/tmp/fnit-gpu-$FNIT_GPU_INDEX.lock"
export DATA=/path/to/standard_v1
export OUT="$(mktemp -d)"

# 一人一个函数，标准组的缩减输入用于快速核对
bash validation/standard/benchmark.sh --function FNIT_mmorf --subject sub-01

# 独立四人同时评估两个函数，指定 --function mmorf 或 eddy 可只跑其中一项
python -m validation.standard.independent.run --runs "$OUT/independent"

# 对已经完成全脑 FNIT 计时并留有逐人回执的队列，重新运行原版和评分
python -m validation.standard.expanded.score_tracking_gpu \
  --task bedpostx --posterior /path/to/whole --paths /path/to/paths \
  --out "$OUT/whole" --cases 1
```

`--posterior` 下每人包含 `inputs.json`、`input/` 和 `fnit/receipt.json` 及相应后验。若改成 `--task probtrackx2`，还会从 `--paths` 读取全脑追踪的环境记录、每人种子、FNIT 密度图及其计时回执。省略 `--cases` 处理 1 至 10 号。每人单独写入 `paired.json`，含输入与输出摘要、计时、设备证据、评分和耗时比。失败时检查日志，用新目录重试。

Python 可用同一入口。参数与命令行一致。

```python
import os
import subprocess

# 对一名参与者执行标准组的 MMORF 配对
benchmark_command = [
    "bash", "validation/standard/benchmark.sh",
    "--data", os.environ["DATA"], "--function", "FNIT_mmorf",
    "--subject", "sub-01",
]
subprocess.run(benchmark_command, check=True)
```

### VBM 的混合设备参考

在独立参考环境预先安装 [FreeSurfer 8.2.0 SynthStrip](https://surfer.nmr.mgh.harvard.edu/docs/synthstrip/)、可用 CUDA 的 PyTorch、FreeSurfer 所需的 Python 包以及 FSL。按 [VBM 参数说明](expanded/README.md)设置各项路径。`fsenv` 指向本机可信的 FreeSurfer 环境脚本，内部提供 `FREESURFER_HOME`。本例使用另一个可运行官方 SynthStrip 脚本的 Python 解释器。下方路径替换为本机实际安装位置。

```bash
# 只为独立的原软件进程选择 Python 解释器、扩展包和一张物理显卡。
export FNIT_FS_GPU_PYTHON=/path/to/cuda-python/bin/python
export FNIT_FS_GPU_PATH="/path/to/extra/packages:$FREESURFER_HOME/python/packages"
export FNIT_GPU_INDEX=0
python -m validation.standard.expanded.vbm_native \
  --subject sub-09 --data "$DATA" --template "$GM_TEMPLATE" --refmask "$GM_MASK" \
  --fsl "$FSLDIR" --fast "$FAST_BINARY" --fsenv "$FS_SETUP" --out "$OUT/vbm-native"
```

参考端使用原始 T1w 和 `synthstrip.1.pt`，直接调用官方 `mri_synthstrip -g`。脚本在 `strip.json` 中保存 GPU 进程的显存采样、执行用时和排队时间。脱颅完成后立即释放设备锁，再独立执行 FAST、FLIRT、FNIRT 和 fslmaths。FAST 允许来自单独的 FSL 前缀。最终 `reference.json` 保存五个进程的实际命令、耗时及 14 个输出摘要，总时间按五项命令耗时相加。独立评分核对两端权重、共同输入和 13 对科研图像，额外核验原版配准系数。

## 读结果

以同一参与者、同一输入、同一协议且两端验证通过为一对。时间比为原软件实耗除以 FNIT 实耗，按人取中位数。大于 1 表示 FNIT 用时短。进程排队不计入运算，独立原软件进程的启动与输出保留在计时中。显存采样只反映采样时刻。仅原版完成、仅候选完成、运行失败和未评分的样本均不进入配对统计。

每项的输入定义、模型、原版命令、参考文献和逐例核验方法见表中链接。原始时钟、命令和日志可能含本地路径，应留在受控目录。发布时仅导出脱敏后的统计值和代码标识。

## 2026-12-13 同机复核

以下为共享 H200 的阶段性配对，按协议保留当次分母。MMORF 在同一张卡上重新运行两端。其余项目复核了既有同机 FNIT 的计时、输入及输出，再执行官方 GPU 程序。跨人时间与耗时比均取中位数。

| 协议 | 已验收 | 官方 GPU 秒 | FNIT 秒 | 逐人耗时比 | 准确性 |
|---|---:|---:|---:|---:|---|
| [MMORF 原网格五级 SCG](../mmorf/ds000114-gpu.csv) | 标准 10/10 | 188.583 | 5.498 | 32.95× | 前景位移均距 0.013191 mm，Jacobian r 0.986373 |
| [MMORF 原网格五级 SCG](../mmorf/ds003138-gpu.csv) | 独立 4/4 | 215.008 | 5.860 | 38.07× | 前景位移均距 0.013387 mm，Jacobian r 0.991070 |
| [ProbtrackX2 全脑](expanded/probtrackx2-gpu.json) | 标准 10/10 | 2.842 | 1.064 | 2.55× | 路径密度 r 中位数 0.999881 |
| [EDDY 52 帧](../../docs/eddy/one_20261213/cuda_progress.json) | 原十人 1/10 | 756.188 | 29.374 | 25.74× | 脑内 MAE 1.947327，r 0.996058，异常切片 Dice 0.8571 |
| [EDDY 52 帧](../../docs/eddy/one_20261213/cuda_progress.json) | 独立 4/4 | 682.183 | 21.447 | 28.23× | 脑内 MAE 1.067492，r 0.998323，异常切片 Dice 0.6916 |
| [BEDPOSTX 全脑短链](expanded/bedpostx-gpu.csv) | 标准 10/10 | 27.645 | 22.179 | 1.18× | 2,434,733 个脑内体素，逐人 f1、f2 相关系数中位数分别为 0.9561 和 0.5658 |
| [SynthSeg](../fsgpu_1213/README.md) | 标准 10/10 | 36.219 | 3.923 | 10.15× | 标签 Dice 0.99993767 |
| [SynthSegPlus](../fsgpu_1213/README.md) | 标准 10/10 | 43.826 | 3.515 | 12.45× | 联合标签 Dice 0.99965909 |
| [SynthStrip](../fsgpu_1213/README.md) | 标准 10/10 | 9.252 | 1.567 | 5.95× | 脑掩膜 Dice 0.99999168 |
| [SynthMorph](../fsgpu_1213/README.md) | 标准 10/10 | 12.882 | 1.863 | 6.73× | 仿射后影像 r 0.99878641 |
| [SynthSR](../fsgpu_1213/README.md) | 标准 10/10 | 18.142 | 6.398 | 2.80× | 强度 MAE 0.00306317 |

[十人 VBM 混合流程](expanded/README.md)的原版和 FNIT 用时中位数为 399.411 和 18.892 秒，逐人耗时比中位数 22.08 倍。调制灰质脑内 r 为 0.997368。

BEDPOSTX 十人中 8 人 FNIT 用时较短。原版拆分、GPU 拟合、合并和生成方向图的分段用时中位数分别为 2.56、20.99、3.98 秒。第二纤维分数的一致性仍较低。EDDY 官方程序包含在主机端执行的壳间配准，表中保留该段耗时。单例会受到共享负载及程序启动的影响，不能作为十人组的速度结论。
