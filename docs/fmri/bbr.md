# EPI→T1 边界配准（BBR）

## 功能简介

`register_bbr` 将一张 3D EPI 参考影像配准到同被试的 3D T1。函数在 T1 白质边界的内外各 2 mm 处采样 EPI 强度，优化 6 自由度刚体变换。边界目标采用 FSL FLIRT 的有符号 `tanh` 代价；无场图时不估计或校正 EPI 畸变。[FSL BBR 说明](https://fsl.fmrib.ox.ac.uk/fsl/docs/registration/flirt/bbr.html)解释了白质边界与 EPI 灰白质强度对比的要求；[epi_reg 说明](https://fsl.fmrib.ox.ac.uk/fsl/docs/registration/epi_reg.html)列出 T1、去颅骨 T1、白质分割等输入。

## Python 调用、输入输出与参数

| 参数 | 作用 |
|---|---|
| `epi` | 待配准的 **3D** EPI/SBRef NIfTI 路径或 NiBabel 影像；不接收 4D BOLD。输出变换的起点。 |
| `t1` | 同被试的 **3D** T1 NIfTI 路径或 NiBabel 影像；定义输出网格。建议先用 FNIT SynthStrip 去颅骨。 |
| `wmseg` | T1 网格的 3D 白质二值分割；形状及 affine 须与 `t1` 一致。可用 FNIT `TorchFAST` 的白质部分容积图 `pve_wm≥0.5` 生成。 |
| `init` | 可选的 EPI→T1、**FLIRT scaled-mm** 4×4 初始矩阵，可传文本文件路径或 NumPy 数组。`None` 时调用现有 FNIT `TorchFLIRT` 6 自由度 normmi 求初始矩阵，此时 `epi`、`t1` 必须是文件路径。 |
| `device` | `"cuda:0"`、`"cpu"` 等 PyTorch 设备；`None` 时优先 CUDA。GPU 默认允许 TF32，未使用 float16。 |
| `grid_search` | 默认 `True`，执行官方 `bbr.sch` 的粗网格与微网格。`False` 跳过两轮网格，仅在已有初始化附近优化；用于明确限定的调用，默认 benchmark 不关闭。 |
| `execution` | 默认 `"auto"`。CUDA 使用[快速 FLIRT 初始化](../flirt/README.md)和批量 BBR，旧参数 `"batched"` 和 `"reference"` 在 CUDA 上也使用该实现。CPU 默认使用 `"batched"`，可设为 `"reference"` 逐项求值。显式指定 `"cuda_fast"` 要求 CUDA。 |
| `candidate_batch_size` | 独立候选每批上限，默认 128；程序再按边界点数量限制块大小。减小只影响内存与执行方式，不缩小搜索范围。 |

### 返回值与文件

`register_bbr` 返回 `BBRResult`。保存前先创建输出目录，`save` 会覆盖同名文件。

| 属性或方法 | 类型与含义 |
|---|---|
| `moved` | 3D float32 NiBabel NIfTI 影像，强度来自 EPI，形状、体素大小和空间取自 T1。 |
| `matrix` | NumPy 4×4 矩阵，EPI→T1，FLIRT scaled-mm 坐标。可交给支持 FLIRT `.mat` 的 FNIT 重采样函数。 |
| `moving_to_fixed_world` | NumPy 4×4 矩阵，EPI→T1，使用 RAS 世界坐标，单位为毫米。 |
| `initial_cost`、`final_cost` | 在同一组白质边界采样点上计算的初始和最终代价。比较同一输入时，数值越小表示目标函数越优。 |
| `boundary_points` | 白质边界点总数，粗搜索和细搜索分别每 200 点和每 2 点抽取一个点。 |
| `runtime_seconds` | 从进入函数到返回结果的墙钟秒数，包含自动初始化，另行调用 `save` 的耗时单独计算。 |
| `phase_timings` | 字典，`initial_flirt`、`boundary_preparation`、`coarse_bbr`、`local_bbr`、`final_resampling` 分别记录初值、边界准备、粗搜索、细搜索和重采样的秒数。 |
| `cost_evaluations`、`phase_cost_evaluations` | 总代价求值次数和粗、细两级各自的求值次数字典。总数还包括起始和最终矩阵的求值。 |
| `host_result_transfers` | 主机读取代价的次数。一次可取回整批候选的代价，逐次优化时一次读取一个值。 |
| `save(output=..., omat=...)` | `output` 写入配准后的 3D EPI，`omat` 写入 4 行 4 列的 FLIRT 文本矩阵。省略任一参数时跳过对应文件。 |

### 用例一　自动初始化后做 BBR

对 fMRI 可用运动校正后的平均 EPI 或 SBRef。对 DWI 可用同被试的三维 b=0 参考图。函数只估计这张参考图到 T1 的变换。对整段 BOLD 重采样时，应将 BBR 与每帧的运动矩阵、后续空间变换组合后一次完成。

```python
from pathlib import Path
from fnit import register_bbr

reference_epi_path = Path("example_func.nii.gz")      # 单张 3D EPI
anatomical_t1_path = Path("T1_brain.nii.gz")          # 同被试去颅骨 T1
white_matter_mask_path = Path("T1_wmseg.nii.gz")      # T1 网格的白质二值掩膜
output_directory = Path("bbr_results")
output_directory.mkdir(parents=True, exist_ok=True)

registration_result = register_bbr(
    epi=reference_epi_path,
    t1=anatomical_t1_path,
    wmseg=white_matter_mask_path,
    init=None,                        # 先估计 6 自由度 NormMI 刚体初值
    device="cuda:0",                  # 使用第一块可见 GPU
    grid_search=True,                 # 保留两轮候选网格和局部优化
    candidate_batch_size=128,         # 显存紧张时减小候选批量
)
registration_result.save(
    output=output_directory / "example_func2T1.nii.gz",
    omat=output_directory / "example_func2T1.mat",
)
print(registration_result.phase_timings)
print(registration_result.initial_cost, registration_result.final_cost)
```

### 用例二　固定初值和白质掩膜，仅比较 BBR

沿用上例的文件路径。`init.mat` 必须对应这对 EPI 和 T1。初值、掩膜及输入影像相同，才能将运行时间和结果差异归于 BBR。

```python
fixed_initialization_result = register_bbr(
    epi=reference_epi_path, t1=anatomical_t1_path, wmseg=white_matter_mask_path,
    init="init.mat",                  # 读取已有的 EPI→T1 FLIRT 矩阵
    device="cuda:0",
)
fixed_initialization_result.save(
    output=output_directory / "fixed_init_epi_in_T1.nii.gz",
    omat=output_directory / "fixed_init_epi_to_T1.mat",
)
```

去颅骨、白质分割、场图或梯度畸变校正、T1→MNI 非线性配准均在此函数之外完成。

## 命令行调用

只做 BBR 时可以在终端运行 Python 入口。以下命令沿用同一初值并在当前目录写入影像和矩阵。

```bash
python - <<'PY'
from fnit import register_bbr

result = register_bbr(
    epi="example_func.nii.gz", t1="T1_brain.nii.gz", wmseg="T1_wmseg.nii.gz",
    init="init.mat", device="cuda:0",
)
result.save(output="fnit_epi_in_T1.nii.gz", omat="fnit_epi_to_T1.mat")
PY
```

完整 BIDS 体积流程使用 [`fnit-fmri volume`](README.md#3-命令行调用)。下例自动生成 EPI 参考图和白质分割，在 GPU 上默认使用快速 FLIRT 初始化和批量 BBR。

```bash
fnit-fmri volume --bids-root /data/bids --derivatives-root /data/derivatives/fnit \
  --subject 01 --task rest --mni-template /data/MNI_T1w.nii.gz \
  --device cuda:0
```

<a id="官方同输入命令"></a>

## 原软件调用

以下 FSL 命令仅用于独立对照。比较 BBR 时，两侧读取同一个 `T1_wmseg.nii.gz` 和 `init.mat`，只计最后一条命令。比较自动初始化与 BBR 的总时间时，FSL 计入两条 `flirt` 命令，FNIT 传 `init=None`。白质分割单独计时。

```bash
# 已有同一白质掩膜时跳过这两步，避免覆盖原文件
fast -o t1_fast T1_brain.nii.gz
fslmaths t1_fast_pve_2 -thr 0.5 -bin T1_wmseg.nii.gz
# 已有同一初值时跳过这一条
flirt -in example_func.nii.gz -ref T1_brain.nii.gz \
  -dof 6 -cost normmi -omat init.mat
# 仅做无场图 BBR
flirt -in example_func.nii.gz -ref T1_brain.nii.gz \
  -dof 6 -cost bbr -wmseg T1_wmseg.nii.gz \
  -init init.mat -schedule "$FSLDIR/etc/flirtsch/bbr.sch" \
  -omat fsl_epi_to_T1.mat -out fsl_epi_in_T1.nii.gz
```

官方 [FLIRT BBR](https://fsl.fmrib.ox.ac.uk/fsl/docs/registration/flirt/bbr.html)使用白质边界法线两侧的 EPI 强度，默认采样距离为 2 mm。当前实现按对应官方源码修正：

- 按 radiological storage、x 轴最快的顺序生成边界点，因此 `bbrstep=200` 与官方抽取同一类子集；2 mm 白质平滑采用官方核半径、零填充及逐偏移 float32 舍入，法线用 27 点加权梯度。
- 输入采用 FLIRT robust clamp 与强制 1 mm 级别的 blur 行为。成本插值使用 zero-valued corner，坐标、灰白质强度比、有符号 `tanh` 与归约保留官方对应精度；矩阵转换使用 header `pixdim`。
- 粗搜索包括 qform/sform 与已给初始矩阵两个起点、每个起点 729 个候选；之后按源 `Brent→Powell→Brent` 局部优化，再执行 729 个微网格候选和细级优化。保留网格枚举顺序、浮点参数解析和稳定的最小值选择。
- 输出复用 FNIT FLIRT 的三线性采样、边缘背景及 header 规则，避免另一套逐 slab 输出代码。

未降低 iteration、搜索范围或分辨率。Brent/Powell 存在前后依赖，局部优化仍需主机控制；候选批量化不改变这一依赖。官方 MISCMATHS 原源码的独立编译 oracle 用于单元测试，不是 FNIT 运行依赖。当前与官方是否数值一致以以下真实数据配对为准。

## 最新真实数据精度、耗时与脑图

### 2026-12-13 单卡 H200 默认调用

默认调用只指定 CUDA 设备，省略 `execution`。FNIT 为 12 月 13 日预热一次后的三次 API 耗时中位数，包含文件读写和 CUDA 同步。复用 12 月 12 日同一输入的 FSL 计时，每项三次取中位数。新版每轮的影像和矩阵均与前一版快速法的输出逐字节相同，因此沿用原配对精度。RMS₈₀ 是半径 80 mm 球内的变换均方根位移。

| 任务 | 组 | FSL 秒 | 默认 FNIT 秒 | 加速比 | RMS₈₀ mm | Pearson r | 相对 RMSE |
|---|:---:|---:|---:|---:|---:|---:|---:|
| 固定初值 BBR | A | 35.729 | 0.271 | 131.70× | 0.0025 | 0.9999980 | 0.186% |
| 固定初值 BBR | B | 37.637 | 0.336 | 111.90× | 0.0332 | 0.9999819 | 0.569% |
| FLIRT → BBR | A | 43.638 | 0.867 | 50.35× | 0.0524 | 0.9999756 | 0.650% |
| FLIRT → BBR | B | 45.859 | 0.956 | 47.97× | 0.0221 | 0.9999851 | 0.517% |

固定初值时，两边共用同一张白质掩膜与初值矩阵。串联时各自从平均 EPI 和 T1 开始，不共享初值。12 月 12 日 A 组原生单次分步用时为初配准 7.740 秒、BBR 35.899 秒。FNIT 同次测试的初配准为 0.643 秒，全程含保存为 0.929 秒。白质分割和 EPI 畸变校正均未计入。

[原生与 FNIT 的分步用时、输入来源和复测方法](../../validation/linear_registration/README.md) · [默认调用记录与哈希](../../validation/linear_registration/h200_default.json) · [前一版配对记录](../../validation/linear_registration/h200.json)。12 月 12 日 A 组另测每次启动 Python 的完整进程，六个任务均低于 10×。建议在同一进程连续处理多例。

![A 组六项匹配轴位切片，依次为 FSL、FNIT 与绝对差值](../../validation/linear_registration/comparison.png)

<!-- end-h200-linear -->

<a id="真实-ukb-数据对照"></a>

### 历史基准（2026 年 10 月）

[完整 CPU 官方 benchmark](bbr_CPU_BENCHMARK_20261004.md)使用同一真实 EPI/T1/WM/init、完整默认搜索、1/8 线程与首次/热调用。生产 v4 完整矩阵、影像、header、边界与求值次数和冻结主仓库逐位相同；首次 API＋保存为 18.828/18.464 s。31 项功能门槛及六项官方完整重测通过，此前官方完整进程为 40.817/40.589 s；GPU ABBA 的 36 次完整 API、18 组精确比较及实际时钟/显存聚合均已完成。MCFLIRT 独立 v5 候选中的 BBR 两份模块保持 v4 SHA，BBR 1/8 首次和热完整输出继续逐位相同，最新共享 CPU 观察另列在专页。下面保留 2026-10-01 的 CUDA 实测，计时与来源分别记录。

2026-10-01 在共享 H100 PCIe 上，用一例真实 UKB 静息态 EPI 参考影像及同被试去颅骨 T1 比较。FSL 6.0.7.22 BBR 已重新运行，实际二进制子进程退出 0，矩阵、影像及 header 与固定参照逐位一致；安装包装器返回的 255 单独保留。两侧不做 GDC 或 B0 畸变校正。

#### 相同初始化与白质掩膜

固定完全相同的 FSL normmi **初始**矩阵与 FSL FAST 白质分割。矩阵误差是在 T1 脑内点上计算 T1→EPI 逆变换的坐标距离；影像 r/MAE/RMSE 在 T1 脑内计算，强度单位为原 EPI 值。

| 指标 | 修改前 `7952b33` | 10 月批量融合路径 |
|---|---:|---:|
| 首次 / 热调用 | 11.156 / 10.860 s | 3.581 / 1.409 s |
| 峰值 allocated / reserved | 0.060 / 0.080 GB | 0.844 / 1.103 GB |
| 逆变换位移 mean / median / p95 / RMS | 0.09056 / 0.09206 / 0.14117 / 0.09619 mm | 0.00242 / 0.00240 / 0.00400 / 0.00260 mm |
| 影像 Pearson r | 0.99966894 | 0.99999970 |
| 影像 MAE / RMSE | 87.097 / 167.529 | 2.646 / 5.014 |
| 成本求值次数 | 1754 | 2604 |

当前初始/最终成本为 0.4562233 / 0.3413588；官方最终矩阵代入**当前 FNIT 成本**为 0.3413580。修改前与当前边界/成本不同，不把两个版本的代价值直接相减。当前 schedule 补全后求值次数增加；速度提升来自独立候选批量化、缓存和融合采样，未删减搜索。修正后的非融合张量路径耗时 11.523 s、峰值分配 8.005 GB；其矩阵文件、影像、header、affine、缩放与融合结果逐位一致。

本轮 FSL BBR CPU 命令为 45.093 s，包含输入读写、启动及只记录 exec/exit 的追踪；FNIT 函数钟包含影像 ArrayProxy 读入/解压及 CPU 结果转换，排除最终写盘。GPU 与 CPU 均共享，计时边界也不同，不能据此发布稳定 CPU/GPU 加速倍数。“首次”是进程首个函数调用，CUDA 初始化已完成，未清空 Triton 磁盘缓存。

#### FNIT FAST＋FLIRT＋BBR 完整配准链

同一 T1 重新生成 FNIT 白质分割和 FNIT 6-DOF normmi 初始化，再执行 BBR；精度参照仍为官方 FAST/init/BBR 结果。

| 指标 | 修改前 | 10 月版本 |
|---|---:|---:|
| 首次 / 热调用 | 17.507 / 14.962 s | 6.932 / 5.072 s |
| 最终位移 median / p95 / RMS | 0.10059 / 0.15916 / 0.10645 mm | 0.06707 / 0.10897 / 0.07203 mm |
| 影像 Pearson r | 0.9995740 | 0.9997382 |
| 影像 MAE / RMSE | 98.212 / 190.026 | 80.034 / 148.914 |
| 峰值 allocated / reserved | 1.360 / 1.904 GB | 1.360 / 1.904 GB |

当前热调用中 FAST 为 1.329 s，初始 FLIRT 为 2.738 s，BBR 函数为 0.999 s。BBR 的阶段钟为边界准备 0.180 s、粗级搜索与优化 0.208 s、细级搜索与优化 0.551 s、最终采样 0.059 s；已显式提供初始化，函数内初始化钟仅计入读取。阶段钟采用 CPU wall，无额外 GPU fence，不能与包含它们的总钟再次相加。

#### GPU profile 与回归门槛

profile 独立运行，插桩时间不进入上面的速度表。

| 完整 BBR profile | 修改前 | 10 月版本 |
|---|---:|---:|
| CUDA kernels | 53,672 | 2,163 |
| `cudaStreamSynchronize` | 5,289 | 463 |
| H2D / D2H 事件 | 3,523 / 1,766 | 473 / 426 |
| CUDA 张量转 Python float | 1,754 | 2 |

剩余 D2H 主要用于有依赖的 Brent/Powell 主机分支；每次候选批次只返回成本向量。整张 GPU 的热调用平均利用率为 97.4% / 89.0%，包含其他作业，不能解释为 FNIT 自身利用率。报告保留完整链的 profile、所有阶段及环境。旧工具对两个单矩阵调用各把 `len(4×4)` 记为 4，共多计 6；当前成本次数采用 `BBRResult.cost_evaluations`，原测量哈希和计数更正注释保留。

回归测试覆盖官方 MISCMATHS Brent/Powell trial trace、边界/平滑/插值，以及真实 NIfTI 常见的 Fortran 布局。融合 kernel 前将驻留影像转换为连续布局；此前按 C 顺序误读 Fortran 数据的错误候选已排除。配对冷/热/profile 产物逐位一致；与 FSL 仍有上表所列误差。这是一例不含畸变校正的对照，不能验证 fieldmap BBR 或外推其他采集。匿名汇总与源码哈希见 [当前配准报告](../../validation/fmri/registration_gpu.current.public.json)。

10 月的完整 490 帧空间输出图见[volume 精度与脑图](README.md#latest-real-benchmark)。图中还包含运动校正及后续空间变换的影响。

## 最近版本与 benchmark 记录

| 版本/记录 | 变化与报告 |
|---|---|
| 2026-12-13 CUDA 默认路径 | 省略执行选项即可使用快速初值和融合边界搜索，移除旧 CUDA 逐项求值分支。保留 CPU 批量与逐项执行。上表列出 12 月 12 日同一快速算法的实测。 |
| 2026-12-12 CUDA BBR | 在 GPU 上平滑白质掩膜并保留边界点，单次刚体求值简化为三轴旋转，保留逐步舍入和两轮网格。新增可选 `cuda_fast` 自动初值。 |
| 2026-10-04 CPU v2 | CPU 专属有序平滑/成本，完整默认结果与 `cc940273` 逐位相同；完整 CPU 1/8 时钟接近官方，性能验收未完成，见[CPU 报告](bbr_CPU_BENCHMARK_20261004.md)。 |
| 2026-10-02 文档整理 | 保留当前参数、原命令、官方剩余误差与 CPU/reference；清理已替代路径的迁移说明，算法不变。 |
| 2026-10-01 批量融合路径 | 补齐原 schedule，独立候选分批和融合采样；与修正后张量路径的矩阵/影像/header 逐位相同，对 FSL 仍有上表误差，见[配准报告](../../validation/fmri/registration_gpu.current.public.json)。 |
| `7952b33` | 修改前真实配对基线，保留同一报告中的源码哈希、计数更正和完整链指标。 |

## 参考文献与原实现

- FSL FLIRT 源码：[`flirt`](https://git.fmrib.ox.ac.uk/fsl/flirt)，重点为 `costfns.cc`、`flirt.cc` 与 `flirtsch/bbr.sch`；核验版本见 [vendor 清单](../../src/fnit/_vendor_fsl/README.md)。
- 优化器：[FSL MISCMATHS](https://git.fmrib.ox.ac.uk/fsl/miscmaths) 的 `optimise.cc`；边界平滑/梯度：[FSL NEWIMAGE](https://git.fmrib.ox.ac.uk/fsl/newimage)。
- Greve DN, Fischl B. *Accurate and robust brain image alignment using boundary-based registration*. NeuroImage 48(1):63–72, 2009. [doi:10.1016/j.neuroimage.2009.06.060](https://pubmed.ncbi.nlm.nih.gov/19573611/)。
