# FNIT_mcflirt

> 统一 Python 入口：[`FNIT_mcflirt`](../API_REFERENCE.md)，从 `fnit` 导入。下文配置、结果类型和细分算子保留高级兼容接口。

| 项目 | 内容 |
|---|---|
| 输入 | 4D BOLD与可选同网格SBRef |
| 输出 | 逐帧刚体矩阵、运动参数与可选校正序列。启用 `meanvol` 时还可保存三维运动校正均值 EPI。 |
| 对应原软件 | FSL mcflirt三阶段NCC路径 |
| Python / CLI | TorchMCFLIRT / fnit mcflirt、fnit-mcflirt |
| CPU / GPU | CPU或CUDA；复用FNIT FLIRT核心 |

## 1. 功能简介

`TorchMCFLIRT`为每帧BOLD估计到参考图的六自由度刚体变换，再按需要生成同参考网格的校正序列。默认8/4/4mm三个阶段，NCC代价和原程序的逐帧初始化顺序保留。生产不启动FSL。

一帧 EPI 可以作为整段扫描的运动参考。若希望使用整段扫描共同估计参考，启用 `meanvol=True`。第一遍把各帧配准到中间帧或指定的同网格参考。随后按第一遍矩阵将原始各帧三线性重采样到输入网格，并按采集顺序以 float32 求均值。第二遍以该均值为参考，重新估计每个原始帧的运动。最终校正图用第二遍矩阵直接重采样原始 BOLD。两遍采用相同的 `stages` 和 `stage_iterations`。

在 CUDA 上，GPU 默认在同一内核完成刚体参数搜索、三线性采样和 NCC 计算。8 mm 阶段从中间帧向两个方向分别传递初值，外部参考则从第一帧开始。与原程序一致，末帧从单位矩阵开始。两个 4 mm 阶段中，各帧只依赖该帧上一阶段的结果，可以并行计算。最终三线性重采样按批处理，最终三阶样条仍用专用的 PyTorch 采样器。

PyTorch 分配张量并在当前 CUDA 流上执行。首次使用每张卡时通过项目 [Conda 环境](../../environment.yml)中的 CUDA NVRTC 编译[内核](../../src/fnit/mcflirt/_motion_kernels.py)，同一进程后续调用复用已编译的代码。每次运行独立保存图像和搜索状态。坐标、插值和强度累加使用 FP32，刚体矩阵使用 FP64。NCC 按 NEWIMAGE 的顺序累加体素、行和层的权重，仅在舍入结果相同时合并连续的单位权重。

CPU 继续使用 Numba 逐行采样和有序归约，样条采用双精度累加并在每轴前滤波后舍入。浮点运算顺序可能改变搜索分支，CPU 和 CUDA 的矩阵、NCC 计算次数及校正图可能略有差异。[CPU 历史回归记录](CPU_BENCHMARK_20261004.md)

## 2. Python 调用

```python
from fnit import FNIT_mcflirt

input_bold_path = "/data/sub-01_task-rest_bold.nii.gz"  # 完整4D原始BOLD
reference_image_path = "/data/sub-01_task-rest_sbref.nii.gz"  # 同网格3D SBRef
corrected_output_prefix = "/data/motion/prefiltered_func_data_mcf"  # 输出文件前缀
motion_result = FNIT_mcflirt(device="cuda:0").run(
    input_bold=input_bold_path, reference=reference_image_path,
    output=corrected_output_prefix, mats=True, plots=True,
    interpolation="spline",  # 连续BOLD的最终三阶样条
)
```

### 在 CUDA 上使用中间帧校正

下例使用中间帧作参考，对整段 BOLD 执行一次三阶段估计。示例与下方 FSL 命令都使用未压缩的 `.nii` 文件。

```python
from fnit import FNIT_mcflirt

input_bold_path = "rest_bold.nii"             # 四维原始 BOLD，最后一维为时间
corrected_bold_path = "motion/rest_mcf.nii"   # 保留原始 TR 和空间网格
motion_result = FNIT_mcflirt(device="cuda:0").run(
    input_bold=input_bold_path,
    output=corrected_bold_path,
    mats=True,                                # 每帧一个 input→reference 变换
    plots=True,                               # 六列旋转和平移参数
)
frame_to_reference_matrices = motion_result.matrices  # (T, 4, 4)，FSL scaled-mm
motion_parameters = motion_result.parameters          # (T, 6)，弧度与毫米
```

GPU 实现在 Linux CUDA 环境运行，要求 NVRTC 支持目标 GPU。单次上传 BOLD 的预算为 4 GiB 与当前空闲显存四分之一中的较小值。整段能放下时复用 GPU 上的序列，较长的序列自动分块上传。NCC 工作区按 4 GiB 预算独立分块。8 mm 阶段在块间延续逐帧初值，双遍模式按采集顺序累加全部帧的均值。分块只限制 GPU 工作集，主机仍需容纳完整输入和请求的输出。单帧和基本工作区仍需能放入显存。如需使用 CPU，可指定 `device="cpu"`。

### 输入数据格式

BOLD 为 `(X, Y, Z, T)` 的四维 NIfTI 文件或 nibabel 影像，`T` 为采集帧数。可选的 `reference` 是与 BOLD 空间形状和 affine 一致的三维影像。省略时以第 `T//2` 帧为初始参考，帧编号从 0 开始。运动估计使用三线性采样和归一化相关系数（NCC）。最终校正序列可选三线性或三阶样条插值。

### 输入参数

| 参数 | 必需 | 类型 | 默认值 | 含义 |
|---|---|---|---|---|
| `device` | 否 | str / torch.device / None | `None` | 计算设备；显式 CUDA 不可用时报错。 |
| `fast_cuda` | 否 | bool / None | `None` | 仅兼容已有调用。CUDA 上省略、传 `True` 或 `False` 都执行同一融合搜索。在 CPU 上指定 `True` 会报错。 |
| `input_bold` | 是 | 路径 / NIfTI | 无 | 完整(X,Y,Z,T) BOLD。 |
| `reference` | 否 | 路径 / NIfTI / None | `None` | 参考图；决定输出空间、shape、affine。 |
| `meanvol` | 否 | bool | `False` | `True` 时使用第一遍校正后的均值 EPI 作为第二遍参考，返回第二遍矩阵。指定 `output` 时同时写出 `_mean_reg` 影像，扩展名与校正图一致。 |
| `stages` | 否 | int | `3` | 1/2/3个8/4/4mm阶段。 |
| `stage_iterations` | 否 | 整数元组 | `(1, 1, 1)` | 各阶段坐标轮回次数；0跳过相应阶段。 |
| `resample` | 否 | bool | `False` | True生成校正图；指定output也会重采样。 |
| `interpolation` | 否 | str | `'linear'` | 最终插值方法；可选范围见本页输入格式。 |
| `output` | 否 | 路径 / None | `None` | 输出文件或前缀。CPU 和 CUDA 都按 `.nii` 写未压缩影像，传前缀或 `.nii.gz` 时写压缩影像。自动创建父目录。 |
| `mats` | 否 | bool | `False` | 保存每帧MAT_####，需output。 |
| `plots` | 否 | bool | `False` | 保存六列rad/mm运动参数，需output。 |
| `overwrite` | 否 | bool | `False` | 是否覆盖已有结果，默认保护原文件。 |
| `rmsrel` | 否 | bool | `False` | 保存相邻帧80mm球体RMS位移。 |
| `rmsabs` | 否 | bool | `False` | 保存相对identity的80mm球体RMS位移。 |

### 输出

```text
motion/
├── prefiltered_func_data_mcf.nii.gz
├── prefiltered_func_data_mcf.par       # plots=True
└── prefiltered_func_data_mcf.mat/      # mats=True
    ├── MAT_0000
    └── MAT_0001 ...
```

返回 `MCFLIRTResult`：

| 属性 | 内容 |
|---|---|
| `matrices` | T×4×4 的 NumPy float64 数组，逐帧 input→reference 的 FSL scaled-mm 矩阵。 |
| `parameters` | T×6 数组，依次为三个 Euler 转角（弧度）和三个平移（mm）。平移围绕参考图的强度重心定义，对应原 `.par`。同时启用 `meanvol` 并提供外部参考时，以外部参考的重心为准。 |
| `reference` | 最后一遍配准使用的三维 nibabel 参考图。启用 `meanvol` 时为输入空间的 float32 均值 EPI，形状为 `(X, Y, Z)`。 |
| `corrected` | 未请求重采样时为 `None`；否则为 reference 网格、保留输入时间轴和 TR 的 NIfTI。 |
| `cost_evaluations` | 本次 NCC 目标函数调用总次数。启用 `meanvol` 时合计两遍。 |
| `output_paths` | 已请求的输出文件路径字典；未指定 `output` 时为空字典。 |

若整数 NIfTI 使用非单位斜率或非零截距，读取时已转换成实际强度，校正图使用 float32 保存。未缩放的整数校正图按 NEWIMAGE 的规则向零截断。uint16 输入提升为 int32，uint32、int64 和 uint64 输入提升为 float32，int8 输入写为 uint8，float64 输入保留 float64。均值参考单独以 float32 保存。当前接口处理三维六自由度 Euler 运动、NCC 和 1–3 个优化阶段，要求 z 向视野至少 20 mm。

reference网格和输入时间轴/TR保留；矩阵为每帧input→reference scaled-mm正向变换。rmsrel/rmsabs额外生成相应位移文件及均值，mm。只估计不写盘用output=None,resample=False。

保存四维 `.nii.gz` 时，nibabel 按 NIfTI 顺序写入头信息、扩展和各帧体素。程序按 4 MiB 分块，用最多四个线程压缩，再按原顺序写入同一 gzip 数据流。这只改变压缩字节，不改变解压后的影像值、几何信息或运动参数。

### 使用整段扫描的均值 EPI

```python
from fnit import FNIT_mcflirt

input_bold_path = "sub-01_task-rest_bold.nii.gz"  # 四维原始 BOLD，最后一维为时间
motion_output_prefix = "motion/rest_mcf"          # 目录和文件名前缀
motion_result = FNIT_mcflirt(device="cpu").run(
    input_bold=input_bold_path,
    output=motion_output_prefix,
    meanvol=True,                                # 生成均值，再配准原始各帧
    mats=True,                                   # 保存每个原始帧到均值参考的刚体矩阵
)
mean_epi_image = motion_result.reference         # 三维 float32 nibabel 影像
mean_epi_path = motion_result.output_paths["mean_reg"]
frame_to_mean_transforms = motion_result.matrices  # (T, 4, 4)，FSL scaled-mm 坐标
```

该例生成以下文件。

```text
motion/
├── rest_mcf.nii.gz           # 第二遍校正后的四维 BOLD，保留原 TR 与帧数
├── rest_mcf_mean_reg.nii.gz  # 第一遍构建的三维均值，即第二遍参考
└── rest_mcf.mat/
    ├── MAT_0000              # 第 0 帧到第二遍参考的变换
    └── …                     # 每个时间点一个 4×4 矩阵
```

`output=None, resample=False` 时仍可通过 `motion_result.reference` 和 `motion_result.matrices` 取得均值与矩阵。若首遍提供外部 `reference`，第二遍仍使用生成的均值。最终四维输出保留外部参考的空间头信息，`.par` 中的平移以外部参考强度重心为中心，遵循 FSL 的外部参考约定。

### 只取得运动矩阵

```python
from fnit import FNIT_mcflirt

input_bold_path = "/data/sub-01_task-rest_bold.nii.gz"  # 待估计的全部帧
reference_image_path = "/data/sub-01_task-rest_sbref.nii.gz"  # 同网格参考
motion_estimate = FNIT_mcflirt(device="cuda:0").run(
    input_bold=input_bold_path, reference=reference_image_path,
    resample=False, output=None,  # 返回矩阵，保留原始影像供后续一次重采样
)
frame_to_reference_matrices = motion_estimate.matrices  # T×4×4正向矩阵
motion_parameters_radians_mm = motion_estimate.parameters  # T×6，角度前三列
```

若后续还需畸变或标准空间变换，可组合对应pull链后一次采样，避免先写出中间校正图再反复插值。

### RMS文件和保存类型

同时请求rmsrel/rmsabs时额外写出：

```text
motion/
├── prefiltered_func_data_mcf_rel.rms
├── prefiltered_func_data_mcf_rel_mean.rms
├── prefiltered_func_data_mcf_abs.rms
└── prefiltered_func_data_mcf_abs_mean.rms
```

每帧RMS为mm，均值文件为一个标量。相邻帧RMS与相对identity的RMS含义不同，不能当作同一FD指标。

带强度缩放的整数图像按 float32 输出，避免解码后溢出。无缩放的整数向零截断。uint16提升int32，uint32/int64/uint64提升float32，int8写uint8，float64保留float64。这决定了图像差异的解释，不能一律按float32结果处理。

stage_iterations只由Python暴露，默认(1,1,1)；CLI的-stages仅选择阶段数。指定output必定重采样，即使resample=False。

## 3. 命令行调用

在 CUDA 上保存未压缩校正图、逐帧矩阵和运动参数。

```bash
fnit mcflirt -in rest_bold.nii -out motion/rest_mcf.nii \
  -mats -plots --device cuda:0
```

两遍运动校正及其三维均值参考可由同一条命令生成。

```bash
fnit mcflirt -in sub-01_task-rest_bold.nii.gz -out motion/rest_mcf -meanvol -mats --device cpu
```

```bash
# 将 raw BOLD 配准到 SBRef，最终用样条采样；保存矩阵、参数及两类 RMS。
fnit mcflirt -in sub-01_task-rest_bold.nii.gz \
  -reffile sub-01_task-rest_sbref.nii.gz \
  -out motion/prefiltered_func_data_mcf \
  -mats -plots -rmsrel -rmsabs -spline_final --device cuda:1
```

指定 `-spline_final` 时，CUDA 样条采样器可用 CUDA graph 重放插值运算。禁用 PyTorch 显存缓存时，它直接执行同一组运算。

| CLI 参数 | Python 参数 | 含义 |
|---|---|---|
| `-in / -reffile / -out` | `input_bold / reference / output` | 完整BOLD、3D参考与输出 |
| `-mats / -plots` | `mats / plots` | 矩阵和参数文件 |
| `-meanvol` | `meanvol=True` | 两遍估计并写出三维均值参考 |
| `-rmsrel / -rmsabs` | `rmsrel / rmsabs` | 两种位移指标 |
| `-stages` | `stages` | 1–3阶段 |
| `-spline_final / -trilinear_final` | `interpolation` | spline / linear |
| `--device / --overwrite` | `device / overwrite` | 设备与覆盖 |
| `--fast-cuda` | `fast_cuda=True` | 兼容旧命令，CUDA 上可直接省略。 |

## 4. 原软件调用

以下原版命令与第 3 节的单遍 CUDA 示例使用相同的输入、参考、插值和输出选项。单独指定 `FSLOUTPUTTYPE`，让 FSL 同样写出未压缩影像。

```bash
mkdir -p reference
FSLOUTPUTTYPE=NIFTI mcflirt -in rest_bold.nii -out reference/rest_mcf -mats -plots
```

对应两遍均值参考模式的 FSL 命令如下。使用独立输出目录可保留两套结果作逐帧比较。

```bash
mkdir -p reference
mcflirt -in sub-01_task-rest_bold.nii.gz -out reference/rest_mcf -meanvol -mats
```

FSL 的均值构建、第二遍初始化、最终重采样与参数分解见固定版本的原实现。[MCFLIRT 2111.0 源码](https://git.fmrib.ox.ac.uk/fsl/mcflirt/-/blob/2111.0/mcflirt.cc) · [FSL MCFLIRT 方法说明](https://fsl.fmrib.ox.ac.uk/fsl/docs/registration/mcflirt.html)

对应的原 FSL benchmark 命令：

```bash
mcflirt -in sub-01_task-rest_bold.nii.gz \
  -reffile sub-01_task-rest_sbref.nii.gz \
  -out motion/prefiltered_func_data_mcf \
  -mats -plots -rmsrel -rmsabs -spline_final
```

省略 `-reffile` 使用中间帧；省略 `-spline_final` 使用三线性最终采样。`-mats`、`-plots` 和 RMS 开关只控制文件输出，不改变估计流程。

## 5. 最新精度和运行时间

### 2026-12-20 H200 标准十人复测

[ds000114](https://openneuro.org/datasets/ds000114) 的十人各取一次 ses-test 的 fingerfootlips 任务态 BOLD，共 1,840 帧。两版 FNIT 使用相同的中间帧、三阶段配准和末次三线性重采样。本轮重新计时两版 FNIT，沿用同输入的 FSL 输出和历史耗时。下表按人等权平均，墙钟时间含进程启动、读写和计算，排除等卡和评分。

| 实现 | 墙钟（秒） | 运动校正调用（秒） | 全序列 r | 相对 L2 误差 | FD 平均绝对差（mm） |
|---|---:|---:|---:|---:|---:|
| FSL（历史对照） | 37.455 | — | — | — | — |
| FNIT `ec7663c3` | 5.631 | 2.951 | 0.99999284 | 0.19530% | 0.022753 |
| FNIT `d7f80606` | 5.124 | 2.411 | 0.99999284 | 0.19530% | 0.022753 |

新版在 9/10 次扫描中更快，总耗时减少 9.01%，按总耗时比提速 1.099 倍。FSL 历史耗时为新版的 7.310 倍。两版的十份运动参数文件逐字节一致，FD 按 50 mm 半径计算。

### ON-Harmony 全量对照（历史版本）

[ON-Harmony v2.0.1](https://doi.org/10.18112/openneuro.ds004712.v2.0.1) 共 20 人、165 次访视、184 条静息态序列。此前从 `5355afe0` 到 `669cbe71`，每条平均耗时由 34.615 秒降至 24.985 秒，FSL 为 156.789 秒。相对 FSL 的全序列平均 r 从 0.87154754 升至 0.99999938，低于 0.90 的序列由 29 条降至 0 条。两版的 184 份运动参数文件均一致。

### 2026-12-18 H200 标准十人复测

[ds000114](https://openneuro.org/datasets/ds000114) 的十位参与者各取一次 ses-test 的 fingerfootlips 任务态 BOLD，共 1,840 帧。两版 FNIT 分别读取同一输入，以中间帧为参考，默认三阶段配准，最终三线性重采样。原版独立运行 `mcflirt -in input.nii.gz -out out -mats -plots`。计算每次完整四维图像相对原版的误差，再对十次结果等权平均。

| 实现 | 进程墙钟（秒） | 运动校正调用（秒） | 图像 r | 相对 L2 误差 | FD 平均绝对差（mm） |
|---|---:|---:|---:|---:|---:|
| FSL | 37.455 | — | — | — | — |
| FNIT `5355afe0` | 11.316 | 4.747 | 0.99999284 | 0.19530% | 0.022753 |
| FNIT `669cbe71` | 10.708 | 4.054 | 0.99999284 | 0.19530% | 0.022753 |

进程时间包含启动、加载、计算与写盘，排除等卡及评分。运动校正调用只计 `TorchMCFLIRT.run`，调用前后同步 CUDA。FD 按 50 mm 半径计算。两版的运动参数文件十次均逐字节相同。按配对总耗时计算，新版相对基线提速 1.057 倍，十次中八次更快。标准组输入未带非单位缩放，含缩放整数图像的验证另列在 ON-Harmony 测评中。

### 2026-12-17 ON-Harmony 跨扫描仪验证（仅修复缩放，未加入并行写出）

[ON-Harmony v2.0.1](https://doi.org/10.18112/openneuro.ds004712.v2.0.1) 两名参与者各在 Nottingham Achieva 和 Oxford Prisma 完成一次静息态扫描，共四次 1,780 帧。以各自原始序列的中间帧为参考，使用默认三阶段 NCC 和末次三线性采样。H200 运行 FNIT，独立运行 FSL mcflirt 2111.0，参数为 `-in input.nii.gz -out out -mats -plots`。时间含进程启动和文件读写，不含排队及评分。同一次扫描两边输入的 SHA-256 相同。源目录的一份压缩流截断，使用同发布版本的完整副本并核验 SHA-256 后，两边均重新运行。

| 实现 | 每次扫描平均耗时 | 相对 FSL | 校正图平均 Pearson r | 平均相对 L2 误差 |
|---|---:|---:|---:|---:|
| FSL | 175.63 秒 | 1.00× | — | — |
| FNIT `fecf69c1` | 38.05 秒 | 4.62× | 0.7319461 | 25.0985% |
| FNIT 保留缩放后强度 | 41.83 秒 | 4.20× | 0.9999995 | 0.0878% |

每次扫描将完整四维体素展平计算相关性与相对 L2 误差，再在四次扫描间平均。相对速度为两边总耗时之比。整数图像读入时已应用斜率和截距。旧版再写回 int16，在斜率约为 650.8784 的一次扫描中发生溢出，相关系数降到 −0.072214。改用 float32 后同次相关系数为 0.99999945。四次扫描的运动参数文件在修改前后逐字节相同。与 FSL 相比，半径 80 mm 的平均 RMS 位移差为 0.00765 mm，按 50 mm 半径计算的帧间位移平均绝对差为 0.00806 mm。样本只覆盖两个扫描仪，未评估其他数据集的误差分布。

### 2026-12-13 单卡 H200 默认调用

默认调用只指定 CUDA 设备，省略 `fast_cuda`。FNIT 为 12 月 13 日预热一次后的三次 API 耗时中位数，包含文件读写和 CUDA 同步。复用 12 月 12 日同一输入的 FSL 计时，单遍三次取中位数，双遍一次。新版每轮的影像和矩阵均与前一版快速法的输出逐字节相同，因此沿用原配对精度。RMS₈₀ 是半径 80 mm 球内的变换均方根位移，运动校正取所有帧的均值。

| 任务 | 组 | FSL 秒 | 默认 FNIT 秒 | 加速比 | RMS₈₀ mm | Pearson r | 相对 RMSE |
|---|:---:|---:|---:|---:|---:|---:|---:|
| MCFLIRT 单遍 | A | 23.178 | 0.745 | 31.09× | 0.0130 | 0.9999996 | 0.077% |
| MCFLIRT 单遍 | B | 23.060 | 0.710 | 32.50× | 0.0177 | 0.9999995 | 0.094% |
| MCFLIRT 双遍 | A | 45.707 | 1.523 | 30.02× | 0.0193 | 0.9999989 | 0.130% |

单遍逐帧 RMS₈₀ 的第 95 百分位和最大值在 A 组为 0.0228 和 0.0396 mm，在 B 组为 0.0314 和 0.0750 mm。

A 组使用 `meanvol=True`（对应 `-meanvol`）做双遍运动校正。184 帧的 RMS₈₀ 均值、第 95 百分位和最大值分别为 0.0193、0.0273 和 0.2186 mm。整段影像相对 RMSE 为 0.130%，第二遍所用均值参考图为 0.0056%。

A 组用相同的 184 帧真实 BOLD 另外强制分块，上传预算设为 16 MiB，NCC 工作区设为 8 MiB。单遍和双遍各执行一次，分别为 1.656 和 3.036 秒。校正影像、逐帧矩阵、运动参数以及双遍均值图均与整段运行逐字节一致。该检查验证跨块初值和帧序，未测量大于 4 GiB 的真实序列。

[原生与 FNIT 的分步用时、输入来源和复测方法](../../validation/linear_registration/README.md) · [默认调用记录与哈希](../../validation/linear_registration/h200_default.json) · [前一版配对记录](../../validation/linear_registration/h200.json)。12 月 12 日 A 组另测每次启动 Python 的完整进程，六个任务均低于 10×。建议在同一进程连续处理多例。

![A 组六项匹配轴位切片，依次为 FSL、FNIT 与绝对差值](../../validation/linear_registration/comparison.png)

<!-- end-h200-linear -->

### 历史对照：两遍均值参考

以下为早期 CPU 和旧版 CUDA 的对照记录。当前 CUDA 性能见上方 H200 实测。

公开输入为 H. Aerts 和 D. Marinazzo 发布于 OpenNeuro 的 ds001226 v5.0.1。取 `sub-CON03/ses-preop` 的完整静息态 BOLD，尺寸为 64 × 64 × 42 × 180。输入文件 SHA-256 为 `b8a3dea34c3d138d84fb0f9d47ea505c44461e4098c869fde2e3145ac9930599`。两套 CLI 都使用 `-meanvol -mats`、默认三阶段估计和三线性最终采样。[数据集与版本](https://doi.org/10.18112/openneuro.ds001226.v5.0.1) · [作者声明的 CC0 许可](https://raw.githubusercontent.com/OpenNeuroDatasets/ds001226/5.0.1/dataset_description.json)

**单 CPU 精度。** FSL 6.0.7.4 与 FNIT 的输出网格、仿射、体素间距及 BOLD 的 TR 一致。表中信号差值使用原影像强度单位。NCC 是所有比较值的 Pearson 相关系数，相对均方根误差是差值的均方根除以 FSL 信号的均方根。

| 输出 | 比较范围 | 平均绝对差 | 相对均方根误差 | NCC | 最大绝对差 |
|---|---:|---:|---:|---:|---:|
| 首遍生成的均值 EPI，float32 | 全部 172,032 个体素 | 0.01687 | 0.0001122 | 0.9999999904 | 1.670 |
| 第二遍校正后的 BOLD，int16 | 全部 30,965,760 个时空采样值 | 0.18066 | 0.0017733 | 0.9999976092 | 365 |

校正后的 BOLD 有 84.85% 的值逐值相同。将每帧 FNIT 矩阵与对应的 FSL 矩阵组成相对变换，以图像中心为球心，在半径 80 mm 的球体上计算均方根位移。180 帧的均值为 0.01561 mm，第 95 百分位数为 0.03119 mm，最大值为 0.13132 mm。

**GPU 精度。** 同一 180 帧输入对照 FSL 单 CPU，H100 上的均值 EPI 相对均方根误差为 0.0001189，校正 BOLD 为 0.0017230。校正 BOLD 的全图 NCC 为 0.99999774，84.29% 的值逐值相同。输出的空间 affine 和 TR 一致，NIfTI 二进制头中有字段差异，例如显示范围和 qform 的末位。按原生图像每个轴位于 25%、50%、75% 的位置取 27 个点，在物理坐标中比较每帧两套矩阵的作用。逐帧的点位移 RMS 均值为 0.01574 mm，第 95 百分位数为 0.02822 mm，所有帧中最大单点差为 0.14860 mm。两次 GPU 进程输出的完整校正 BOLD、均值 EPI 和 180 个矩阵逐值相同。

同一公开扫描的三组结果各自与相同配置的原 FSL 比较。GPU 与当前 CPU 的双遍结果具有接近的 4D 误差。与既有单遍样条记录相比，新模式的参考构建方式和最终插值都发生了变化，4D 误差及最大矩阵元素差均有上升。矩阵元素同时含旋转和平移，物理距离见上述 27 点测量。[既有 180 帧精度记录](CPU_BENCHMARK_20261004.md#全输出精度)

| FNIT 配置，各行以对应 FSL 为参照 | 校正 BOLD 相对均方根误差 | 180 个矩阵的元素最大绝对差 | 每帧 27 点 RMS 的均值 |
|---|---:|---:|---:|
| 既有单遍、最终样条 | 0.00139156 | 0.0613768 | 未报告 |
| 当前单 CPU、双遍、最终三线性 | 0.00177333 | 0.2554155 | 0.01547 mm |
| 当前 H100、双遍、最终三线性 | 0.0017230 | 0.213062 | 0.01574 mm |
| 当前 H100 双遍减既有单遍 | +0.0003314 | +0.151685 | — |

在双遍模式下直接比较 FNIT 的 CPU 与 GPU 输出，BOLD 相对均方根误差为 0.0018157（以 CPU 输出为分母），矩阵元素最大绝对差为 0.250184，27 点 RMS 均值为 0.01611 mm。

为区分均值构建与随后运动估计的影响，又将 FSL 生成的均值 EPI 作为固定 `-reffile`，分别单独重跑第二遍。FSL 的 180 个矩阵与完整校正序列精确复现其双遍输出。FNIT 单 CPU 对 FSL 的 BOLD 相对均方根误差从 0.0017733 降至 0.0016883，最大 80 mm 球体 RMS 从 0.13132 mm 降至 0.08487 mm。共同参考解释了部分差异，第二遍本身也有可测的估计差。

**单遍回归与可选输出。** 关闭 `meanvol` 后，当前 FNIT 单 CPU 与改动前冻结版本的 30,965,760 个校正 BOLD 值和 180 个运动矩阵逐值相同。同一输入、相同最终三线性插值下，单遍 FNIT 对 FSL 的 BOLD 相对均方根误差为 0.00133704，矩阵元素最大绝对差为 0.06005164，80 mm 球体的每帧 RMS 均值为 0.01184 mm。启用双遍和最终样条，并同时导出 `.par` 与相对、绝对 RMS 时，FSL 单 CPU 用时 51.89 秒，FNIT 单 CPU 用时 79.66 秒。该配置的 BOLD 相对均方根误差为 0.00194965，相邻帧 RMS（179 个）的最大绝对差为 0.03628 mm，绝对 RMS（180 个）为 0.01556 mm。

**已安装顶层命令的耗时。** 在同一宿主逻辑 CPU 上运行已安装的 `fnit mcflirt ... --device cuda:0` 和原 FSL。输入和输出含全部 180 帧，时钟包含顶层初始化、读写文件及退出。原 FSL 用时 **45.94 秒**。H100 从空的任务编译缓存启动用时 **36.51 秒**，新进程复用该缓存用时 **37.63 秒**，FSL / FNIT 分别为 **1.26× 和 1.22×**。此前一次使用已有缓存的 H100 运行用时 **45.65 秒**（**1.006×**）。三次均比这次同核 FSL 时钟短，共享节点上有可见的墙钟波动。顶层 FNIT 单 CPU 的一次热缓存运行用时 75.57 秒。顶层输出的影像、头信息和矩阵均与各自后端的子命令模块完全相同。

**子命令模块的进程耗时。** 下表的 FSL 直接运行 `mcflirt`，FNIT 从新 Python 进程调用子命令模块 `fnit.mcflirt.cli.main`，也是独立命令 `fnit-mcflirt` 注册的入口。模块进程计时覆盖包导入、读图、两遍估计、最终采样及写盘。CPU 对照固定于 Intel Xeon Gold 6430 的一个逻辑 CPU，按 FSL、FNIT、FNIT、FSL 的顺序逐次运行。GPU 对照使用一张 H100 和一个逻辑 CPU，启用 TF32。第二次 FNIT 进程复用首次建立的磁盘编译缓存，操作系统文件缓存沿用当时状态。运行使用 Python 3.11.16 和 PyTorch 2.5.1。[机器可读的验证记录](../../validation/mcflirt/meanvol_20261128.public.json)

| 实现 | 第一次运行 | 第二次运行 |
|---|---:|---:|
| FSL 6.0.7.4，单逻辑 CPU | 45.69 s | 45.78 s |
| FNIT，单逻辑 CPU | 79.73 s（空 JIT 缓存） | 75.44 s（热 JIT 缓存） |
| FNIT，H100 PCIe + 单逻辑 CPU（CUDA 11.8） | 39.25 s（空编译缓存） | 30.28 s（热编译缓存） |

为严格配对 GPU 的宿主逻辑 CPU，又在同一核上单独重跑 FSL，完整耗时 45.94 秒。该次 FSL 的两幅影像和 180 个矩阵与上表 FSL 输出完全相同。用 45.94 秒分别除以 GPU 子命令模块空、热缓存耗时，时间比为 1.17× 和 1.52×。

以下 GPU 子命令模块的分步时钟在每步前后同步设备。

| GPU 阶段 | 第一次运行 | 第二次运行 |
|---|---:|---:|
| 第一遍运动估计 | 22.05 s | 13.53 s |
| 在输入网格上生成均值 EPI | 1.00 s | 0.97 s |
| 以均值为参考的第二遍运动估计 | 6.45 s | 6.32 s |

两次 GPU 进程的 NVML 采样峰值分别为 1,060 和 1,062 MiB，PyTorch 已分配显存峰值分别为 400 和 156 MiB，保留显存峰值分别为 450 和 206 MiB。

**单 CPU 分步。** 另在相同的公开输入上对原 FSL 的 `-report` 进度流计时，并在 FNIT 热缓存新进程中为相应函数计时。两次独立分析的校正 BOLD、均值和全部 180 个矩阵均与各自正式运行逐值相同。FSL 和 FNIT 的分段边界各自列出。

| 原 FSL 进度边界 | 秒 | FNIT CPU 函数或进程边界 | 秒 |
|---|---:|---|---:|
| 启动及读入 | 0.756 | 启动及读入 | 3.621 |
| 第一遍估计 | 17.649 | 第一遍估计 | 32.139 |
| 构建并保存均值 | 1.420 | 构建均值 | 0.929 |
| 第二遍、最终采样及矩阵写盘 | 19.662 | 第二遍估计 | 31.903 |
| 最终四维影像写盘及退出 | 6.351 | 最终采样 | 1.803 |
| | | 其余参数处理、文件写盘及退出 | 2.949 |
| **独立计时进程合计** | **45.838** | **独立计时进程合计** | **73.343** |

![公开 CON03 的 FSL 与 FNIT 首遍均值 EPI 及绝对差值](figures/meanvol_con03.png)

第一行是 FSL 的首遍均值 EPI，第二行是 FNIT 单 CPU 的首遍均值，第三行是二者的绝对差。三列是相同原生网格的轴位切片，按最接近 RAS 的方向展示。FSL 与 FNIT 共用 0–1184.71 的灰度范围。为显示较小差异，底行色标上限取信号区绝对差的第 99.5 百分位数（0.273）。全图最大绝对差为 1.670。图由上述 CC0 数据生成。[绘图脚本](figures/render_meanvol_comparison.py)

用同一公开 BOLD 分别运行第 3、4 节的单 CPU 命令后，可从仓库根目录重绘此图。

```bash
python docs/mcflirt/figures/render_meanvol_comparison.py \
  --input-bold sub-CON03_ses-preop_task-rest_bold.nii.gz \
  --fsl-mean reference/rest_mcf_mean_reg.nii.gz \
  --fnit-mean motion/rest_mcf_mean_reg.nii.gz \
  --out meanvol_con03.png
```

### 三例完整 490 帧扫描

三例均对所有 490 帧执行相同的 `-meanvol -mats` 对照。以下为每例耗时、误差或显存峰值的中位数，括号内为三例最小至最大值。每例 FSL 使用与对应 GPU 进程相同的宿主逻辑 CPU，单独读取相同输入并写出整套结果。

| 已安装顶层命令 | FSL 单逻辑 CPU | FNIT H100，空编译缓存 | FNIT H100，热编译缓存 |
|---|---:|---:|---:|
| 完整进程，秒 | 315.31（202.42–315.57） | 117.87（109.82–123.65） | 94.41（86.80–96.17） |
| 对应单例的 FSL / FNIT 时间比 | — | 2.55×（1.72–2.87） | 3.28×（2.33–3.34） |
| 进程显存采样峰值，MiB | — | 1,918（1,918–2,164） | 1,918（1,918–1,924） |

三例中已安装的 `fnit mcflirt` 顶层命令空、热缓存各 3/3 次均快于对应的 FSL。此前从独立进程调用 GPU 子命令模块，空缓存时钟为 118.96 秒（109.77–120.15 秒），热缓存为 102.49 秒（99.25–114.52 秒）。顶层命令的六次输出与对应 GPU 模块的校正序列、均值、影像头和逐帧矩阵均完全相同。在另一个逻辑 CPU 上先行测得的 FSL 时钟为 311.52 秒（199.88–312.64 秒），重新绑核后所有 FSL 输出精确复现。以原 FSL 为参照，当前双遍配置在 1,470 帧上的逐例统计如下。

| 全量对照 | 中位数 | 三例范围 |
|---|---:|---:|
| 校正 BOLD 相对均方根误差 | 0.001069 | 0.000973–0.001187 |
| 校正 BOLD 全图 NCC | 0.99999926 | 0.99999900–0.99999940 |
| 校正 BOLD 逐值相同比例 | 58.22% | 48.48%–60.00% |
| 均值 EPI 相对均方根误差 | 0.00004919 | 0.00003713–0.00004980 |
| 矩阵元素最大绝对差 | 0.06966 | 0.06603–0.13439 |
| 每帧 27 点位移 RMS 的均值，mm | 0.00921 | 0.00917–0.00923 |
| 所有帧中最大单点差，mm | 0.06350 | 0.05395–0.08885 |

相同三例、相同双遍配置下，FNIT 单 CPU 对 FSL 的全网格 BOLD 相对均方根误差中位数为 0.001034（0.000959–0.001051），每帧 27 点 RMS 均值的中位数为 0.00886 mm（0.00829–0.00911 mm）。直接比较 FNIT 单 CPU 与 H100，BOLD 相对均方根误差中位数为 0.001096（0.001008–0.001214），27 点 RMS 均值的中位数为 0.00943 mm（0.00933–0.00959 mm）。

既有一例 490 帧单遍样条对照的全网格 BOLD 相对均方根误差为 0.00116170，矩阵元素最大绝对差为 0.0807060。当前三例的范围跨过这两个既有数值。历史单例与当前三例属于独立评估，使用不同的参考和最终插值配置。[既有 490 帧完整记录](CPU_BENCHMARK_20261004.md#全输出精度)

为测量整脑范围内的采样位移，将参考流程的 T1 SynthSeg 非零分割用同一解剖配准最近邻映射至原生 EPI。每例掩膜约有 10.48 万至 13.18 万个体素。在每一帧，对脑内全部体素求两套反向采样坐标（RAS，mm）的 RMS 距离。

| 脑内每帧 RMS，mm | 三例中位数 | 三例范围 | 既有单遍 GPU 单例 |
|---|---:|---:|---:|
| 帧均值 | 0.008349 | 0.008168–0.008624 | 0.008812 |
| 490 个帧 RMS 的第 95 百分位数 | 0.015949 | 0.015792–0.016821 | 0.016434 |
| 最差一帧 | 0.033459 | 0.027889–0.045926 | 0.030082 |

三例的平均脑内位移保持在历史单例的误差水平，最差一帧的上界比历史单例高 0.01584 mm。两次验证使用的扫描、掩膜和运动参考不同。[历史脑内位移记录](../../validation/mcflirt/full490_gpu.public.json)

**同三例输入的单遍与双遍。** 使用相同三例、每例全部 490 帧，将 FNIT H100 的默认单遍与原 FSL 单遍比较，另将 FNIT H100 的 `-meanvol` 与原 FSL 双遍比较。两次均使用最终三线性采样。下表展示各模式相对于其对应 FSL 的误差。全网格 BOLD 先在每例计算，再取三例中位数。脑内位移按帧合并三例后计算，共 1,470 个帧 RMS。

| 误差指标 | 单遍对 FSL 单遍 | 双遍对 FSL 双遍 |
|---|---:|---:|
| 全网格 BOLD 相对均方根误差，三例中位数 | 0.000876725 | 0.001068591 |
| 脑内每帧 RMS 均值，mm | 0.007100 | 0.008380 |
| 脑内每帧 RMS 第 95 百分位数，mm | 0.012705 | 0.016157 |
| 脑内最差一帧 RMS，mm | 0.018453 | 0.045926 |
| 27 点中跨帧最大单点差，mm | 0.036994 | 0.088852 |

同组三例的双遍全图相对误差比单遍高 0.000192，平均脑内位移高 0.00128 mm，最差一帧脑内位移高 0.02747 mm。

### 完整预处理流程的影响

三例还从相同的原始 T1 和 490 帧 BOLD 重跑 ReadyNeuro 预处理流程，仅替换运动校正。GPU 流程由适配器调用 FNIT 运动校正子命令模块，其余步骤继续使用单逻辑 CPU。流程包括解剖处理、整段 BOLD 对齐、输出整理、重采样至 1 秒 TR 和训练样本打包。表中为每例耗时的中位数，单位为秒，各阶段的中位数分别计算。

| 阶段 | 原流程，FSL 单 CPU | FNIT 单 CPU 运动校正 | FNIT H100 运动校正 |
|---|---:|---:|---:|
| 输入准备 | 4.24 | 4.42 | 10.24 |
| 解剖处理 | 427.19 | 428.80 | 429.26 |
| BOLD 处理，含运动校正 | 1,318.22 | 1,352.07 | 1,119.24 |
| 整理预处理输出 | 1.91 | 1.41 | 1.25 |
| 训练样本打包 | 68.55 | 66.55 | 61.27 |
| 核验归档 | 0.033 | 0.029 | 0.027 |
| **完整流程** | **1,840.31** | **1,869.06** | **1,624.80** |

H100 运动校正的完整流程用时为 26 分 54 秒至 27 分 26 秒，中位数为 **27 分 05 秒**。按同一例计算原流程 / GPU 流程的时间比，中位数为 **1.13×**（1.02–1.14×）。FNIT 单 CPU 流程中位数为 31 分 09 秒，原流程为 30 分 40 秒。

对每例的全部 490 帧对齐图及最终 360 帧训练序列逐帧计算脑内 NCC。对齐图使用原流程固定掩膜，最终包使用两套输出的共同掩膜。三例最终包均为 97 × 115 × 97 × 360。两种替换方式的解剖刚体矩阵、功能网格上的解剖分割标签及输出掩膜在三例中均与原流程一致。

| 相对原流程的下游输出 | FNIT 单 CPU 运动校正 | FNIT H100 运动校正 |
|---|---:|---:|
| 490 帧对齐图的逐帧 NCC，先在例内取中位数，再取三例中位数 | 0.99999880 | 0.99999878 |
| 1,470 个对齐帧中的最低 NCC | 0.99992613 | 0.99989212 |
| 360 帧最终训练序列的逐帧 NCC，先在例内取中位数，再取三例中位数 | 0.99952301 | 0.99948274 |
| 1,080 个训练帧中的最低 NCC | 0.99037834 | 0.98828020 |
| 最终训练序列的逐帧平均绝对误差，先在例内取中位数，再取三例中位数 | 0.01538 | 0.01571 |

组件回归共 97 项。仅 CPU 环境通过 54 项，跳过 43 项需要 CUDA、Triton 或两张 GPU 的测试。单张 H100 通过 95 项，仅跳过 2 项明确要求两张 GPU 的测试。两次运行均无失败。

### 2026-10-04 完整 CPU 官方 benchmark

[CPU 专页](CPU_BENCHMARK_20261004.md)记录完整 180/490 帧、默认三阶段、最终样条及正常文件。最新 CPU v5 的 17,456 次真实成本原始字节、六项默认/10 组完整输出、标准文件和 31 项功能组合门槛已通过；最终额外一次完整 CUDA 180 帧的影像、header、矩阵、参数和成本计数与已接受 v4 精确相同，CPU 成本模块未导入。CUDA/BBR 源码保持原实现，v4 的 36 次完整 CUDA ABBA 和历史 CPU/FSL 时钟保留在专页。180 帧 CPU8 热 API 为 36.542 s，此前官方完整进程为 35.233 s，速度目标仍有差距；共享 CPU 调度诊断与正常原始时钟分开记录，不宣布稳定加速比。


2026-10-03 的公开 CON03 缓存回归使用 ds001226 v5.0.1 的完整 64×64×42×180 BOLD，在 H100、PyTorch 2.5.1、8 CPU 线程和 TF32 条件下执行。计算使用 FP32，矩阵为 FP64。每种配置在独立进程中运行一次。[正式组件报告](../../validation/mcflirt/nocache_public_con03_20261003.public.json)

| 完整 180 帧 `TorchMCFLIRT.run` | 正常 allocator 缓存 | 禁用 allocator 缓存 |
| --- | ---: | ---: |
| API 墙钟 | 52.151 s | 290.753 s |
| NCC cost 次数 | 17,465 | 17,465 |
| `180×4×4` 矩阵、`180×6` 参数 | 两组 float64 数组逐 bit 相同，最大差 0 | 同左 |
| 校正 BOLD | 两组完整 int16 数组逐 bit 相同，最大差 0 | 同左 |
| 本任务进程树显存采样峰值，十进制 GB | 1.327497 | 1.126171 |
| 同一峰值，GiB | 1.236328 | 1.048828 |

API含读取、准备、延迟编译、运动估计和采样/类型转换，排除包导入、参考准备、结果保存与核验。这是allocator执行方式回归，未新增原FSL配对。前次完整490帧FSL精度/时间及图示保留其冻结版本，见[详细历史](../../validation/mcflirt/readme_archive_20261005.md#前次正常缓存的完整-490-帧核对)。

### 前次正常缓存的原软件脑图

![原 FSL MCFLIRT 和 FNIT 的均值、temporal SD 与时间相关图](figures/motion_correction_mni.png)

同一例 490 帧 BOLD。本轮原生对照的均值、temporal SD（`ddof=0`）及逐体素时间 r 先在 EPI 空间计算，再用同一原 BBR 和 FNIRT pull 将三维指标图变换到 MNI，仅用于展示。均值和 SD 使用各自统一的色阶；时间 r 的色阶为 0.995–1，低于下限的体素显示为下限颜色。这里的 SD 不是将四维 BOLD 重采样到 MNI 后重新计算的 SD。没有额外空间平滑，只有获授权的去标识化模板空间 PNG 被公开。复现命令见[独立验证说明](../../validation/mcflirt/README.md)，图示实现为 [render_comparison.py](../../validation/mcflirt/render_comparison.py)。

## 6. 最近版本和 benchmark

| 版本与日期 | 功能变化 | 真实数据 benchmark 与核对 |
|---|---|---|
| 2026-12-20，`d7f80606` | 保留解码后的强度，并行写出结果。 | 标准十人平均 5.124 秒，全序列 r 0.99999284。 |
| 2026-12-17，缩放强度 | 校正后保留带斜率或截距的整数影像已解码的强度，采用 float32 输出。 | ON-Harmony 两人四次，校正图平均 r 0.9999995，运动参数文件未变。 |
| 2026-12-13，CUDA 默认融合搜索 | 删除旧版逐次回传 NCC 的 CUDA 求解器。长序列和 NCC 工作区按显存预算分块。CPU 和 CUDA 使用相同的输出扩展名规则。 | 默认采用上一版已验证的融合内核。 |
| 2026-12-12，CUDA 融合搜索 | 引入 GPU 内搜索和批量三线性重采样。 | 两例真实 BOLD 单遍预热 API 分别为 0.801 秒和 0.772 秒，详见第 5 节。 |
| 2026-11-28，两遍均值参考 | 新增 `meanvol=True` 和 `-meanvol`。可导出用于第二遍估计的 float32 均值 EPI 与各帧最终矩阵。 | 公开完整 180 帧单 CPU 对照，均值 EPI 的 NCC 为 0.9999999904，校正后 BOLD 的 NCC 为 0.9999976092。耗时、位移差及脑图见第 5 节。 |
| 2026-10-03 无缓存兼容修复 | 成熟 cost 与最终 spline 在 capture 前按 flag presence 选路；正常配置保留 graph，无缓存直接执行相同归约和样条函数。`0`、空字符串和 `1` 均禁用 allocator 缓存；配置在启动进程前设置。 | 公开 CON03 完整 180 帧、两个独立进程：17,465 次 cost 不变，矩阵、参数及校正 int16 图逐 bit 相同；API **52.151 / 290.753 s**，范围见[本轮报告](../../validation/mcflirt/nocache_public_con03_20261003.public.json)。原 `19c8e0a3` 无缓存整链失败记录保留，新正式整链从原数据另起。 |
| `8a3f2276`，2026-10-02 | 精确角度/旋转缓存和 pull 对角矩阵复用；每次调用按参考尺寸复用原 NCC graph；motion-only 样条采样 graph；按请求计算 RMS。 | 完整 490 帧两回合同卡配对，API 均值 **97.91 → 57.98 秒**；45,972 次 cost 不变，未舍入矩阵/参数和校正图逐 bit 相同，未截断样条 float32 全相同。同 TR 的高通结果全相同。原 FSL 本轮脑内时间 r 均值 0.999557；见[最新配对报告](../../validation/mcflirt/paired_exact_latest.public.json)。 |
| `cfb7beee`，2026-10-01 | 最终合并主线后复测；MCFLIRT 运行时源码哈希与初次融合版本一致。 | 历史完整 490 帧、固定 FEAT 参考，物理 GPU 0 上 API **278.45 秒、45,972 次 cost**，其中样条采样 32.01 秒；矩阵/参数文本和校正/高通图与冻结 FNIT 逐值相同。详见[历史融合报告](../../validation/mcflirt/gpu_optimization_latest.public.json)。 |
| 冻结状态 `1eb9c417`，2026-10-01 | 数值匹配修复后的基线：保留源 NCC 计数、逐次 float32 坐标累加及输出数据类型，保存完整 490 帧 GPU 对照。 | 相对原 FSL，脑内 pull RMS 均值 0.00881 mm，校正图脑内时间 r 均值 0.99957825。历史 **973.12 秒是 FEAT 阶段合计**，包含运动校正、掩膜准备、缩放和高通；MCFLIRT 估计与采样未单独计时。详见[冻结 GPU 报告](../../validation/mcflirt/full490_gpu.public.json)。 |

## 7. 参考文献、原软件和资源

源码位置：[原软件 `mcflirt-2111.0/mcflirt.cc`](https://git.fmrib.ox.ac.uk/fsl/mcflirt/-/blob/fa24cb88fba970fb9adc959713fee57bf3706d3e/mcflirt.cc)；[FNIT `mcflirt/core.py`](../../src/fnit/mcflirt/core.py)。固定 tag/commit、Git tree 及每文件 SHA-256 见[来源清单](../../licenses/fsl/manifest.json)。

本模块是基于 FSL 源码改写的 Python/PyTorch 实现，沿用 [FSL Software Licence, Release 6.0](../../licenses/FSL-6.0.txt) 的非商业使用条款。许可证要求在无财务回报的再分发中向接收者保留条款，并随产品提供原始及修改后的源代码。因此，本包同时提供改写后的 `src/fnit/mcflirt/` 和官方 tag `2111.0` 的[完整六文件源码快照](../../licenses/fsl/original-sources.tar.xz)；原始文件未修改，FNIT 不编译或执行这些文件。

官方提交为 `fa24cb88fba970fb9adc959713fee57bf3706d3e`，Git tree 为 `ee503629cf36f06a698eb4bfc516e2ad2df8feff`。官方仓库、无前缀 `git archive --format=tar` 的 SHA-256、逐文件大小及 SHA-256 见[源码清单](../../licenses/fsl/manifest.json)；共享 NEWIMAGE/MISCMATHS 来源及许可见[vendor 说明](../../licenses/fsl/README.md)和[第三方声明](../../THIRD_PARTY_NOTICES.md)。这些来源记录不将 FNIT 标记为官方 FSL，也不扩大上文已测量的数值范围。

参考：[FSL MCFLIRT 文档](https://fsl.fmrib.ox.ac.uk/fsl/docs/registration/mcflirt.html)；Jenkinson M, Bannister P, Brady M, Smith S. Improved optimization for the robust and accurate linear registration and motion correction of brain images. *NeuroImage* 17:825–841, 2002. [DOI](https://doi.org/10.1006/nimg.2002.1132)。

CUDA allocator 的配置语义与 graph 私有内存池见 [PyTorch 2.5.1 CUDACachingAllocator](https://github.com/pytorch/pytorch/blob/v2.5.1/c10/cuda/CUDACachingAllocator.cpp#L80) 及其 [`forceUncachedAllocator`](https://github.com/pytorch/pytorch/blob/v2.5.1/c10/cuda/CUDACachingAllocator.cpp#L2913)。

| 资源 | 用途 | 官方来源 | 大小 | SHA-256 | 是否允许 FNIT 再分发 |
|---|---|---|---|---|---|
| 本功能无模型权重；用户自备参考影像、掩膜或变换 | 定义目标网格/变换 | 各文件原作者 | 按实际文件 | 按实际文件 | 不随本功能发布用户数据 |

[完整历史说明与调试证据](../../validation/mcflirt/readme_archive_20261005.md) · [返回主页](../../README.md)

<!-- 旧版文档锚点兼容 -->
<a id="1-功能与流程"></a> <a id="从-torchflirt-复用的实现"></a> <a id="2026-10-03-pipeline-接入暴露的成熟子函数-bug"></a> <a id="2-python-调用输入与输出"></a> <a id="单被试-python-调用"></a> <a id="3-命令行调用"></a> <a id="4-对应原软件调用"></a> <a id="5-真实数据精度耗时与脑图"></a> <a id="2026-10-03-公开-con03-的无缓存修复回归"></a> <a id="前次正常缓存的完整-490-帧核对"></a> <a id="前次正常缓存的原软件脑图"></a> <a id="6-最近版本更新与-benchmark-记录"></a> <a id="7-参考文献许可证与原实现"></a>
