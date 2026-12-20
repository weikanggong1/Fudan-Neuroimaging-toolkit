# FNIT_topup

> 统一 Python 入口：[`FNIT_topup`](../API_REFERENCE.md)，从 `fnit` 导入。下文配置、结果类型和细分算子保留高级兼容接口。

| 项目 | 内容 |
|---|---|
| 输入 | 两帧相反PE b0及采集参数，或AP/PA原始目录 |
| 输出 | Hz场、系数、运动参数、校正b0和可选Jacobian |
| 对应原软件 | FSL TOPUP 2203.5 的 b02b0.cnf 路径 |
| Python / CLI | TorchTOPUP、run_ukb_topup / fnit topup、fnit-topup |
| CPU / GPU | CPU或CUDA；不调用FSL，无模型权重 |

## 1. 功能简介

TOPUP依据相反相位编码的两张b0估计共同磁场及运动，生成Hz场图和Jacobian调制后的校正图。公开接口一次处理一名受试者，采用b02b0.cnf完整九层计划，前五层联合LM、后四层SCG。

生产复用项目样条和求解器，不启动FSL。图像FP32，样条系数、几何和求解器FP64，CUDA默认TF32。2026-10-03修复原始b0选择器保存最后试探点评分的问题，改为返回优化器最终接受点的评分；场核心不变，记录见版本表。

## 2. Python 调用

```python
from fnit import FNIT_topup

opposite_b0_pair_path = "/data/B0_AP_PA.nii.gz"  # 两帧相反PE的原始b0
acquisition_parameters_path = "/data/acqparams.txt"  # 两行PE向量+读出时间秒
field_output_prefix = "/data/topup/fieldmap_out"  # 样条系数和运动参数根名
field_hz_output_path = "/data/topup/fieldmap_fout.nii.gz"  # Hz场图
corrected_b0_output_path = "/data/topup/fieldmap_iout.nii.gz"  # 两帧校正图
field_result = FNIT_topup(device="cuda:0").run(
    imain=opposite_b0_pair_path, datain=acquisition_parameters_path,
    out=field_output_prefix, fout=field_hz_output_path,
    iout=corrected_b0_output_path,
)
```

### 输入数据格式

imain为有限(X,Y,Z,2)NIfTI，正好两帧、相反i/i-或j/j-；datain为两行四列文本，前三列单位PE向量，第四列TotalReadoutTime(秒)。两帧shape/affine必须相同。当前只支持b02b0.cnf九级配置，不支持k方向、多帧或其他正则模型。

从 AP/PA 原始目录生成采集参数时，JSON 的 `PhaseEncodingDirection` 以原始 NIfTI 体素轴为准。正行列式的输入在 FSL 内部坐标下反转第一轴，因此 `i` 和 `i-` 在生成 `acqparams.txt` 时互换，`j` 和 `j-` 保持不变。直接输入已配套的 FSL `datain` 文件时沿用其内容。详见[TOPUP 到 EDDY 的坐标约定](../../validation/eddy/topup_geometry/README.md)。

### 输入参数

| 参数 | 必需 | 类型 | 默认值 | 含义 |
|---|---|---|---|---|
| `device` | 否 | str / torch.device / None | `None` | 计算设备；显式 CUDA 不可用时报错。 |
| `config` | 否 | TOPUPConfig / None | `None` | 构造 TorchTOPUP 的配置；None 使用下表默认值，Python 不接收配置文件名。 |
| `imain` | 是 | str / Path | 无 | 两帧相反 PE b0 的 NIfTI 文件，不直接接收内存影像。 |
| `datain` | 是 | str / Path | 无 | 两行四列：PE方向三分量和总读出时间(秒)。 |
| `out` | 是 | 路径 | 无 | 结果文件根名/前缀。 |
| `fout` | 否 | 路径 / None | `None` | Hz场图保存位置。 |
| `iout` | 否 | 路径 / None | `None` | reference网格上的重采样图。 |
| `jacout` | 否 | 路径 / None | `None` | 两张无量纲Jacobian的根名。 |
| `overwrite` | 否 | bool | `False` | 是否覆盖已有结果，默认保护原文件。 |

### 配置参数

| 参数 | 必需 | 类型 | 默认值 | 含义 |
|---|---|---|---|---|
| `warp_resolution_mm` | 否 | tuple[float, ...] | `(20, 16, 14, 12, 10, 6, 4, 4, 4)` | 控制点分辨率，mm。 |
| `subsampling` | 否 | tuple[int, ...] | `(2, 2, 2, 2, 2, 1, 1, 1, 1)` | 每层降采样倍数。 |
| `fwhm_mm` | 否 | tuple[float, ...] | `(8, 6, 4, 3, 3, 2, 1, 0, 0)` | 各轮/层平滑FWHM，mm。 |
| `maximum_iterations` | 否 | tuple[int, ...] | `(5, 5, 5, 5, 5, 10, 10, 20, 20)` | 每层最大迭代/接受步数。 |
| `regularization` | 否 | tuple[float, ...] | `(0.005, 0.001, 0.0001, 1.5e-05, 5e-06, 5e-07, 5e-08, 5e-10, 1e-11)` | 各层形变正则化权重。 |

旧optimizer_steps_per_iteration已移除；用maximum_iterations表达九层预算。Python可传TOPUPConfig，但CLI只接受b02b0.cnf。

### AP/PA原始输入准备

`--raw-dir` 需要以下单被试文件：

```text
/path/to/subject/raw/
├── AP.nii.gz
├── AP.bval
├── AP.json
├── PA.nii.gz
├── PA.bval
└── PA.json
```

NIfTI 第四维必须与对应 `.bval` 长度相同。JSON 需要 `PhaseEncodingDirection`，并提供 `TotalReadoutTime`，或提供可换算总读出时间的 `EffectiveEchoSpacing`。当前实现支持 `i/i-` 或 `j/j-`，AP 与 PA 必须方向相反、矩阵和几何一致。

AP 和 PA 分开选帧。每个方向都按原始时间顺序提取 `b < 100 s/mm²` 的候选。只有一帧时直接使用，多帧时将较早帧刚体配准到较晚帧。FNIT 使用项目的 FLIRT 实现，关闭角度搜索，按六自由度和相关比代价估计变换。随后在目标帧的原始网格上做三线性重采样，对整幅图计算去均值 Pearson 相关，包含零值和边界。每帧的得分是它与其余帧的平均相关。第一帧得分达到 0.98 就选第一帧，否则选得分最高者，平分时保留较早帧。

`prepare_ukb_topup` 把选中的两张**原始**影像按 AP、PA 顺序写入 `B0_AP_PA.nii.gz`。配准仅用于评分。`acqparams.txt` 的两行与图像顺序一致。`pair_geometry.json` 的 `b0_selection` 记录两组原序列零起始索引 `indices`、均分 `means` 与所选原始索引 `selected`。传给 EDDY 的是 AP 原始索引。例如候选来自第 0、21、52 帧，第二个候选胜出时传入 21。

`run_ukb_topup(raw_dir, output_dir, device=None, overwrite=False, pair_geometry="strict")` 完成选帧及场估计，返回 `(result, prepared)`。`prepared` 包含 `imain`、`datain`、`ap_index`、`pa_index`、`ap_scores` 和 `pa_scores`。单帧方向的得分为 1。多帧比较遇到常量影像或非有限值时会报告输入错误。

```python
from pathlib import Path
from fnit.topup.ukb import run_ukb_topup
from fnit.eddy.ukb import run_ukb_eddy

raw_directory = Path("/data/session/raw")       # AP 和 PA 的原始影像及元数据
field_directory = Path("/data/result/topup")    # 选帧记录、场系数和校正图
correction_directory = Path("/data/result/eddy")
field_result, prepared = run_ukb_topup(raw_directory, field_directory, device="cuda:0")
eddy_result, eddy_inputs = run_ukb_eddy(
    raw_directory, field_directory, correction_directory, device="cuda:0",
    ref_scan_no=prepared["ap_index"],  # 沿用 TOPUP 的原始 AP 帧编号
    synthstrip_weights=Path("/data/weights/synthstrip.1.pt"),
    gp_seed=12345,
)
```

| 原始输入参数 | 必需 | 类型 | 默认值 | 含义 |
|---|---|---|---|---|
| raw_dir / output_dir | 是 | 路径 | 无 | AP/PA原目录与准备/校正输出 |
| device | 否 | 设备/None | None | 默认可用CUDA否则CPU |
| overwrite | 否 | bool | False | 覆盖已有输出 |
| pair_geometry | 否 | str | strict | strict核验几何；fslmerge-first使用AP头定义合并网格，另写pair_geometry.json |

pair_geometry的兼容模式只改变合并pair的头信息合同，不估计AP与PA之间的空间配准。CLI尚未暴露该参数；需要显式选择时使用Python。

### 输出

```text
topup/
├── fieldmap_out_fieldcoef.nii.gz
├── fieldmap_out_movpar.txt
├── fieldmap_fout.nii.gz
└── fieldmap_iout.nii.gz
# 请求jacout另生成 _01/_02.nii.gz
```

| FNIT 输出 | 原生 TOPUP 输出 | 形状与单位 |
|---|---|---|
| `fieldmap_out_fieldcoef.nii.gz` | 同名 | `[55,55,39]`（本例），float32，intent 2016；pixdim 是 knot spacing，qform offset 编码完整场尺寸。 |
| `fieldmap_out_movpar.txt` | 同名 | `[2,6]`；第一帧固定为零，反向帧沿相位编码轴的平移固定为零。 |
| `fieldmap_fout.nii.gz` | `--fout` | `[X,Y,Z]`，float32，Hz，intent 2018。 |
| `fieldmap_iout.nii.gz` | `--iout` | `[X,Y,Z,2]`，float32，输入几何。 |
| `fieldmap_jacout_01.nii.gz`、`_02` | `--jacout_01/02` | `[X,Y,Z]`，float32；保留 TOPUP 的 qform/sform-code 0 文件合同。 |

| Python 字段 | 内容 |
|---|---|
| `result.field_hz` | `--fout` 对应的 3D Hz 场图，NIfTI intent 2018。 |
| `result.corrected` | `--iout` 对应的 `[X,Y,Z,2]` Jacobian 调制校正图。 |
| `result.corrected_mean` | 两帧校正图的内存均值；原生 `topup --iout` 不单独写该文件。 |
| `result.jacobians` | `--jacout_01/02` 对应的两个 3D Jacobian。 |
| `result.coefficients` | `--out_fieldcoef` 对应的 cubic B-spline coefficient NIfTI，intent 2016。 |
| `result.movement_parameters` | `--out_movpar.txt` 对应的两行六列参数，平移单位 mm，旋转单位 rad。 |
| `result.qc` | 设备、精度、TF32、各层 SSD/正则化能、有效体素、LM/SCG 接受步及收敛状态、同步计算时间和 CUDA 峰值显存。 |

## 3. 命令行调用

```bash
fnit topup \
  --imain B0_AP_PA.nii.gz \
  --datain acqparams.txt \
  --config b02b0.cnf \
  --out fieldmap_out \
  --fout fieldmap_fout \
  --iout fieldmap_iout \
  --jacout fieldmap_jacout \
  --device cuda:0
```

| CLI 参数 | Python 参数 | 含义 |
|---|---|---|
| `--imain / --datain` | `imain / datain` | 两帧b0与采集参数 |
| `--out / --fout / --iout / --jacout` | `out / fout / iout / jacout` | 输出根名和文件 |
| `--config` | `config` | CLI只接受b02b0.cnf |
| `--raw-dir / --output-dir` | `raw_dir / output_dir` | 原始AP/PA模式 |
| `--device / --overwrite` | `device / overwrite` | 设备与覆盖 |

## 4. 原软件调用

```bash
topup \
  --imain=B0_AP_PA.nii.gz \
  --datain=acqparams.txt \
  --config=b02b0.cnf \
  --out=fieldmap_out \
  --fout=fieldmap_fout \
  --iout=fieldmap_iout \
  --jacout=fieldmap_jacout
```

原程序只用于隔离benchmark。imain/datain/out/fout/iout/jacout与Python同名参数逐项对应；config为本页九级b02b0.cnf。FNIT增加设备和覆盖选项，原始AP/PA模式的选择器不是独立topup命令。

## 5. 最新精度和运行时间

### 2026-12-20 · 正行列式输入复测

标准十人的 AP、PA 沿第一轴同时反向存储，并同步调整仿射以保留物理位置。TOPUP 校正 b0 与原软件的平均相关保持 0.999994。输入准备与 TOPUP 的合计时间从 13.618 秒变为 14.338 秒，原软件原方向历史用时为 311.406 秒。十人均为 j 或 j- 方向，i 和 i- 的转换由接口测试覆盖。详见[分步时间、34 项精度和方向一致性](../../validation/eddy/topup_geometry/README.md)。

ON-Harmony 154 次换轴复测中，两版 TOPUP 校正 b0 与原软件的平均相关均为 0.999992。输入准备与 TOPUP 合计用时为 15.283 → 15.367 秒，原软件原方向历史用时为 396.588 秒。所有采集均为 j 或 j- 方向。

### 2026-12-20 · 原方向 H200 配对复测

基线 `d7f80606` 与候选 `0f51ad24` 各自从原始数据开始计算，原版时间沿用同输入既有记录。这里计入 AP/PA 选帧、TOPUP 与 EDDY 输入准备和脑掩膜生成。旅行组准备阶段平均增加 0.350 秒，标准组减少 0.103 秒。未独立计时 TOPUP 求解器。

| 队列 | 例次 | 基线秒 | 候选秒 | 原版秒 | 原版 / 候选 | 提速例次 |
|---|---:|---:|---:|---:|---:|---:|
| 标准十人 | 10 | 10.444 | 10.341 | 311.406 | 30.11× | 8/10 |
| ON-Harmony | 154 | 14.502 | 14.852 | 396.588 | 26.70× | 72/154 |

校正 b0 r 与独立原版对照，标准十人 0.994738 → 0.999994，ON-Harmony 154 次 0.993084 → 0.999992。[完整分步结果、分壳误差与评估方法](../dmri_pipeline/ON_HARMONY.md)。

### 2026-12-18 修正重建网格的物理间距

在 [ON-Harmony 2.0.1](https://doi.org/10.18112/openneuro.ds004712.v2.0.1) 两名参与者各两次真实扫描中，旧版与独立 FSL 的 b0 选帧完全相同，校正后的图像仍有偏差。旧版沿用了 TOPUP 2203.2 的间距公式。新参考 2203.5 以首末体素中心的距离为视野长度。若原网格某一轴有 N 个体素、间距为 d 毫米，重建后有 M 个体素，重建间距取 `((N−1) × d − 10⁻⁶) / (M−1)` 毫米。三轴分别计算，输出保留原网格。

为区分场估计与重采样误差，两次诊断分别固定已保存的场系数和运动参数，只改间距公式，在原版 EDDY 掩膜内比较两帧校正 b0。每次先求两侧差值的 L2 范数与原版 L2 范数之比，再对四次扫描取平均。

| 固定参数来源 | 原间距 | 修正间距 |
|---|---:|---:|
| 独立 FSL 2203.5 | 6.81618% | 0.0000823% |
| 原 FNIT 估计 | 7.28883% | 2.67641% |

以上为 H200 主机上的 CPU 固定参数诊断，原版系数只用于误差定位。正式流程从原始数据独立估计场、运动和脑掩膜。固定参数结果不能代表完整流程重新估计后的精度或耗时。

### 2026-12-13 选帧与下游校正

[H200 十人选帧与两例下游复验](../../validation/topup/b0_h200.md)使用 117 帧真实扩散影像。原版和 FNIT 的 AP、PA 均选对 10/10，合并影像逐体素一致。准备阶段原版 CPU 中位数 15.255 秒，FNIT H200 为 2.648 秒，逐人用时比中位数 5.80 倍。第 2、8 人均从 AP 第 0 帧改为第 21 帧。场估计器本身保持不变。

### 既有同输入场估计

2026-10-02 的独立场估计 FSL 对照使用同一例完整104×104×72×2输入，3次FNIT估计、2次原FSL估计；源码core.py SHA d6b9838c…、CUDA sampler ee19a764…，完整值见[报告](../../validation/topup/report.matched_20261002.public.json)。FSL6.0.7.4、PyTorch2.5.1、H100、8CPU线程，TF32、20GB限额；图像FP32/系数与求解器FP64。

| 输出与范围 | Pearson r | MAE | RMSE |
|---|---:|---:|---:|
| Hz场，固定信号区 | 0.9999998778 | 0.005255Hz | 0.010799Hz |
| 两帧校正图，固定官方脑区 | 0.9999965618 | 2.703056 | 12.849295 |
| Jacobian01/02，同脑区 | 0.9999965295 | 0.000223 | 0.000407 |

### 端到端与分步骤 benchmark

| 范围（中位数） | FNIT | FSL |
|---|---:|---:|
| 完整进程 | 10.82s，含额外统计/JSON | 211.10s，原程序 |
| API读取/计算/保存 | 7.094846s | 未单列 |
| 内部同步计算 | 6.368049s | 未单列 |
| CUDA peak allocated | 389,119,488B | CPU，GPU不适用 |

[GPU重复](../../validation/topup/repeats_20261002.public.json)和[原程序重复](../../validation/topup/reference_repeats_20261002.public.json)保留不同计时口径。早期两例同输入场诊断见[历史报告](../../validation/dmri_pipeline/public10_20261002/matched_topup_pair_20261003.public.json)。

最新场核心没有独立公开脑图；[旧L-BFGS图及来源](../../validation/topup/readme_archive_20261005.md#历史-l-bfgs-版与-fsl-6074-的真实数据对照)明确属于被替代版本。

## 6. 最近版本和 benchmark

2026-12-20　生成采集参数时，正行列式输入的第一轴相位编码方向随体素轴转换。[换轴复测](../../validation/eddy/topup_geometry/README.md)。

2026-12-20　校正重建时的体素中心间距，复核 164 次同输入影像。[两组实测结果](../dmri_pipeline/ON_HARMONY.md)。

| 日期 | 代码与 benchmark 范围 |
|---|---|
| 2026-12-18 | 按照 TOPUP 2203.5 修正三轴重建间距，并增加各向异性网格与首末中心距离回归测试。 |
| 2026-12-15 | 删除未用于校正的旧刚体变换和线性采样函数。[刚体单元测试](../../tests/topup/test_topup.py)现在直接检查优化器使用的逆变换矩阵，覆盖平移、旋转和各向异性体素。 |
| 2026-12-13 | 改用六自由度相关比配准和原网格整图评分，补充候选原始帧索引与分数。十人选帧与原版一致。 |
| 2026-10-03 | 修复 UKB b0 选择器返回最后试探点评分的问题，改为最终接受点评分；16 项 CPU 回归与真实十人选择器检查完成。30 个新 AP pair 分数与接受点诊断相同，十人索引不变；case02/08 与官方的不同选帧未消除。冻结 20 个整链仍为 bf339a0，独立组件结果不改标旧输出或时钟。 |
| 2026-10-02 | 补齐默认源图 regrid，修正目标函数支持区、周期平滑、图像插值精度及索引、层间场传递、FSL storage 约定，改为联合 LM/SCG；一例同输入真实场图信号区 RMSE 0.010799 Hz，固定参数脑内 iout RMSE 0.011135；该冻结源码三次 API 中位数 7.094846 s，104 项组合回归通过，独立估计非逐元素一致。 |
| FNIT 0.16.0 | 与 0.14.0 数值文件逐字节相同；保留当时一例真实 pair 的 L-BFGS 对照。 |
| FNIT 0.14.0 | 初版 AP/PA 路径、FSL 文件合同、单病例精度与三次共享节点计时；不声明数值等价。 |

## 7. 参考文献、原软件和资源

当前重建间距公式见 [FSL TOPUP 2203.5 的 TopupScan::ReGrid](https://git.fmrib.ox.ac.uk/fsl/topup/-/blob/8c7585c2f046427a12179006ecbe10c637384a78/topup_costfunctions.cpp#L413)。原始移植来源为[原软件 `topup-2203.2/topup.cpp`](https://git.fmrib.ox.ac.uk/fsl/topup/-/blob/3e2cb9104e834ce18c10e4b7edddbd500d0c459c/topup.cpp)；[FNIT `topup/core.py`](../../src/fnit/topup/core.py)。固定 tag/commit、Git tree 及每文件 SHA-256 见[来源清单](../../licenses/fsl/manifest.json)。

### 源码与许可

UKB AP/PA b0 准备顺序参考 UK Biobank brain imaging pipeline v1.5。首版场估计实现参照 FSL TOPUP `2203.2`（commit `3e2cb9104e834ce18c10e4b7edddbd500d0c459c`）、basisfield、miscmaths、newimage 和 warpfns。完整、未修改的上游 TOPUP 源码、每文件 SHA-256 和 Git tree 保存在 [`licenses/fsl`](../../licenses/fsl/README.md)。修改后的 PyTorch 源码与上游源码一同发布，受 [`FSL Software Licence 6.0`](../../licenses/FSL-6.0.txt) 的非商业条款约束。本项目不是 FSL 官方发布。

### Reference

- 参考文献：Andersson, Skare & Ashburner, *How to correct susceptibility distortions in spin-echo echo-planar images: application to diffusion tensor imaging*, NeuroImage (2003), [doi:10.1016/S1053-8119(03)00336-7](https://doi.org/10.1016/S1053-8119(03)00336-7)。
- 原实现代码库：[FSL `topup`](https://git.fmrib.ox.ac.uk/fsl/topup)。

| 资源 | 用途 | 官方来源 | 大小 | SHA-256 | 是否允许 FNIT 再分发 |
|---|---|---|---|---|---|
| 本功能无模型权重；用户自备参考影像、掩膜或变换 | 定义目标网格/变换 | 各文件原作者 | 按实际文件 | 按实际文件 | 不随本功能发布用户数据 |

[完整历史说明与调试证据](../../validation/topup/readme_archive_20261005.md) · [返回主页](../../README.md)

<!-- 旧版文档锚点兼容 -->
<a id="ukb-原始数据目录"></a> <a id="单被试命令行"></a> <a id="单被试-python-调用"></a> <a id="输出文件合同"></a> <a id="实现范围"></a> <a id="2026-10-03-b0-选择器接受点评分修复"></a> <a id="2026-10-03-两例相同-b0-对的独立诊断"></a> <a id="2026-10-02-数值修复与验收边界"></a> <a id="2026-10-02-新版同输入真实验收"></a> <a id="固定参数与首层梯度检查"></a> <a id="计时范围与报告"></a> <a id="历史发布验收状态"></a> <a id="历史-l-bfgs-版与-fsl-6074-的真实数据对照"></a> <a id="源码与许可"></a> <a id="reference"></a> <a id="最近更新"></a>
