# FEAT 核心：运动、掩膜、强度缩放和高通

## 功能简介与流程图

`run_feat_core` 从一个原始 BIDS run 生成 PICA 前的 `filtered_func_data.nii.gz`。它调用本包 `TorchMCFLIRT` 估计每帧到 SBRef 的刚体运动，使用三次 B 样条重采样 BOLD，求 EPI 均值和脑掩膜，按整段掩膜内第 50 百分位缩放到 10000，再做高斯加权局部直线高通。独立调用缺少 SBRef 时仍以 BOLD 中间帧为参考；提供 `reference_image` 时以其作为 HMC 目标，并保存为 `example_func`。完整 volume 会显式传入其生成的稳健参考，避免掩膜、HMC 和 BBR 独立选择不同目标。没有场图/GDC warp 时直接使用 TorchMCFLIRT 的 Constant 样条和原输出类型转换；提供共享形变时，将运动矩阵与形变组合后只采样一次。场图估计不包含在本函数内。

独立调用如未指定掩膜，`brain_extraction="auto"` 在 CUDA 上调用本包的 [`feat_scaling`](../feat/README.md)，在 CPU 上使用 SynthStrip。CUDA 路径用校正后 EPI 均值计算 BET 表面，分数阈值为 0.3。先取 BET 掩膜外置零后的全序列第 2 和第 98 百分位，按 `p2 + 0.1 × (p98 − p2)` 筛选全时段达到阈值的正值体素。在这个严格掩膜内估计所有体素、所有时间点的中位强度并缩放至 10000，再将严格掩膜按 3×3×3 邻域扩张一层作为输出掩膜。只有输出掩膜内的时间序列进入高通计算，掩膜外回填零。

`brain_extraction="feat"` 明确选择上述 CUDA 实现。`"synthstrip"` 和 `"otsu"` 分别选用 PyTorch SynthStrip 和 Otsu 掩膜。显式给出的 `brain_mask` 优先，必须位于运动参考网格。这三种情况均在各自最终掩膜内估计中位强度，不再扩张。完整 `fMRIVolume_pipeline` 会对运动参考先运行 SynthStrip，并通过 `brain_mask` 传给本函数，保留原有体积流程的掩膜选择。

```mermaid
flowchart LR
    BIDS["单 run BIDS 与参考图"] --> MOTION["TorchMCFLIRT：运动矩阵与单次重采样"]
    MOTION --> MASK["CUDA 默认 BET 与时间交集"]
    MASK --> SCALE["严格掩膜 p50 缩放至 10000"]
    SCALE --> DILATE["扩张一层得到输出掩膜"]
    MOTION --> FIXED["显式掩膜或指定脑提取算法"]
    FIXED --> OTHER["采用对应掩膜估计 p50 和缩放"]
    DILATE --> HIGH["掩膜内高斯局部直线高通，保留均值"]
    OTHER --> HIGH
    HIGH --> OUT["filtered BOLD、均值、掩膜与运动参数"]
```

## Python 调用、输入输出与参数

输入必须包括 `dataset_description.json`、3D T1w、4D BOLD 和 BOLD JSON 的 `TaskName`、`RepetitionTime`。T1w 在此函数只检查，不进入配准；完整流程由 [总入口](README.md)处理。`locate_bids_inputs` 返回 `BIDSInputs.bold`、`t1w_images`、`sbref`、`fieldmaps`、`tr`、`bold_metadata` 和所用 JSON 路径。多 run 的 `session/run/acquisition/direction/reconstruction/echo` 必须指定到唯一一份 BOLD。识别到关联场图但未提供形变时会报错。

```python
from fnit import run_feat_core

feat = run_feat_core(
    bids_root="/absolute/path/bids",              # 原始 BIDS 根目录
    output_dir="/absolute/path/sub-0001.feat",   # FEAT 核心输出目录
    subject="0001",                              # BIDS sub 标签，不含 sub-
    session=None,                                 # ses 标签；无 session 时为 None
    task="rest",                                 # task 标签
    run=None,                                    # run 标签；多个 run 时指定
    acquisition=None,                            # acq 标签；多个候选时指定
    direction=None,                              # dir 标签；多个候选时指定
    reconstruction=None,                         # rec 标签；多个候选时指定
    echo=None,                                   # echo 标签；多个候选时指定
    reference_image=None,                          # 可选有限3D目标，必须与原BOLD同网格
    brain_mask=None,                             # 已对齐 EPI 参考的 3D 掩膜；None 则运行默认脑提取
    brain_extraction="auto",                     # CUDA 默认 feat，CPU 默认 synthstrip，可指定 otsu
    synthstrip_weights=None,                     # 仅 SynthStrip 需要权重，None 从配置解析
    spatial_warp=None,                           # 可选 FSL dense/FNIRT warp；None 时只做运动重采样
    postmat=None,                                # warp 参考空间→最终参考网格的 FLIRT 矩阵
    highpass_cutoff_seconds=100.0,               # 高通截止周期，秒
    device="cuda:0",                             # PyTorch 设备；None 自动选择
    batch_size=8,                                # 带共享 warp 时每批帧数；motion-only 不使用
    motion_iterations=(1, 1, 1),                 # 8/4/4 mm 各一次 Brent 坐标优化轮回
    overwrite=False,                             # 已存在最终输出时是否覆盖
)
print(feat.filtered_func_data)                   # X×Y×Z×T float32，原生 EPI 网格
print(feat.motion_matrices)                      # 每帧的 4×4 FLIRT 矩阵目录
print(feat.intensity_factor)                     # 整段强度乘数
```

| 文件或返回值 | 含义 |
|---|---|
| `example_func.nii.gz` | 3D SBRef，或 BOLD 中间帧；运动参考网格。 |
| `mc/prefiltered_func_data_mcf.mat/MAT_0000` 等 | 逐帧输入→参考的 4×4 FLIRT scaled-mm 矩阵，从 0 编号。 |
| `mc/prefiltered_func_data_mcf.par` | T×6 文本，旋转弧度和平移毫米。 |
| `prefiltered_func_data_unwarp_mean.nii.gz` | 运动与可选形变单次插值后的 3D 均值。无 warp 时也保留该文件名。 |
| `mask.nii.gz` | 同 EPI 参考网格的 3D uint8 掩膜。 |
| `filtered_func_data.nii.gz` | 掩膜、整段强度缩放及高通后的 4D float32 BOLD，保留 TR。 |
| `mean_func.nii.gz` | 上一文件的 3D 时间均值。 |
| `FeatCoreResult.unwarp_applied` | 有无使用 `spatial_warp` 的布尔值；不是自动估计场图的标志。 |

## 命令行调用

`run_feat_core` 的独立入口目前是上述 Python 函数。运动校正的独立命令行见 [`fnit mcflirt`](../mcflirt/README.md)；完整 BIDS→MNI 体积命令行为 [`fnit-fmri volume`](README.md)，它包含本页 FEAT 核心步骤。CLI 的各项参数与完整示例见[体积命令行](README.md#命令行调用)。

## 原软件调用

| FNIT 函数 | 输入、输出 | 相应 FSL 命令 |
|---|---|---|
| `TorchMCFLIRT.run` | 4D BOLD、3D SBRef；返回 T×6 原 `.par` 参数、T×4×4 FLIRT 矩阵及可选校正图。 | `mcflirt -in BOLD -reffile SBREF -out mcf -mats -plots -spline_final`；默认 8/4/4 mm、原 NCC、相邻帧初值、Brent 优化。 |
| `apply_motion_warp` | BOLD、参考、逐帧 FLIRT 矩阵、可选共享 warp/postmat；返回参考网格 4D NIfTI。独立调用默认三线性；带共享 warp 的 FEAT 使用周期边界 CPU 三次 B 样条，无 warp 的 FEAT 直接使用 TorchMCFLIRT 最终采样。 | MCFLIRT `-spline_final`；若同时给定空间 warp，对应 FEAT 的 `applywarp --premat=... --warp=... --postmat=... --interp=spline`。 |
| `feat_scaling` | 校正后 4D BOLD 和仿射矩阵，返回缩放乘数、BET 和严格掩膜。核心流程用严格掩膜估计乘数，并扩张得到最终掩膜。 | `bet2 mean_func bet -f 0.3 -n -m`、`fslstats masked -p 2 -p 98`、`fslmaths masked -thr THRESHOLD -Tmin -bin strict`、`fslstats mcf -k strict -p 50`、`fslmaths strict -dilF mask`。 |
| `epi_brain_mask` | 3D EPI 均值→uint8 掩膜，仅在选择 `otsu` 时使用。 | FEAT 的 BET 加后续强度阈值、时间交集与扩张步骤；算法不同。 |
| `grand_mean_scale` | 4D 数组和同网格掩膜→缩放 4D 数组及乘数。 | `fslstats input -k mask -p 50`，随后 `fslmaths input -mul factor output`。 |
| `gaussian_highpass` | 4D 数组和体积单位 sigma→同形状 4D 数组。 | `fslmaths input -bptf sigma -1 -add tempMean output`。 |
| `scale_nifti`、`highpass_nifti` | 对应路径版；写 NIfTI，返回因子或路径。 | 上述 `fslmaths` 文件命令。 |

以下独立子函数示例以 BIDS run 含 SBRef 为例；若缺少 SBRef，直接调用 `run_feat_core` 会自动使用 BOLD 中间帧。所有 `/absolute/path/` 路径均需换成实际文件。

```python
import nibabel as nib
import numpy as np
from fnit import locate_bids_inputs, TorchMCFLIRT
from fnit.fmri.mask import epi_brain_mask
from fnit.feat.temporal import grand_mean_scale, gaussian_highpass, scale_nifti, highpass_nifti

inputs = locate_bids_inputs(
    bids_root="/absolute/path/bids",    # 原始 BIDS 数据集根目录
    subject="0001",                    # sub 标签，不含 sub-
    session=None,                      # ses 标签；无会话实体用 None
    task="rest",                       # task 标签
    run=None,                          # run 标签；多个 run 时填写具体值
    acquisition=None,                  # acq 标签；有多个候选时填写
    reconstruction=None,               # rec 标签；有多个候选时填写
    direction=None,                    # dir 标签；有多个候选时填写
    echo=None,                         # echo 标签；有多个候选时填写
)
# inputs.bold 是 4D 路径；inputs.t1w_images 是全部 T1w 路径；inputs.sbref 可为 None；
# inputs.fieldmaps 是关联场图路径元组；inputs.tr 为秒；bold_metadata 和 bold_sidecars 给出来源。
assert inputs.sbref is not None, "本段独立子函数示例要求 SBRef；缺失时请调用 run_feat_core"

motion = TorchMCFLIRT(device="cuda:0").run(
    input_bold=inputs.bold,              # 4D BOLD 路径，X×Y×Z×T
    reference=inputs.sbref,              # 同网格 3D SBRef
    stage_iterations=(1, 1, 1),          # 8/4/4 mm 各一次坐标优化轮回
    interpolation="spline",             # 本例匹配原 MCFLIRT -spline_final
    resample=True,                       # 同时返回校正后的 NIfTI
)
aligned = motion.corrected                # 未缩放的 uint16 输入得到 int32，带缩放整数得到 float32
# motion.parameters 是 T×6 原 .par 参数；motion.matrices 是 T×4×4 FLIRT 矩阵。
mean_epi = nib.Nifti1Image(
    np.asarray(aligned.dataobj).mean(axis=3), aligned.affine
)
epi_mask = epi_brain_mask(
    reference=mean_epi,                 # 运动校正后 3D EPI 时间均值
    dilation=2,                        # 二值脑区向外扩张的体素层数
)
scaled, factor = grand_mean_scale(
    data=np.asarray(aligned.dataobj) * (np.asarray(epi_mask.dataobj) > 0)[..., None],  # 掩膜外置零
    mask=np.asarray(epi_mask.dataobj), # 同网格 3D 二值脑掩膜
    target_median=10000.0,             # 掩膜内全部时空值的目标中位强度
)
filtered = gaussian_highpass(
    data=scaled,                        # 已缩放的 4D BOLD 数组
    sigma_volumes=100.0 / (2 * inputs.tr), # 100 秒截止周期换算成体积单位
    device="cuda:0",                   # 计算设备；没有 GPU 时填写 cpu
    voxel_chunk=8192,                  # 一批计算的体素数
    preserve_mean=True,                # 高通后加回各体素原时间均值
)
factor_from_file = scale_nifti(
    input_path="/absolute/path/aligned.nii.gz", # 待缩放 4D NIfTI
    mask_path="/absolute/path/mask.nii.gz",     # 同网格 3D 掩膜
    output_path="/absolute/path/scaled.nii.gz", # 缩放后的 4D 文件
    target_median=10000.0,                     # 目标中位强度
)
filtered_path = highpass_nifti(
    input_path="/absolute/path/scaled.nii.gz",   # 待高通的 4D 文件
    output_path="/absolute/path/filtered.nii.gz", # 高通后的 4D 文件
    cutoff_seconds=100.0,                      # 高通截止周期，秒
    tr_seconds=inputs.tr,                      # TR，秒；None 时读 NIfTI header
    device="cuda:0",                          # 计算设备；没有 GPU 时填写 cpu
    voxel_chunk=8192,                         # 一批计算的体素数
    preserve_mean=True,                       # 是否加回逐体素时间均值
)
```

`MCFLIRTResult.parameters` 是 T×6 原 MCFLIRT 参数，`matrices` 是 T×4×4 输入→参考 FLIRT 矩阵；`corrected` 只在 `resample=True` 时返回。以上独立演示显式使用 Otsu 掩膜；完整 volume 默认使用 SynthStrip。`apply_motion_warp` 与 `epi_brain_mask` 返回 NiBabel 影像；`grand_mean_scale` 返回 4D 数组与乘数，`gaussian_highpass` 返回 4D 数组。

## 最新真实数据精度、耗时与脑图

### 独立入口的对照口径

完整保留每次采集的全部帧，每个软件独立估计刚体运动、掩膜与缩放系数。输入为同一份原始 BOLD，使用相同的中间帧、三次样条和 100 秒高通截止周期。时间包含启动、读写及输出，排除等卡、输入校验与离线评分。掩膜报告 Dice，时间序列在基线、候选和 FSL 三方掩膜交集内逐体素去均值后计算合并相关。另保留两两交集和并集的结果，核对边缘差异。该口径不含场图估计、标准空间配准、ICA 或表面投射。

### 2026-12-20 H200 标准十人复测

[ds000114](https://openneuro.org/datasets/ds000114) 的十人各取一次 ses-test 的 fingerfootlips 任务态 BOLD，共 1,840 帧。两版 FNIT 按上述独立入口重新计时，沿用同输入的 FSL 输出和历史计时。各列为十次平均值，FSL 各阶段包含独立命令的启动和读写。

| 实现 | 墙钟（秒） | 运动校正（秒） | 高通（秒） | 掩膜 Dice | 强度系数绝对偏差 |
|---|---:|---:|---:|---:|---:|
| FSL（历史对照） | 62.702 | 47.139 | 6.711 | — | — |
| FNIT `ec7663c3` | 9.737 | 3.821 | 0.145 | 0.832690 | 1.64824% |
| FNIT `d7f80606` | 8.028 | 3.087 | 0.076 | 0.998952 | 0.00000% |

新版在 10/10 次扫描中更快，总耗时减少 17.56%，按总耗时比提速 1.213 倍。FSL 历史耗时为新版的 7.811 倍。新版生成掩膜和缩放强度平均用时 0.507 秒，保存图像由 0.777 秒降至 0.257 秒。

| 评分区域 | 基线时序 r | 新版时序 r | 基线 MAE | 新版 MAE |
|---|---:|---:|---:|---:|
| 三方掩膜共同区域 | 0.99888081 | 0.99888081 | 165.182 | 4.464 |
| 各版分别与 FSL 的交集 | 0.99888081 | 0.99861993 | 165.182 | 4.910 |
| 掩膜并集 | 0.91398086 | 0.99817998 | 640.632 | 7.040 |

三方共同区域固定了评分体素，两版时序相关在表中精度下持平。各版分别与 FSL 取交集时，掩膜变化会改变纳入的边缘体素，时序相关略降。三个区域的 MAE 均下降。时序 r 在各体素去时间均值后合并计算，MAE 使用滤波后的实际强度。

### ON-Harmony 全量对照（历史版本）

[ON-Harmony v2.0.1](https://doi.org/10.18112/openneuro.ds004712.v2.0.1) 共 20 人、165 次访视、184 条静息态序列。此前从 `5355afe0` 到 `669cbe71`，每条平均耗时由 60.763 秒降至 38.762 秒，FSL 为 399.837 秒。掩膜 Dice 从 0.902537 升至 0.997988。三方共同区域时序 r 从 0.81390427 升至 0.99949888，各版分别与 FSL 的交集时序 r 从 0.81390869 升至 0.99948296。

### 2026-12-18 H200 标准十人实测

使用 [ds000114](https://openneuro.org/datasets/ds000114) 的 ses-test、fingerfootlips 任务态 BOLD，每人一次，合计 1,840 帧。各自从相同的原始 BOLD 开始，FSL 独立调用 MCFLIRT、BET2、fslmaths 和 fslstats。掩膜用 BET2 的 `-f 0.3`，在阈值筛选后、膨胀前取中位数，目标强度为 10,000。每列为十次平均值。

| 实现 | 墙钟（秒） | 运动校正（秒） | 高通（秒） | 掩膜 Dice | 强度系数绝对偏差 | 共同区时序 r | 共同区 MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| FSL | 62.702 | 47.139 | 6.711 | — | — | — | — |
| FNIT `5355afe0` | 16.904 | 5.698 | 0.273 | 0.832690 | 1.64824% | 0.99888081 | 165.182 |
| FNIT `669cbe71` | 14.466 | 4.743 | 0.150 | 0.998952 | 0.00000% | 0.99888081 | 4.464 |

按配对总耗时计算，新版相对基线提速 1.169 倍，十次中九次更快。新版生成掩膜并完成强度缩放平均用时 0.813 秒，输出保存用时从 1.379 秒降至 0.561 秒。FNIT 对调用前后做 CUDA 同步，FSL 计独立命令进程时间，包含读写及运动 RMS 输出。各阶段边界不同。

三方共同掩膜内，先逐体素去时间均值再算合并相关。MAE 按滤波后实际强度计算，保留尺度差异。分别用各版与 FSL 的两两交集计算时，时序 r 从 0.998881 降至 0.998620，MAE 从 165.182 降至 4.910。改用并集，时序 r 从 0.913981 升至 0.998180，MAE 从 640.632 降至 7.040。交集变化会改变边缘体素的构成。

### 历史完整 volume 的 FEAT 阶段

2026-10-02 公共入口版从同一原始 BIDS 完整处理 **490 帧**，新目录、解剖缓存关闭、额外 WM/CSF/运动回归关闭。在共享 H100、8 CPU 线程上，FNIRT/SynthMorph 完整 volume 中的 FEAT 分别观测 **88.85 / 64.91 s**，包括运动、采样、缩放、高通和阶段保存；SBRef 脑提取另计。对同后端冻结 FNIT 的完整科学输出逐位相同。完整时间、配置和脑图见[volume 实测](README.md#latest-real-benchmark)，运动脑图见 [MCFLIRT](../mcflirt/README.md)。

### 原软件同输入控制

下表绑定 `1eb9c417` 的真实 **88×88×64×490** BOLD/SBRef，TR 0.735 s，原参照使用相同 SynthStrip 掩膜；它检验运动、缩放与高通，不是本次新运行。

| 控制范围 | 对原软件的真实结果 | 原计时范围 |
|---|---|---|
| 完整 GPU 运动估计与采样 | 时间 r mean/median **0.99957825 / 0.99983382**；脑内 pull RMS mean **0.00881 mm**，双方 int32。 | 当时完整 FEAT **973.12 s**，未单独分离运动函数。 |
| 完整 490 帧 CPU 运动估计 | pull RMS mean **0.00906 mm**，max **0.02603 mm**。 | **387.60 s**不含采样/写盘；原 MCFLIRT **326.10 s**包含二者。 |
| 固定原矩阵文本的 8 帧样条 | 时间 r mean **0.999998725**，RMSE **0.28163**；整数值 **93.54%**相同。 | CPU 采样 **1.49 s**；未取得未量化的原内存矩阵。 |
| 固定运动输出的完整强度缩放 | 因子同为 **1.4359563469270533**，全部值相同。 | 独立单步控制。 |
| 固定原输入的完整高通 | 时间 r median **0.999999999999144**，RMSE **0.000505985**。 | GPU **7.642 s**含传输与返回，排除读入/哈希。 |

完整输出和源码见[运动报告](../../validation/mcflirt/full490_gpu.public.json)、[高通控制](../../validation/fmri/matched_highpass_control.public.json)。float32 代价差异仍会影响与 FSL 的平坦最优点；当前矩阵缓存/CUDA graph 保持旧 FNIT 数值，最新配对耗时见[MCFLIRT](../mcflirt/README.md)。

`cfb7beee` 的旧完整 volume 重新提取 EPI 掩膜时有 1 个边界体素差异，因此不能把固定掩膜高通的一致结论写为该独立整链全值一致，原结果见[该轮对照](../../validation/fmri/mcflirt_optimization.md)。公开 `spatial_warp/postmat` 分支仍可单独使用；默认 raw-BIDS volume 不调用它，完整官方同输入验证尚未完成，其周期样条也不能描述为 FSL Constant 的严格复现，见[采样审计](../../validation/fmri/resampling_audit_20261002/README.md)。

## 最近版本与 benchmark 记录

| 版本/日期 | 变化与报告 |
|---|---|
| 2026-12-20，`d7f80606` | 标准十人复测平均 8.028 秒，掩膜 Dice 0.998952。三方共同区域时序 r 持平，两两交集时序 r 略降。 |
| 2026-12-18 独立 FEAT 核心 | CUDA 默认复用本包的 BET 及膨胀前强度缩放。无外部参考时只解码一次完整 BOLD，保留整数 NIfTI 已解码的强度。高通仅处理掩膜内时间序列。 |
| 2026-10-02 文档整理 | 保留当前参数、原软件误差及共享 warp 的公开功能；历史瓶颈长表移至专属报告。 |
| `81f1bb3` | volume 完整 490 帧公开入口版，FEAT **88.85 / 64.91 s**；完整科学输出对同后端旧 FNIT 相同，见[该轮报告](../../validation/fmri/public_resamplers_20261002/README.md)。 |
| 独立 MCFLIRT 精确缓存/CUDA graph | 不改变 cost 次数或矩阵/运动输出，当前真数据配对见[MCFLIRT 更新](../mcflirt/README.md)。 |
| `cfb7beee` | 当时完整 volume FEAT **177.787 s**、API **707.287 s**，额外混杂回归开启；见[原阶段记录](../../validation/fmri/mcflirt_optimization_api.public.json)。 |
| 2026-10-01 FEAT 覆盖修复 | 长 run 被短 run 覆盖时，拟合成功后清理本函数旧 `MAT_数字`；真实 8→2 帧检查仅保留当前两份矩阵，参数/影像与新目录相同，用户附加文件保留。见[验证](../../validation/fmri/organization_20261001.public.json)。 |

早期 **728.28 s** 的分步骤瓶颈、单独运动和完整 pipeline 计时不混用，完整旧 profile 保留在[原报告](../../validation/fmri/feat_profile.public.json)。motion-only 最终采样逐帧执行，`batch_size` 控制公开共享 warp 路径；调大它不会改变 MCFLIRT 的 motion-only 执行。

## 参考文献与原实现

- [FSL FEAT 原实现](https://git.fmrib.ox.ac.uk/fsl/feat5) 和 [FSL BET 原实现](https://git.fmrib.ox.ac.uk/fsl/bet2)。
- Jenkinson et al., *Improved Optimization for the Robust and Accurate Linear Registration and Motion Correction of Brain Images*, NeuroImage 2002，[doi:10.1006/nimg.2002.1132](https://doi.org/10.1006/nimg.2002.1132)。
- [FSL MCFLIRT 使用与算法说明](https://pages.fmrib.ox.ac.uk/docs-881397/registration/mcflirt.html)；[原实现代码库](https://git.fmrib.ox.ac.uk/fsl/mcflirt)。

2026-10-04 参考图接入：新增 `reference_image=None`，显式目标的全部有限值和原 BOLD 网格经过检查；既有无显式目标的 standalone FEAT 行为保留。完整 volume 对同一参考的 HMC/BBR 传递控制通过，新真实 benchmark 见 [参考图专项](bold_reference.md)。旧 490 帧和十例时间继续绑定其原版本。
