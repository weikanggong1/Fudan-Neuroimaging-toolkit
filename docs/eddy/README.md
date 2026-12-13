# FNIT_eddy

> 统一 Python 入口：[`FNIT_eddy`](../API_REFERENCE.md)，从 `fnit` 导入。下文配置、结果类型和细分算子保留高级兼容接口。

| 项目 | 内容 |
|---|---|
| 输入 | 4D DWI、脑mask、PE采集参数、逐帧索引和bvec/bval |
| 输出 | 校正4D DWI、旋转梯度、运动/涡流参数与离群QC |
| 对应原软件 | FSL EDDY2111.0 volume-to-volume默认组合 |
| Python / CLI | TorchEDDY、run_ukb_eddy / fnit eddy、fnit-eddy |
| CPU / GPU | PyTorch CPU/CUDA；原始输入helper使用FNIT SynthStrip |

## 1. 功能简介

`TorchEDDY` 使用 PyTorch 实现 FSL EDDY 2111.0 的 UK Biobank volume-to-volume 路径：先配准 b0，再按 8 次迭代交替拟合球面 Gaussian process、检查离群切片和更新 DWI 的运动及二次涡流场，最后旋转 b-vector，替换离群切片并做 Jacobian 重采样。运行时只需 FNIT 的 Python 依赖，不调用 FSL。单次调用处理一个 4D DWI；多个被试由调用方安排作业。

此实现对应下面固定的 FSL 命令组合，不覆盖 EDDY 的 slice-to-volume、multi-band 或动态 susceptibility 选项。当前一例真实数据达到预设的图像和参数相关性阈值；完整数值、时间及未达到逐体素相同的部分见[验证记录](../../validation/eddy/README.md)。

## 2. Python 调用

```python
from fnit import FNIT_eddy
from fnit.eddy import EDDYConfig

input_diffusion_path = "/data/AP.nii.gz"  # 完整4D DWI
brain_mask_path = "/data/nodif_brain_mask.nii.gz"  # 同DWI网格3D脑mask
acquisition_parameters_path = "/data/acqparams.txt"  # PE方向与总读出时间
volume_acquisition_index_path = "/data/eddy_index.txt"  # N个一开始的acqp行号
gradient_directions_path = "/data/AP.bvec"  # FSL 3×N梯度方向
b_values_path = "/data/AP.bval"  # N个b值，s/mm²
corrected_output_prefix = "/data/eddy/data"  # 文件根名
eddy_config = EDDYConfig(output_fov="fsl_cuda")  # 对照 eddy_cpu 时可改为 "fsl_cpu"
eddy_result = FNIT_eddy(device="cuda:0", config=eddy_config).run(
    imain=input_diffusion_path, mask=brain_mask_path,
    acqp=acquisition_parameters_path, index=volume_acquisition_index_path,
    bvecs=gradient_directions_path, bvals=b_values_path,
    out=corrected_output_prefix, gp_seed=12345,  # 固定GP种子便于复核
)
```

### 输入数据格式

| 参数 | 输入含义 | 格式与要求 |
|---|---|---|
| `imain` | 待校正的单被试 DWI | 4D NIfTI，第四维为 N 个 volume |
| `mask` | 用于 GP 拟合和离群切片判断的脑掩膜 | 与 `imain` 前三维同网格的 3D NIfTI |
| `acqp` | 每种采集的相位编码方向和总读出时间 | 每行 4 列：PE 的 x/y/z 分量和秒数 |
| `index` | 每个 volume 使用 `acqp` 的哪一行 | N 个从 1 开始的整数，顺序与 DWI 相同 |
| `bvecs` | 扩散梯度方向 | FSL 3×N 文本矩阵 |
| `bvals` | 每个 volume 的 b-value | N 个数值，与 DWI 顺序相同 |
| `topup` | TOPUP 的场系数和运动参数前缀 | 例如 `fieldmap_out`，读取同名前缀的 `_fieldcoef.nii.gz` 和 `_movpar.txt`；无反向 PE 数据时可设 `None`，此时不施加 TOPUP 场 |
| `ref_scan_no` | 固定运动参考帧 | 从 0 开始的 volume 编号；默认 0 |
| `gp_seed` | GP 选点的随机种子 | 做逐次比较时与 FSL `--initrand` 取相同整数；默认 `None`，按当前时间选种子 |
| `out` | 输出文件前缀 | 例如 `eddy/data`，不是目录或 NIfTI 文件名 |

### 输入参数

| 参数 | 必需 | 类型 | 默认值 | 含义 |
|---|---|---|---|---|
| `device` | 否 | str / torch.device / None | `'cuda:0'` | 计算设备；显式 CUDA 不可用时报错。 |
| `config` | 否 | EDDYConfig / None | `None` | 构造 TorchEDDY 的配置；None 使用下表默认值，Python 不接收配置文件名。 |
| `imain` | 是 | str / Path | 无 | 完整 4D DWI 的 NIfTI 文件；不直接接收内存数组或影像对象。 |
| `mask` | 是 | str / Path | 无 | 与DWI前三维同shape/affine的3D脑掩膜。 |
| `acqp` | 是 | str / Path | 无 | 每行PE向量三分量+总读出时间(秒)。 |
| `index` | 是 | str / Path | 无 | N个从1开始的acqp行号。 |
| `bvecs` | 是 | str / Path | 无 | FSL 3×N梯度方向，无量纲。 |
| `bvals` | 是 | str / Path | 无 | N个b值，s/mm²。 |
| `topup` | 否 | 路径 / None | `None` | TOPUP系数和movpar文件前缀；None不校正susceptibility。 |
| `ref_scan_no` | 否 | int / None | `None` | 零起始运动参考帧；None使用配置默认0。 |
| `gp_seed` | 否 | int / None | `None` | GP选点种子；None按时间初始化。 |
| `out` | 是 | 路径 | 无 | 结果文件根名/前缀。 |
| `overwrite` | 否 | bool | `False` | 是否覆盖已有结果，默认保护原文件。 |

### 配置参数

| 参数 | 必需 | 类型 | 默认值 | 含义 |
|---|---|---|---|---|
| `niter` | 否 | int | `8` | EDDY迭代数。 |
| `fwhm_mm` | 否 | tuple[float, ...] | `(10.0, 8.0, 4.0, 2.0, 0.0, 0.0, 0.0, 0.0)` | 各轮/层平滑FWHM，mm。 |
| `ff` | 否 | float | `10.0` | GP预测噪声放大系数。 |
| `nvoxhp` | 否 | int | `1000` | GP超参数拟合脑体素数。 |
| `ol_nstd` | 否 | float | `4.0` | 离群切片标准差阈值。 |
| `ol_nvox` | 否 | int | `250` | 离群切片最小脑体素数。 |
| `ref_scan_no` | 否 | int | `0` | 默认零起始参考帧。 |
| `gp_nm_maxiter` | 否 | int | `500` | GP超参数Nelder–Mead最大迭代数。 |
| `b0_threshold` | 否 | float | `100.0` | b0判定阈值，s/mm²。 |
| `shell_tolerance` | 否 | float | `100.0` | b-shell容差，s/mm²。 |
| `use_tf32` | 否 | bool | `True` | CUDA默认允许TF32。 |
| `spline_precision` | 否 | float | `1e-08` | 样条预滤收敛阈值。 |
| `enable_post_eddy_shell_alignment` | 否 | bool | `True` | 开启EDDY后shell对齐。 |
| `outlier_statistics` | 否 | str | `"pooled"` | `pooled` 将全部 DWI 切片合并估计残差均值和标准差。`shell` 根据 `shell_tolerance` 分壳，分别估计两项统计量。`final_shell` 保留合并统计的运动估计，仅在最终复核中分壳并按最终列表重建。b0 均不参与。 |
| `offset_model` | 否 | str | `"linear"` | `linear` 以当前帧的扩散梯度拟合常数场偏移，分离相位编码方向的运动。`none` 适用于未提供 TOPUP 场的对照，只求 6 个运动和 9 个涡流参数，第 16 列保持为零。 |
| `output_fov` | 否 | str | `"fsl_cuda"` | 最终重采样的视野规则。`fsl_cuda` 排除恰好落在首末体素中心的坐标，`fsl_cpu` 保留端点，容差为 10⁻⁸ 体素。两种规则都可在 CPU 或 GPU 上执行。 |

最终视野由所有帧的有效区域取交集。裁切数据时，首尾体素可能包含较强的脑信号。匹配 FSL CPU 结果时可选择 `output_fov="fsl_cpu"`。该选项只改变最终掩膜，运动估计、梯度旋转和离群检测保持不变。输出的 `.eddy_qc.json` 会记录所选规则。[边界判定和固定参数复核](../../validation/eddy/optimizations/20261213_h200/fov/README.md)

`outlier_statistics="shell"` 对每轮检查和最后一次检查均生效。每壳排除上轮离群和有效体素数不足的切片，用有效体素数加权求均值。方差的分母为合格切片数减一。切片的标准误差按有效体素数的平方根缩放。`offset_model="none"` 跳过每轮场偏移分离和相应的两次参考帧变换，全部迭代结束后仍统一到指定参考帧。两项均写入 `.eddy_qc.json`，与最终视野规则相互独立。

下面的配置可在前例中替换 `eddy_config`，复测双壳、无 TOPUP 数据。需要保持原运动和旋转梯度时可改为 `outlier_statistics="final_shell"`。无场偏移的独立消融另设 `offset_model="none"`。每轮平滑宽度与下文两轮原版命令对应。

```python
eddy_config = EDDYConfig(
    niter=2, fwhm_mm=(4.0, 0.0),  # 两轮，半高全宽以毫米为单位
    outlier_statistics="shell",    # 在各扩散壳内估计离群阈值
    offset_model="linear",         # 固定旧版场模型，单独检验离群统计
    output_fov="fsl_cuda",         # 与既有双壳评估保持相同视野
)
```

### 原始输入和脑掩膜准备

`run_ukb_eddy`封装准备和校正，返回(result,inputs)。校正b0均值交给FNIT SynthStrip，固定border=1mm/no_csf=False；没有TOPUP iout时只平均b<100帧。不会把完整DWI一起平均。

| 参数 | 必需 | 类型 | 默认值 | 含义 |
|---|---|---|---|---|
| `raw_dir` | 是 | 路径 | 无 | 含AP/PA影像和采集侧文件的单被试目录。 |
| `topup_dir` | 是 | 路径 | 无 | 已有TOPUP结果和acqparams目录。 |
| `output_dir` | 是 | 路径 | 无 | 本次调用的多文件输出目录。 |
| `device` | 否 | str / torch.device / None | `None` | 计算设备；显式 CUDA 不可用时报错。 |
| `overwrite` | 否 | bool | `False` | 是否覆盖已有结果，默认保护原文件。 |
| `synthstrip_weights` | 否 | 路径 / None | `None` | 标准SynthStrip权重；None按本地解析器查找。 |
| `ref_scan_no` | 否 | int / None | `None` | 零起始运动参考帧；None使用配置默认0。 |
| `gp_seed` | 否 | int / None | `None` | GP选点种子；None按时间初始化。 |

AP目录含AP.nii.gz/AP.bval/AP.bvec；topup目录含acqparams、fieldcoef/movpar与可选iout。ref_scan_no=None自动选b0，显式值须指向b<100帧；直接TorchEDDY使用调用者mask。

### 输出

```text
eddy/
├── data.nii.gz
├── data.eddy_rotated_bvecs
├── data.eddy_parameters
├── data.eddy_movement_rms
├── data.eddy_restricted_movement_rms
├── data.eddy_outlier_map
├── data.eddy_outlier_n_stdev_map
├── data.eddy_outlier_n_sqr_stdev_map
├── data.eddy_outlier_report
└── data.eddy_qc.json
```

| 文件 | 形状或内容 | 用途 |
|---|---|---|
| `data.nii.gz` | X×Y×Z×N，原 DWI 网格 | 校正后的 4D DWI；`result.corrected` |
| `data.eddy_rotated_bvecs` | 3×N | 按逐帧运动旋转的梯度方向；`result.rotated_bvecs` |
| `data.eddy_parameters` | N×16 | 前 3 列平移 mm、后 3 列旋转 rad、最后 10 列二次涡流场系数；`result.parameters` |
| `data.eddy_movement_rms` | N×2 | 相对参考位姿和前一 volume 的位移 RMS，mm；`result.movement_rms` |
| `data.eddy_restricted_movement_rms` | N×2 | 去掉 PE 平移参数后按全 3D 位移计算的 RMS，mm；`result.restricted_movement_rms` |
| `data.eddy_outlier_map` | N×Z，0/1 | 每帧每切片的离群标记；`result.outlier_map` |
| `data.eddy_outlier_n_stdev_map`、`data.eddy_outlier_n_sqr_stdev_map` | 各 N×Z | 切片残差标准差分数及平方分数；对应 `result` 同名字段 |
| `data.eddy_outlier_report` | 文本 | 离群切片的帧、切片及分数；`result.outlier_report_lines` |
| `data.eddy_qc.json` | JSON | FNIT 额外保存的运行配置及迭代记录；`result.qc` |

校正NIfTI为float32，与imain shape/affine相同，仍为原始DWI空间；参数每行对应输入帧。相位编码空间轴须统一，符号/读出时间可按index区分。梯度旋转依据对应逐帧运动，不改变b值。

## 3. 命令行调用

```bash
fnit eddy \
  --imain AP.nii.gz \
  --mask nodif_brain_mask.nii.gz \
  --topup fieldmap_out \
  --acqp acqparams.txt \
  --index eddy_index.txt \
  --bvecs AP.bvec \
  --bvals AP.bval \
  --out eddy/data \
  --ref-scan-no 0 \
  --gp-seed 12345 \
  --output-fov fsl_cuda \
  --device cuda:0
```

| CLI 参数 | Python 参数 | 含义 |
|---|---|---|
| `--imain / --mask` | `imain / mask` | DWI和同网格mask |
| `--acqp / --index / --bvecs / --bvals` | `acqp / index / bvecs / bvals` | 采集与梯度 |
| `--topup / --out` | `topup / out` | 上游场前缀和输出前缀 |
| `--ref-scan-no / --gp-seed` | `ref_scan_no / gp_seed` | 参考帧和种子 |
| `--outlier-statistics` | `config.outlier_statistics` | `pooled` 合并 DWI，`shell` 全程按扩散壳估计离群阈值，`final_shell` 仅在最终复核分壳。 |
| `--offset-model` | `config.offset_model` | `linear` 分离场偏移和运动，`none` 跳过常数场拟合。 |
| `--output-fov` | `config.output_fov` | 最终视野的边界规则。直接输入和 `--raw-dir` 模式均可指定。 |
| `--raw-dir / --topup-dir / --output-dir` | `raw_dir / topup_dir / output_dir` | 原始输入helper模式 |
| `--synthstrip-weights` | `synthstrip_weights` | helper权重 |
| `--device / --overwrite` | `device / overwrite` | 设备与覆盖 |

在直接输入模式中省略 `--topup`，增加 `--outlier-statistics shell --offset-model linear` 即可使用上述统计和场偏移选项。命令行仍采用默认八轮，下面的两轮消融使用 Python 配置。

## 4. 原软件调用

历史八轮对照使用下面的 FSL CUDA 命令。本次 H200 的[两轮原软件命令](../../validation/eddy/optimizations/20261213_h200/README.md)使用独立的 `eddy_cpu`。

```bash
eddy_cuda10.2 \
  --imain=AP.nii.gz --mask=nodif_brain_mask.nii.gz \
  --topup=fieldmap_out --acqp=acqparams.txt --index=eddy_index.txt \
  --bvecs=AP.bvec --bvals=AP.bval --out=eddy/data \
  --ref_scan_no=0 --initrand=12345 \
  --flm=quadratic --resamp=jac --slm=linear --niter=8 \
  --fwhm=10,8,4,2,0,0,0,0 --ff=10 --sep_offs_move \
  --nvoxhp=1000 --repol --rms
```

`--flm=quadratic` 拟合 10 参数二次涡流场；`--resamp=jac` 在重采样时校正局部体积变化；`--slm=linear` 对涡流参数施加线性 shell 模型。`--fwhm` 指定 8 轮平滑尺度，`--ff` 控制 GP 预测中的噪声放大，`--sep_offs_move` 分离 PE 方向的场偏移与运动。`--nvoxhp` 指定 GP 超参数拟合选取的脑体素数，`--repol` 替换离群切片，`--rms` 写出运动位移。`--initrand` 只用于使这次对照可复核。

双壳消融使用 FSL 2602.0 的独立 CPU 参考。该版本默认在壳内统计离群切片，无 TOPUP 和其他外加场时不拟合常数场偏移。命令行打印出的 `--offset_model=linear_lag` 仅在模型有常数场时才参与分离，不能据此断定无场输入会执行该模型。可核对 [ECScanManager](https://git.fmrib.ox.ac.uk/fsl/eddy/-/blob/2602.0/ECScanClasses.cpp) 和 [ReplacementManager](https://git.fmrib.ox.ac.uk/fsl/eddy/-/blob/2602.0/EddyHelperClasses.cpp)。

```bash
eddy_cpu diffusion --imain=dwi.nii --mask=mask.nii --acqp=acqparams.txt \
  --index=index.txt --bvecs=bvec --bvals=bval --out=native \
  --flm=quadratic --slm=linear --resamp=jac --niter=2 --fwhm=4,0 \
  --ff=10 --initrand=12345 --nvoxhp=1000 --repol --nthr=8
```

## 5. 最新精度和运行时间

### 2026-12-13 四名新参与者的独立复测

[独立数据集与一键命令](../../validation/standard/independent/README.md)固定了 4 位未参加原 10 人评估的 ds003138 参与者，前两人用于开发，后两人预留。旧版为 [68ad3c15](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/commit/68ad3c15420e0455e6183819836540fd1d44fabd)。本次主对照只改变离群统计，采用两轮、双壳 52 帧、无 TOPUP，固定 `offset_model="linear"`、随机种子 12345、最终视野 `fsl_cuda`。原版为 FSL 2602.0 的 `eddy_cpu`，使用 8 线程。FNIT 在同主机同一张共享 H200 上按 1、4 号先旧版，2、3 号先新版的顺序运行，使用 4 个 CPU 线程，峰值分配 3.16 GB。

| 数据 | 原版 CPU 秒 | 旧版 → 全程分壳秒 | CPU / 分壳 | 判定分歧 | 阳性 Dice | 脑内 MAE | 脑内 r |
|---|---:|---:|---:|---:|---:|---:|---:|
| 开发 2 人 | 1626.08 | 45.25 → 48.95 | 33.19× | 47 → 2 | 0.2034 → 0.9333 | 1.2549 → 1.1702 | 0.99694 → 0.99729 |
| 留出 2 人 | 1963.61 | 47.34 → 48.34 | 40.53× | 38 → 6 | 0.4571 → 0.8750 | 1.3564 → 1.3328 | 0.99776 → 0.99787 |
| 新增 4 人合计 | 1689.19 | 47.24 → 48.70 | 34.76× | 85 → 8 | 0.3411 → 0.8974 | 1.3057 → 1.2515 | 0.99735 → 0.99758 |

时间与逐人速度比各取中位数。图像、运动和梯度误差按人等权。每人含 3,536 个帧与切片组合，两人合计 7,072，四人合计 14,144。Dice 用合并后的阳性计数。四人的脑内图像 MAE 均降低，平移 MAE 均值 0.06731 → 0.06575 mm，旋转 MAE 0.002574 → 0.002433 rad，bvec 分量 MAE 0.002203 → 0.002115。判定误差主要来自残差的统计范围。旧版 67 个误报全在 b1000，18 个漏报全在 b2000。分壳后共有 3 个误报和 5 个漏报，5 个漏报集中在 4 号。四人中位用时增加约 3.1%。[逐人配对](../../validation/standard/independent/summary-paired/cases.csv) · [逐壳计数](../../validation/standard/independent/summary-paired/shells.csv) · [汇总](../../validation/standard/independent/summary-paired/summary.csv)

![留出 3 号的两壳原版和绝对误差](../../validation/standard/independent/eddy.png)

左列为原版每壳各帧的平均信号，中、右为合并统计和全程分壳相对原版的平均绝对误差。图示第 34 层，数值来自该壳全部帧的完整脑掩膜。

**为什么保留三个选项**　[原 10 人全程分壳复测](paired_shell_20261213/README.md)中异常分歧从 124 降到 10，Dice 从 0.3673 升至 0.9398。但原 10 人图像 MAE 从 0.8655 升到 0.9114。第 4 人的 b2000 整壳旋转偏差明显。外层替换改变后续预测与配准输入，因而运动结果也随之改变。只在最终检查分壳时，先保留原运动估计与壳间配准，再用各壳的统计量重新判定离群，恢复校正前信号，仅应用最终替换列表。最终检测仍沿用上一轮排除项及已拟合的预测模型。[原 10 人末轮分壳复测](final_shell_20261213/README.md)中，运动、旋转方向与两份 RMS 文件 40/40 个摘要保持一致，10 人图像 MAE 均降低，均值 0.8524。分歧为 40，Dice 为 0.7917。该配置可保留原有运动估计。

全程分壳对照是预先指定的主结果。末轮分壳是附加诊断，不用于替换主结果。两种策略都保留原版 FSL 的参考输出，不在评分时重调阈值、去均值或按人选优。

### 三种统计策略的同机复测

在相同输入上打开 CUDA 分步计时，每人轮换运行 `pooled`、`shell` 和 `final_shell`。本组独立于上面的端到端配对，所有三种方案都使用本次提交的代码。与前一批相应模式的运行结果逐文件复核，12 次的 108 个科学输出摘要一致。末轮分壳与合并统计的 16 份运动参数、旋转梯度和两种 RMS 表逐字节一致。

| 新增 4 人 | H200 秒 | CPU / H200 | 分歧 / 14,144 | 误报 / 漏报 | 阳性 Dice | 脑内 MAE | 平移 MAE，mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pooled` | 37.27 | 52.89× | 85 | 67 / 18 | 0.3411 | 1.3057 | 0.06731 |
| `shell` | 48.63 | 37.79× | 8 | 3 / 5 | 0.8974 | 1.2515 | 0.06575 |
| `final_shell` | 47.48 | 41.48× | 33 | 30 / 3 | 0.6916 | 1.2887 | 0.06731 |

在留出两人中，末轮分壳将 38 处分歧降至 17 处，阳性 Dice 为 0.7302，脑内 MAE 为 1.3443。只在最后复核可以保留运动轨迹，但前几轮的预测模型已经接收了合并统计产生的替换结果。相比全程分壳，这种方案在本组有更多误报。共享 GPU 上同一模式的运行时间也有较大波动，不能将跨批次耗时变化归因于离群判断。

[按人分步计时](../../validation/standard/independent/summary-three/stages.csv) · [三组逐例表](../../validation/standard/independent/summary-three/cases.csv) · [按壳计数](../../validation/standard/independent/summary-three/shells.csv) · [分组汇总](../../validation/standard/independent/summary-three/summary.csv)



### 双壳数据上分开检查离群统计和场偏移

[OpenNeuro ds003138 1.0.1](https://openneuro.org/datasets/ds003138/versions/1.0.1) 前 3 人用于开发。每人 52 帧、68 层，包含 2 帧 b0、20 帧 b1000、30 帧 b2000。两轮均未使用 TOPUP。全部配置固定 `output_fov="fsl_cuda"` 和随机种子 12345。每人独立读取同一组 6 个输入文件，运行后再核对原版输入和结果的 SHA-256。默认配置重跑的 27 个科学输出文件与原归档逐文件相同。

| 离群统计 / 场偏移 | 异常切片判定差异 / 10,608 | 脑内 r | 图像 MAE | 平移 MAE (mm) | 旋转 MAE (rad) | bvec 分量 MAE | H200 中位秒数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| pooled / linear | 34 | 0.998254 | 1.0707 | 0.06217 | 0.001927 | 0.001712 | 45.51 |
| shell / linear | 3 | 0.998916 | 0.7751 | 0.05184 | 0.001034 | 0.000866 | 45.94 |
| pooled / none | 36 | 0.998611 | 0.8411 | 0.06061 | 0.001070 | 0.000878 | 19.93 |
| shell / none | 4 | 0.997970 | 1.1669 | 0.07714 | 0.002069 | 0.001865 | 19.50 |

此表使用原有逐帧有限差分和固定阻尼。各列为逐人平均，异常为计数之和，时间含文件读写。FSL CPU 8 线程中位数为 1,508.68 秒。H200 单卡运行，PyTorch 用 2 个 CPU 线程。两批运行时共享负载不同，耗时差不能归因于场偏移选项。单独启用分壳统计后，异常切片判定差异由 34 个减至 3 个。仅把无场参数数量调到与原版相同，图像和运动误差仍有可能增加。这三个开发样本不代表独立留出结果。


### 2026-12-13 · H200 同输入配对

在 [OpenNeuro ds003138](https://openneuro.org/datasets/ds003138/versions/1.0.1) 同一人的双壳数据上对比旧版 `760d6eea`、[新版 `6c4ea9e9`](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/commit/6c4ea9e9e559aa821bdb839ed21fbb20899d05e8) 与独立 FSL `eddy_cpu` 2602.0。两轮协议不带 TOPUP，固定种子 12345。每对 FNIT 使用同一张共享 H200，三对交替运行。表内为包含读写的秒数中位数。加速比按每对旧版除以新版，再取中位数。FSL 只运行一次，22 帧用 2 线程，52 帧用 8 线程。

| 输入 | 旧 FNIT 秒 | 新 FNIT 秒 | FSL CPU 秒 | 新版相对旧版 | FSL / 新版 | 前景 r | 前景 MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [全视野 52 帧](../../validation/eddy/optimizations/20261213_h200/full52.json) | 108.060 | 50.966 | 1636.089 | 2.24× | 32.10× | 0.998278 | 0.9214 |
| [裁切 22 帧](../../validation/eddy/optimizations/20261213_h200/crop22.json) | 49.687 | 27.099 | 303.728 | 2.19× | 11.21× | 0.988467 | 0.7631 |

两种输入共 6 对、54 份科研输出，新旧 FNIT 的 SHA-256 全部一致。全视野数据的平移 MAE 为 0.04638 mm，旋转 MAE 为 0.001515 rad。3,536 个离群切片判断中有 9 个与 FSL 不同。22 帧将 `output_fov` 设为 `fsl_cpu` 后，前景 r 提高至 0.998662，MAE 降至 0.3888。全视野下两种视野规则的前景指标相同。

全视野参数更新从 33.54 秒降至 9.60 秒，去畸变从 15.60 秒降至 3.47 秒，壳间配准从 38.60 秒降至 23.06 秒。高斯过程拟合从 4.35 秒增至 4.65 秒。新版峰值分配 3.16 GB，保留 5.59 GB。[一键复测、逐轮时钟和全部分步骤结果](../../validation/eddy/optimizations/20261213_h200/README.md)

**带 TOPUP 的默认八轮**在同一例 52 帧上另测一对，旧版 305.69 秒，新版 73.69 秒，观察到 4.15 倍加速。9 份科研文件全部匹配。双方复用同一份 TOPUP 系数和运动参数，用时不含场估计。这一对只比较新旧 FNIT，未运行对应的 FSL 八轮参考。[八轮记录](../../validation/eddy/optimizations/20261213_h200/topup8.json)

![裁切 22 帧的校正信号和视野边界误差](../../validation/eddy/optimizations/20261213_h200/eddy22.png)

### 2026-10-02 · 独立上游与八轮 EDDY

历史对照绑定集成提交 b3ccafe0，一例 104×104×72×105 DWI，5 个 b0 及两组各 50 个非 b0。FSL 6.0.7.4 / EDDY 2111.0，Python 3.11.16 / Torch 2.5.1，H100，双方 8 CPU 线程，固定种子 12345。FNIT 使用 TF32 / FP32，分配上限 20 GB。双方各自生成 TOPUP 和 SynthStrip 上游输入，误差包含完整上游差异。

| 本轮指标 | 独立官方 SynthStrip 上游参考 |
|---|---:|
| FNIT／参考脑体素数；共同脑体素数 | 271,075／271,080；271,073 |
| 脑 mask Dice | 0.9999834 |
| 完整 105 volume，固定官方脑区 Pearson r | 0.999764184 |
| 同 ROI MAE／RMSE，原信号单位 | 23.2314／43.0074 |
| 同 ROI 最大绝对差，原信号单位 | 2655.9336 |
| 100 个非 b0 旋转梯度平均／最大夹角 | 0.05585°／0.12146° |
| 离群图 FNIT／参考条目数；不同条目数 | 20／21；1 |
| EDDY 读取、计算与保存，b3ccafe0 FNIT／参考 | 331.41／645.88 s |
| FNIT EDDY 阶段 allocator 已分配／保留峰值 | 4.92910／11.32672 GB |

#### 历史分步骤 benchmark

| 范围 | FNIT | 原软件 |
|---|---:|---:|
| EDDY读取、求解、D2H与保存 | 331.41s | 645.88s |
| GP/离群/运动更新各子步 | 最新上游配对未单列；[旧固定输入阶段记录](../../validation/eddy/report.public.json) | 未单列 |

共享节点各一次观察。[实际源码和完整上游报告](../../validation/dmri_pipeline/upstream.synthstrip_topup_20261002.public.json)与[端到端整链报告](../../validation/dmri_pipeline/end_to_end_synthstrip_topup_20261002.md)记录了当时的输入和脑图。

## 6. 最近版本和 benchmark

| 日期 | commit/version | 变化 | benchmark |
|---|---|---|---|
| 2026-12-13 | 独立复测 | 新增末轮分壳，核对运动与旋转方向 | [新 4 人](../../validation/standard/independent/README.md)及[原 10 人](final_shell_20261213/README.md) |
| 2026-12-13 | EDDY 双壳消融 | 可选按壳统计离群阈值和无场偏移模型，保留原默认值 | [测试与参数检查](../../tests/eddy/test_cpu_reference_options.py) |
| 2026-12-13 | H200 | 样条预滤波、重复配准和离群重算加速，新增最终视野选项 | [真实双壳对照](../../validation/eddy/optimizations/20261213_h200/README.md) |
| 2026-10-02 | b3ccafe0 | SynthStrip及匹配TOPUP上游重新配对 | [一例完整105帧](../../validation/dmri_pipeline/upstream.synthstrip_topup_20261002.public.json) |
| 2026-10-02 | 参数转发修复 | 原始输入CLI正确转发ref_scan_no/gp_seed，接口兼容 | CLI/wrapper回归，未改写已有整链时钟 |
| 2026-10-02 | 无损执行优化 | 融合采样/缓存并保留八轮算法 | [固定输入记录](../../validation/dmri_pipeline/lossless_20261002.md) |
| 2026-09-29 | FSL2111严格路径 | 完整volume-to-volume默认组合 | [独立EDDY报告](../../validation/eddy/README.md) |

## 7. 参考文献、原软件和资源

源码位置：[原软件 `eddy-2111.0/eddy.cpp`](../../src/fnit/_vendor_fsl/sources/eddy-2111.0/eddy.cpp)；[FNIT `eddy/fsl2111_strict/pipeline.py`](../../src/fnit/eddy/fsl2111_strict/pipeline.py)。固定 tag/commit、Git tree 及每文件 SHA-256 见[来源清单](../../src/fnit/_vendor_fsl/manifest.json)。

代码改写沿用 [FSL 6.0 非商业许可证](../../licenses/FSL-6.0.txt)，完整来源与再分发要求见[第三方声明](../../THIRD_PARTY_NOTICES.md)。

- 参考文献：Andersson & Sotiropoulos, *An integrated approach to correction for off-resonance effects and subject movement in diffusion MR imaging*, NeuroImage (2016), [doi:10.1016/j.neuroimage.2015.10.019](https://doi.org/10.1016/j.neuroimage.2015.10.019)。
- 原实现代码库：[FSL `eddy`](https://git.fmrib.ox.ac.uk/fsl/eddy)。
- 脑提取参考：Hoopes et al., *SynthStrip: Skull-Stripping for Any Brain Image*, NeuroImage (2022), [doi:10.1016/j.neuroimage.2022.119474](https://doi.org/10.1016/j.neuroimage.2022.119474)；[FreeSurfer `mri_synthstrip`](https://github.com/freesurfer/freesurfer/tree/dev/mri_synthstrip)。

| 资源 | 用途 | 官方来源 | 大小 | SHA-256 | 是否允许 FNIT 再分发 |
|---|---|---|---:|---|---|
| synthstrip.1.pt；仅原始输入helper需要 | b0脑掩膜 | [FreeSurfer SynthStrip](https://surfer.nmr.mgh.harvard.edu/docs/synthstrip/) | 30,851,709B | 37417f802196186441aae3e7f385d94f8a98c64a88acaeaa2723af995c653e33 | 允许按CC BY 4.0条款，见[逐文件资源清单](../RESOURCE_MANIFEST.md)和[权重说明](../WEIGHTS.md)；优先固定assets-v1 |

[完整历史说明与调试证据](../../validation/eddy/readme_archive_20261005.md) · [返回主页](../../README.md)

<!-- 旧版文档锚点兼容 -->
<a id="输入与-fsl-命令"></a> <a id="python-调用"></a> <a id="ukb-输入准备与-synthstrip-脑掩膜"></a> <a id="输出文件"></a> <a id="真实数据对照与版本记录"></a> <a id="2026-10-02当前-main-的-synthstrip匹配-topup-上游复测"></a> <a id="2026-10-02synthstrip-固定输入"></a> <a id="2026-09-29固定-eddy-输入"></a> <a id="最近更新与无损验收"></a> <a id="2026-10-02-真实病例完整八轮结果"></a> <a id="reference"></a>
