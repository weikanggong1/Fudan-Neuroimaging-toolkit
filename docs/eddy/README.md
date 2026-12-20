# FNIT_eddy

**2026-12-14 更新**　将壳间配准的双线性加权直方图合并为一个 CUDA 核，保留 float32 权重运算与 float64 累加。未改动异常检测、替换、刚体搜索或终止条件。独立双壳 52 帧复验中，校正图、旋转梯度、运动和异常文件的 SHA-256 均与原实现一致。[逐人指标与复验命令](../../validation/opt1628/dwi/README.md)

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

本函数处理单次 4D 扩散采集，适用于有或没有 TOPUP 场的逐体积校正。未覆盖逐层运动校正、多带联合检测或动态磁敏感场估计。两组双壳测试分别使用原十人与另四名新参与者，均来自同一公开研究。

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

### 影像方向与 TOPUP

传入 `topup` 时，正行列式 NIfTI 的 DWI 与脑掩膜在内部同时反转第一轴，使其与 TOPUP 系数和运动坐标一致。校正图写回原始存储顺序，质控报告记录 `canonical_x_flip=true`。请使用 TOPUP 配套的 `acqp` 和符合 FSL/BIDS 约定的 bvec，无需再手动更改符号。负行列式或无 TOPUP 的处理流程不变。详见[坐标约定和验证方法](../../validation/eddy/topup_geometry/README.md)。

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
| `output_fov` | 否 | str | `"fsl_cuda"` | 最终重采样的视野规则。`fsl_cuda` 排除恰好落在首末体素中心的坐标，`fsl_cpu` 保留端点，容差为 10⁻⁸ 体素。两种规则都可在 CPU 或 GPU 上执行。 |

最终视野由所有帧的有效区域取交集。裁切数据时，首尾体素可能包含较强的脑信号。匹配 FSL CPU 结果时可选择 `output_fov="fsl_cpu"`。该选项只改变最终掩膜，运动估计、梯度旋转和离群检测保持不变。输出的 `.eddy_qc.json` 会记录所选规则。[边界判定和固定参数复核](../../validation/eddy/optimizations/20261213_h200/fov/README.md)

### 离群切片如何影响运动拟合

每轮拟合六个运动参数和十个二次涡流场系数。不同 b 值下的信号衰减和残差分布可能相差很大。使用同一个阈值时，某一壳内同一位置的多张切片可能被反复误判。程序根据输入自动选择残差统计方式。

| 输入 | 运动拟合期间 | 配准后复核 | 壳间刚体配准初始步长 |
|---|---|---|---|
| 提供 `topup` 场前缀 | 每次迭代在各扩散壳内统计 | 分壳 | 平移 1 mm，旋转 1° |
| 省略 `topup` | 合并扩散加权帧统计 | 分壳 | 平移 1 mm，旋转 1° |

每个扩散壳的平均影像都直接对齐 b0 均值。初始步长用于构造 Nelder–Mead 的初始单纯形，不限制最终运动范围。所有壳都从零位移、零旋转独立开始。每壳最多 200 轮，每帧只合成一次对应的壳校正。原始帧序和 b0 运动参数保持不变。

互信息的 256 个灰度箱按两幅图各自的强度范围划分。该范围由 1,000 个直方图箱迭代估计，避免少数极端强度拉宽箱距。移动壳采用周期样条预滤波和镜像边界采样，b0 保留周期边界。安装 Triton 的 CUDA 环境会在同一个核内对灰度做三次样条插值，对有效视野掩膜做三线性插值。图像和掩膜的采样规则分别见 [FSL 壳间配准](https://git.fmrib.ox.ac.uk/fsl/eddy/-/blob/2602.0/PostEddyAlignShellsFunctions.cpp)、[CUDA 插值](https://git.fmrib.ox.ac.uk/fsl/eddy/-/blob/2602.0/cuda/CudaVolume.cu)及[双向互信息](https://git.fmrib.ox.ac.uk/fsl/eddy/-/blob/2602.0/cuda/PostEddyCF.cu)。

检测和替换离群切片时，只使用逆位移场 Jacobian 大于 0 且不超过 3 的有效预测体素。这样可以防止接近折叠的局部形变过度放大预测信号。这个限制只作用于离群判断及替换，最终影像不按信号强度截断。

按 `shell_tolerance` 分组。统计时排除上轮离群和有效体素不足的切片，均值按体素数加权，方差分母取合格切片数减一。最后恢复原始信号，再按复核后的标记做替换。b0 不参与离群检查。

复测两轮双壳数据时，在上例中将配置替换为下列参数。输入使用前两壳的完整 52 帧，省略 `topup`。

```python
eddy_config = EDDYConfig(
    niter=2,                       # 两轮运动和涡流更新
    fwhm_mm=(4.0, 0.0),            # 各轮平滑半高全宽，单位 mm
    output_fov="fsl_cuda",         # 与同批原始测量保持相同视野
)
```

### 原始输入和脑掩膜准备

2026-12-13 更新了原始输入的参考帧选择。已有 TOPUP 输出时，请将 `prepared["ap_index"]` 传给 `ref_scan_no`。省略时，FNIT 复用 TOPUP 的六自由度相关比和原网格全图评分，返回原始 AP 序列中的帧编号。已有场图来自另一帧时应先重新生成匹配的场图，避免参考空间错位。[两例 117 帧校正复验](../../validation/topup/b0_h200.md)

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
| `data.eddy_qc.json` | JSON | `result.qc` 记录视野规则、设备、TF32、种子和迭代，`outlier_check` 在有 TOPUP 时为 `within_shell_each_iteration`，无 TOPUP 时为 `within_shell_after_registration`。`outlier_inverse_jacobian_max` 是离群判断与替换使用的逆 Jacobian 上限 3。 |

写入四维 `data.nii.gz` 时，NiBabel 负责序列化影像头与体素。FNIT 用最多四个 CPU 线程压缩连续数据块并按原顺序写成一个 gzip 流。压缩字节和文件大小可随分块改变。核对影像时应比较解压内容。未压缩的 `.nii` 仍由 NiBabel 直接写入。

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
| `--output-fov` | `config.output_fov` | 最终视野的边界规则。直接输入和 `--raw-dir` 模式均可指定。 |
| `--raw-dir / --topup-dir / --output-dir` | `raw_dir / topup_dir / output_dir` | 原始输入helper模式 |
| `--synthstrip-weights` | `synthstrip_weights` | helper权重 |
| `--device / --overwrite` | `device / overwrite` | 设备与覆盖 |

直接输入模式省略 `--topup` 即可处理没有上游磁敏感场的采集。命令行采用默认八轮。复测两轮协议可用上面的 Python 配置或[独立评估入口](../../validation/eddy/independent_1213/README.md)。

## 4. 原软件调用

历史八轮对照使用下面的 FSL CUDA 命令。本次 H200 的[两轮原软件命令](../../validation/eddy/optimizations/20261213_h200/README.md)使用独立的 `eddy_cuda`。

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

双壳两轮复测使用 [FSL 2602.0 的独立 EDDY-CUDA 参考](../../validation/eddy/gpu_reference.md)。该版本默认在壳内统计离群切片，无 TOPUP 和其他外加场时不拟合常数场偏移。该版本的场偏移分离仅在模型有常数场时执行。FNIT 的线性偏移拟合沿用 2111.0 的实现，版本差异会影响运动和信号结果。可核对 [ECScanManager](https://git.fmrib.ox.ac.uk/fsl/eddy/-/blob/2602.0/ECScanClasses.cpp) 和 [ReplacementManager](https://git.fmrib.ox.ac.uk/fsl/eddy/-/blob/2602.0/EddyHelperClasses.cpp)。

```bash
CUDA_VISIBLE_DEVICES=0 FSLOUTPUTTYPE=NIFTI eddy_cuda diffusion --imain=dwi.nii --mask=mask.nii --acqp=acqparams.txt \
  --index=index.txt --bvecs=bvec --bvals=bval --out=native \
  --flm=quadratic --slm=linear --resamp=jac --niter=2 --fwhm=4,0 \
  --ff=10 --initrand=12345 --nvoxhp=1000 --repol --nthr=1
```

## 5. 最新精度和运行时间

### 2026-12-20 · 正行列式输入复测

标准十人的 AP、PA 沿第一轴同时反向存储，并同步调整仿射以保留物理位置。EDDY 全序列与官方 GPU 结果的平均相关从 0.909487 升至 0.999415，旋转梯度平均角误差从 0.718243° 降至 0.112093°。EDDY 用时从 154.226 秒降至 127.700 秒，官方 eddy_cuda 原方向历史用时为 2921.513 秒。详见[分步时间、34 项精度和方向一致性](../../validation/eddy/topup_geometry/README.md)。

ON-Harmony 154 次换轴复测中，EDDY 平均用时为 121.979 → 99.736 秒，原软件原方向历史用时为 1685.479 秒。与官方 GPU 结果的全序列 r 为 0.928716 → 0.999739，梯度平均角误差为 0.390768 → 0.036043 度。另与原方向 FNIT 对齐时，151/154 次校正图逐值相同。其余 3 次的脑掩膜各差 1 个边界体素。

### 2026-12-20 · 原方向 H200 配对复测

基线 `d7f80606` 与候选 `0f51ad24` 各自从原始数据开始计算，原版时间沿用同输入既有记录。原版使用官方 eddy_cuda。标准十人的平均方向误差从 0.205223° 降至 0.112093°，但 b≈1000 和 b≈2000 分别有 9/10 和 7/10 次误差增大。旅行组从 0.047200° 降至 0.036149°，41/154 次增大。

| 队列 | 例次 | 基线秒 | 候选秒 | 原版秒 | 原版 / 候选 | 提速例次 |
|---|---:|---:|---:|---:|---:|---:|
| 标准十人 | 10 | 141.280 | 136.202 | 2921.513 | 21.45× | 10/10 |
| ON-Harmony | 154 | 120.593 | 116.450 | 1685.479 | 14.47× | 125/154 |

校正全序列 r 与独立原版对照，标准十人 0.998739 → 0.999415，ON-Harmony 154 次 0.999145 → 0.999739。[完整分步结果、分壳误差与评估方法](../dmri_pipeline/ON_HARMONY.md)。

### 2026-12-14 · 117 帧三壳复测

第 7 人在相同 TOPUP 输入下，校正图与 FSL EDDY-CUDA 的脑内相关系数从 0.65549 增至 0.99934，绝对值超过 1000 的信号点从 877 个减到 0。第 6 人的切片误报从 30 个减至 1 个。两人用于定位问题。另测第 2、8 人和两份无 TOPUP 双壳输入。

四人合并的切片误报从 206 个降至 4 个，漏报从 5 个降至 2 个。逐人等权平均 MAE 从 1.4490 降至 0.9235，第 2、8 人的 MAE 上升。四组同卡配对中 3 组更快，首次 API 耗时比中位数为 1.036×，未计 Python 启动。第 2 人用时从 201.15 秒增至 213.81 秒。

[查看逐人误差、计时和复现命令](../../validation/eddy/topup117/README.md) · [数据及校验值](../../validation/eddy/topup117/paired.json)

![第 7 人旧版误差最大位置的原版、新旧 FNIT 和绝对误差](../../validation/eddy/topup117/case07.png)

### 2026-12-13 · 同机 H200 原版对照

[逐人计时和评分](one_20261213/cuda_progress.json)分开统计原十人和独立四人。两组均取前两壳的 52 帧，配准迭代两轮，未使用 TOPUP。与三壳 117 帧流程分别统计。时间和时间比取逐人中位数，图像指标先按人计算后等权平均。异常阳性 Dice 由组内 TP、FP、FN 总数计算。

| 输入 | FSL EDDY-CUDA 秒 | FNIT H200 秒 | 时间比 | 脑内 r | MAE | RMSE | TP / FP / FN | 阳性 Dice |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| 标准十人组 10/10 | 682.608 | 20.778 | 29.22× | 0.998839 | 0.9841 | 1.6719 | 73 / 36 / 9 | 0.7644 |
| 独立四人组 4/4 | 682.183 | 21.447 | 28.23× | 0.998323 | 1.0675 | 1.9152 | 37 / 30 / 3 | 0.6916 |

[独立原版程序](../../validation/eddy/gpu_reference.md)按 FSL 2602.0 进程启动至写盘结束计时，包含 CUDA 初始化和主机计算。FNIT 复用同机逐文件核验过的 H200 同步调用计时。共享负载随时间变化。标准组十人均加速。异常切片召回率为 89.0%，另有 36 个误报。独立组的异常切片召回率为 92.5%，另有 30 个误报。

### 2026-12-13 · 同机 CPU 历史参考与末轮分壳检查

[新四人的输入和计分](../../validation/eddy/independent_1213/README.md)与[原十人的输入和计分](../../validation/standard/dwi10/README.md)均采用 ds003138 1.0.1、120 × 120 × 68 × 52、单次 AP 扫描的前两壳，固定随机种子 12345、两轮更新和默认输出视野，无 TOPUP。原软件为同机 FSL 2602.0 `eddy_cpu` 八线程，沿用逐人核验的六件输入、原始命令、输出及 CPU 时钟。FNIT 使用共享 H200，TF32，实测含读取、计算、保存及 GPU 同步。新四人的宿主线程数为 4，原十人为 2。排队不计时。

| 样本 | FSL CPU 秒 | FNIT H200 秒 | 配对加速比 | 脑内 r | MAE | RMSE | TP / FP / FN | 召回率 | 阳性 Dice |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 原 10 人 | 1,551.90 | 20.78 | 73.95× | 0.998966 | 0.8524 | 1.6594 | 76 / 33 / 7 | 91.57% | 0.7917 |
| 新 4 人 | 1,689.19 | 21.45 | 75.96× | 0.997447 | 1.2887 | 2.7244 | 37 / 30 / 3 | 92.50% | 0.6916 |

[逐人计时、误差、分壳计数及 SHA-256](one_20261213/paired.json)中，`old` 指原十人，`new` 指新增四人。两组均使用 12 月 13 日的无 TOPUP 版本。每人分别与该例既有的末轮分壳计算结果核验，校正影像、运动参数、旋转梯度、两份 RMS 与四份离群输出共 9 件科研文件，合计 126 件逐文件 SHA-256 全部相同。QC 含实际计时和新的检查说明，单独核验。与合并统计基线相比，14 人的运动参数、旋转梯度、普通 RMS 和受限 RMS 共 56 件文件也全部相同。

两组平移 MAE 分别为 0.06006 和 0.06731 mm，旋转 MAE 为 0.001254 和 0.002574 rad，旋转后梯度分量 MAE 为 0.001060 和 0.002203。63 处误报中 61 处在 b1000，10 处漏报均在 b2000。这一结果说明高图像相关性不能代替离群切片核验。

| FNIT 分步耗时中位数，秒 | 原 10 人 | 新 4 人 |
|---|---:|---:|
| 扫描空间到模型空间 | 2.441 | 2.778 |
| GP 拟合 | 0.448 | 0.464 |
| GP 预测 | 0.126 | 0.140 |
| 模型空间到扫描空间 | 0.720 | 0.791 |
| 离群统计 | 0.018 | 0.014 |
| 逐帧参数更新 | 4.626 | 4.580 |
| 扩散壳配准 | 5.322 | 5.239 |
| 运动位移 RMS | 0.052 | 0.054 |

每次运行在单张 H200 上完成。两批的 PyTorch 分配峰值均为 3.16 GB。各步由 CUDA 事件计时，未包含全部读写和调度开销，各项中位数不应相加当作总时间。原版只记录完整命令墙钟。

离群判定以 FSL 为参照，按 DWI 帧与切片组合统计。每人有 50 × 68 个组合，另有两张 b0，离群标记均为零。召回率按各组总计 TP / (TP + FN)，阳性 Dice 按 2TP / (2TP + FP + FN)。脑内误差和相关系数先在同一前景掩膜内计算，再对每人等权平均。用时及单人 CPU 秒数除以 FNIT 秒数的比值分别取中位数。共享节点的实际耗时会变动，不能用不同批次的计时差直接推断代码本身的加速。

**无 TOPUP 时的选择依据**　相较早期合并统计，末轮按壳复核使原十人的阳性 Dice 从 0.3673 提至 0.7917，新四人从 0.3411 提至 0.6916。两组共 14 人的脑内 MAE 均降低。全程分壳在两组的历史 Dice 更高，分别为 0.9398 和 0.8974，但会改变迭代中的运动估计。原第 4 人的脑内 MAE 从 1.1529 增至 2.4358，末轮分壳为 1.1417。不提供 TOPUP 时只在完成配准后进行分壳复核，仍有误报和漏报。新四人的前两人参与开发，后两人曾用于留出评估。本次实现选择参考了历史结果，复测不构成新的盲测。

![原第 4 人 b2000 校正误差及原十人逐人对照](final_shell_20261213/final_shell.png)

图中列出同一组原十人的历史实现比较。末轮分壳对应无 TOPUP 时的统计方式。原始资料见[全程分壳历史报告](paired_shell_20261213/README.md)、[末轮复核历史报告](final_shell_20261213/README.md)和[新四人的历史分组数据](../../validation/standard/independent/summary-three/summary.csv)。图中的统计方式用于解释实现选择，现行调用不需要选择版本。

### 历史对照 · 2026-12-13 的 H200 执行优化

在 [OpenNeuro ds003138](https://openneuro.org/datasets/ds003138/versions/1.0.1) 同一人的双壳数据上对比旧版 `760d6eea`、[新版 `6c4ea9e9`](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/commit/6c4ea9e9e559aa821bdb839ed21fbb20899d05e8) 与独立 FSL `eddy_cpu` 2602.0。两轮协议不带 TOPUP，固定种子 12345。每对 FNIT 使用同一张共享 H200，三对交替运行。表内为包含读写的秒数中位数。加速比按每对旧版除以新版，再取中位数。FSL 只运行一次，22 帧用 2 线程，52 帧用 8 线程。

| 输入 | 旧 FNIT 秒 | 新 FNIT 秒 | FSL CPU 秒 | 新版相对旧版 | FSL / 新版 | 前景 r | 前景 MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [全视野 52 帧](../../validation/eddy/optimizations/20261213_h200/full52.json) | 108.060 | 50.966 | 1636.089 | 2.24× | 32.10× | 0.998278 | 0.9214 |
| [裁切 22 帧](../../validation/eddy/optimizations/20261213_h200/crop22.json) | 49.687 | 27.099 | 303.728 | 2.19× | 11.21× | 0.988467 | 0.7631 |

两种输入共 6 对、54 份科研输出，新旧 FNIT 的 SHA-256 全部一致。全视野数据的平移 MAE 为 0.04638 mm，旋转 MAE 为 0.001515 rad。3,536 个离群切片判断中有 9 个与 FSL 不同。22 帧将 `output_fov` 设为 `fsl_cpu` 后，前景 r 提高至 0.998662，MAE 降至 0.3888。全视野下两种视野规则的前景指标相同。

全视野参数更新从 33.54 秒降至 9.60 秒，去畸变从 15.60 秒降至 3.47 秒，壳间配准从 38.60 秒降至 23.06 秒。高斯过程拟合从 4.35 秒增至 4.65 秒。新版峰值分配 3.16 GB，保留 5.59 GB。[一键复测、逐轮时钟和全部分步骤结果](../../validation/eddy/optimizations/20261213_h200/README.md)

**12 月 13 日旧版带 TOPUP 的默认八轮**在同一例 52 帧上另测一对，旧版 305.69 秒，新版 73.69 秒，观察到 4.15 倍加速。9 份科研文件全部匹配。双方复用同一份 TOPUP 系数和运动参数，用时不含场估计。这一对只比较新旧 FNIT，未运行对应的 FSL 八轮参考。[八轮记录](../../validation/eddy/optimizations/20261213_h200/topup8.json)

![裁切 22 帧的校正信号和视野边界误差](../../validation/eddy/optimizations/20261213_h200/eddy22.png)

### 历史对照 · 2026-10-02 的独立上游与八轮 EDDY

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

2026-12-20　统一 TOPUP 场、扩散图像和掩膜的体素顺序。复用求导过程中未变化的场，并行写入四维校正图。[换轴复测](../../validation/eddy/topup_geometry/README.md)。

2026-12-20　壳均值配准采用 1 mm、1° 初始步长，更新强度范围、边界采样与刚体批量合成。[两组实测结果](../dmri_pipeline/ON_HARMONY.md)。

| 日期 | commit/version | 变化 | benchmark |
|---|---|---|---|
| 2026-12-15 | 清理计算路径 | 保留六自由度分壳配准和八次三线性采样。移除未调用的单轴诊断，并省去拟合后重复生成的未缩放协方差矩阵。 | [插值、掩膜和协方差单元测试](../../tests/test_fsl2111_strict.py) |
| 2026-12-14 | 三壳修复 | 有 TOPUP 时按壳迭代、缩小初始配准步长。两种入口均过滤不可靠的逆场预测。 | [四例 117 帧和两例 52 帧](../../validation/eddy/topup117/README.md) |
| 2026-12-13 | 无 TOPUP | 固定运动拟合与最终分壳复核，核对运动与旋转方向 | [新 4 人](../../validation/standard/independent/README.md)及[原 10 人](final_shell_20261213/README.md) |
| 2026-12-13 | 历史消融 | 对比切片统计和场偏移拟合对运动及影像的影响 | [测试与参数检查](../../tests/eddy/test_cpu_reference_options.py) |
| 2026-12-13 | H200 | 样条预滤波、重复配准和离群重算加速，新增最终视野选项 | [真实双壳对照](../../validation/eddy/optimizations/20261213_h200/README.md) |
| 2026-10-02 | b3ccafe0 | SynthStrip及匹配TOPUP上游重新配对 | [一例完整105帧](../../validation/dmri_pipeline/upstream.synthstrip_topup_20261002.public.json) |
| 2026-10-02 | 参数转发修复 | 原始输入CLI正确转发ref_scan_no/gp_seed，接口兼容 | CLI/wrapper回归，未改写已有整链时钟 |
| 2026-10-02 | 无损执行优化 | 融合采样/缓存并保留八轮算法 | [固定输入记录](../../validation/dmri_pipeline/lossless_20261002.md) |
| 2026-09-29 | FSL2111严格路径 | 完整volume-to-volume默认组合 | [独立EDDY报告](../../validation/eddy/README.md) |

## 7. 参考文献、原软件和资源

源码位置：[原软件 `eddy-2111.0/eddy.cpp`](https://git.fmrib.ox.ac.uk/fsl/eddy/-/blob/ecfef26151c2613d0f4e1b45dcbbe100b58db50c/eddy.cpp)；[FNIT `eddy/fsl2111_strict/pipeline.py`](../../src/fnit/eddy/fsl2111_strict/pipeline.py)。固定 tag/commit、Git tree 及每文件 SHA-256 见[来源清单](../../licenses/fsl/manifest.json)。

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
