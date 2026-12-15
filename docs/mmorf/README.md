# FNIT_mmorf

> 统一 Python 入口：[`FNIT_mmorf`](../API_REFERENCE.md)，从 `fnit` 导入。下文配置、结果类型和细分算子保留高级兼容接口。

| 项目 | 内容 |
|---|---|
| 输入 | 配对3D标量、六通道tensor与可选scaled-mm矩阵 |
| 输出 | 参考网格warp、Jacobian、重采样图和QC |
| 对应原软件 | FSL MMORF GPU 1.0.1 |
| Python / CLI | run_mmorf / fnit mmorf、fnit-mmorf |
| CPU / GPU | CPU或CUDA；自动线性调用FNIT FLIRT |

## 1. 功能简介

`run_mmorf` 按顺序接收一组或多组标量图配对，以及一组 diffusion tensor 配对，并估计一套共享的非线性形变。第一张 reference scalar 定义输出网格。缺少线性矩阵时，函数会先调用 FNIT 的 PyTorchFLIRT 计算矩阵；显式传入矩阵时直接使用。`fnit-mmorf` 与 dMRI pipeline 的 MMORF 分支都调用这个函数，运行时不启动 FSL executable。

Python、命令行和 dMRI 流程均使用缩放共轭梯度法（SCG）。在世界坐标的三次 B 样条控制格点上求解析导数，联合优化标量代价、张量重定向和 Bkk/SPRED 正则项。与原版 GPU 1.0.1 对照时，五层控制点间距依次为 32、32、16、8、4 mm，平滑半峰全宽为 8、8、4、2、1 mm，每层最多更新 5 次。CUDA 卷积允许 TF32，非线性求解的矩阵乘法用 FP32，未用 FP16 或 BF16。

## 2. Python 调用

```python
from fnit import FNIT_mmorf

moving_scalar_path = "/data/dti_FA.nii.gz"  # 个体3D FA
reference_scalar_path = "/data/template_FA.nii.gz"  # 参考FA，定义输出空间
moving_tensor_path = "/data/dti_tensor.nii.gz"  # 个体六通道tensor
reference_tensor_path = "/data/template_tensor.nii.gz"  # 参考六通道tensor
registration_output_directory = "/data/mmorf"  # 所有结果的目录
multimodal_result = FNIT_mmorf(
    moving_scalar=moving_scalar_path, reference_scalar=reference_scalar_path,
    moving_tensor=moving_tensor_path, reference_tensor=reference_tensor_path,
    output_dir=registration_output_directory, device="cuda:0",
    auto_linear=True,  # 缺失矩阵由FNIT FLIRT估计
)
```

复测同一受试者的配对输入时，关闭自动线性配准，直接使用默认五层计划。输入由[独立测试脚本](../../validation/standard/independent/README.md)生成。

```python
from pathlib import Path
from fnit import FNIT_mmorf

case_directory = Path("benchmark/mm/1")  # 两个互斥方向子集
registration = FNIT_mmorf(
    moving_scalar=case_directory / "mov/b0.nii",     # 3D 待配准 b0
    reference_scalar=case_directory / "ref/b0.nii",  # 3D 目标 b0
    moving_tensor=case_directory / "mov/tensor.nii",  # 待配准六通道张量
    reference_tensor=case_directory / "ref/tensor.nii",  # 目标六通道张量
    auto_linear=False,  # 同一受试者的两个子集共用原网格和单位矩阵
    device="cuda:0", output_dir="subject01_scg",  # 写出位移、Jacobian、重采样结果和报告
)
```

### 输入数据格式

标量是有限3D NIfTI/影像对象，可用按模态一一配对的列表。tensor末轴6，顺序Dxx,Dxy,Dxz,Dyy,Dyz,Dzz，单位与输入扩散率一致。所有矩阵为到第一张reference标量的FSL scaled-mm变换，不是NIfTI world affine。显式矩阵优先；auto_linear=False时缺项按identity，同网格但未对齐仍须传矩阵。

### 输入参数

| 参数 | 必需 | 类型 | 默认值 | 含义 |
|---|---|---|---|---|
| `moving_scalar` | 是 | 路径 / NIfTI / 列表 | 无 | 个体3D标量，按模态配对。 |
| `reference_scalar` | 是 | 路径 / NIfTI / 列表 | 无 | 对应3D模板，第一张决定输出空间。 |
| `moving_tensor` | 是 | 路径 / NIfTI | 无 | 个体(X,Y,Z,6)扩散张量。 |
| `reference_tensor` | 是 | 路径 / NIfTI | 无 | 模板(X,Y,Z,6)扩散张量。 |
| `output_dir` | 是 | 路径 | 无 | 本次调用的多文件输出目录。 |
| `moving_scalar_affine` | 否 | 矩阵 / 路径 / 列表 / None | `None` | 每张moving标量到第一张reference的scaled-mm矩阵。 |
| `reference_scalar_affine` | 否 | 矩阵 / 路径 / 列表 / None | `None` | 各reference到首张reference，首项须identity。 |
| `moving_tensor_affine` | 否 | 矩阵 / 路径 / None | `None` | 个体tensor到第一张reference矩阵。 |
| `reference_tensor_affine` | 否 | 矩阵 / 路径 / None | `None` | 模板tensor到第一张reference矩阵。 |
| `scalar_weights` | 否 | 数值列表 / None | `None` | 每组非负代价权重；None各组1/N。 |
| `auto_linear` | 否 | bool | `True` | 缺矩阵时调用FNIT FLIRT；False缺项按identity。 |
| `device` | 否 | str / torch.device / None | `None` | 计算设备；显式 CUDA 不可用时报错。 |
| `config` | 否 | MMORFConfig / None | `None` | 五层多模态配置对象；None 用下表默认值，Python 不接收 INI 路径。 |
| `overwrite` | 否 | bool | `False` | 是否覆盖已有结果，默认保护原文件。 |

### 配置参数

| 参数 | 必需 | 类型 | 默认值 | 含义 |
|---|---|---|---|---|
| `warp_resolution_mm` | 否 | tuple[float, ...] | `(32.0, 32.0, 16.0, 8.0, 4.0)` | 控制点分辨率，mm。 |
| `smoothing_mm` | 否 | tuple[float, ...] | `(8.0, 8.0, 4.0, 2.0, 1.0)` | 各层Gaussian平滑FWHM，mm。 |
| `regularization` | 否 | tuple[float, ...] | `(400000.0, 0.37, 0.31, 0.26, 0.22)` | 各层形变正则化权重。 |
| `iterations` | 否 | tuple[int, ...] | `(5, 5, 5, 5, 5)` | 每层最大更新次数，须为正整数。 |
| `scalar_weight` | 否 | float | `1.0` | 总体标量项权重。 |
| `tensor_weight` | 否 | float | `1.0` | 总体张量项权重。 |
| `learning_rate` | 否 | float | `1.0` | SCG 步长倍率，取值范围为 (0, 1]。 |

自定义计划可从 `fnit.mmorf` 导入 `MMORFConfig`。旧调用需删去配置中的求解器参数及对应命令行选项。

### 输出

```text
mmorf/
├── mmorf_warp.nii.gz
├── mmorf_jacobian.nii.gz
├── mmorf_warped_scalar.nii.gz
├── mmorf_warped_scalar_2.nii.gz
├── mmorf_warped_tensor.nii.gz
└── mmorf_report.json
```

| 文件 | shape | dtype | 定义 |
|---|---|---|---|
| `mmorf_warp.nii.gz` | `[Xref,Yref,Zref,3]` | float32 | relative pull displacement；三通道为沿 reference image axes 的毫米位移。 |
| `mmorf_jacobian.nii.gz` | `[Xref,Yref,Zref]` | float32 | `det(I + ∂u/∂x)`，只含 nonlinear warp。 |
| `mmorf_warped_scalar.nii.gz` | `[Xref,Yref,Zref]` | float32 | 第一张 moving scalar 的公共空间结果。 |
| `mmorf_warped_scalar_2.nii.gz` 等 | `[Xref,Yref,Zref]` | float32 | 第 2 张及之后的标量结果；单模态时没有。 |
| `mmorf_warped_tensor.nii.gz` | `[Xref,Yref,Zref,6]` | float32 | 六通道 moving tensor 的公共空间采样结果。 |
| `mmorf_report.json` | JSON | — | 各模态线性矩阵、配准方式、设备、五层 QC、耗时和显存。 |

MMORF warp 与 FNIRT/applywarp 的 coefficient/dense-warp 文件不是同一种坐标合同，不能互换。设 `u_axis(x)` 为保存的三通道值，`Rref` 为 reference affine 去除 voxel scaling 后的轴方向矩阵，则公共 world 位移为 `Rref · u_axis(x)`；pull 位置再通过 input affine 的逆映射到 moving voxel。这个定义已用 anisotropic 和 oblique affine 单元测试验证。

官方 MMORF 只直接输出 warp 和 Jacobian；debug 路径可保存 warped scalar。`mmorf_warped_tensor.nii.gz` 是 FNIT 的便利输出，本次官方对照没有 warped-tensor oracle，因此不声明它逐体素等价。

`apply_mmorf_warp(image, reference, warp, affine=..., device=..., interpolation="linear")`应用现有场；linear/nearest/cubic分别用于连续图/标签/样条。多图同网格可复用`prepare_mmorf_warp`，参数与示例见[组件页](../../src/fnit/mmorf/README.md)。

### 将固定MMORF场应用于参数图

```python
from fnit.mmorf import apply_mmorf_warp

native_parameter_path = "/data/dti_FA.nii.gz"  # 原个体网格参数图
reference_image_path = "/data/template_FA.nii.gz"  # 已有场的目标网格
mmorf_field_path = "/data/mmorf/mmorf_warp.nii.gz"  # 参考轴mm位移
input_to_reference_matrix_path = "/data/FA_to_MNI.mat"  # scaled-mm正向矩阵
registered_parameter_image = apply_mmorf_warp(
    image=native_parameter_path, reference=reference_image_path,
    warp=mmorf_field_path, affine=input_to_reference_matrix_path,
    device="cuda:0", interpolation="linear",
)
```

此函数返回nibabel影像，不自动写文件；保存需调用nibabel.save。warp必须与reference同shape/affine，不能直接传FNIRT系数。

| 参数 | 必需 | 类型 | 默认值 | 含义 |
|---|---|---|---|---|
| image / reference / warp | 是 | 路径或NIfTI | 无 | 原始图、参考网格与MMORF场 |
| affine | 否 | 矩阵/路径 | None | image→reference的scaled-mm矩阵；None为identity |
| device | 否 | 设备 | None | 默认可用CUDA否则CPU |
| interpolation | 否 | str | linear | linear / nearest / cubic |

## 3. 命令行调用

```bash
fnit-mmorf \
  --mov-scalar t1_brain.nii.gz \
  --ref-scalar MNI152_T1_1mm_brain.nii.gz \
  --mov-scalar dti_FA.nii.gz \
  --ref-scalar FSL_HCP1065_FA_1mm.nii.gz \
  --mov-tensor dti_tensor.nii.gz \
  --ref-tensor FSL_HCP1065_tensor_1mm.nii.gz \
  --aff-mov-scalar t1_to_MNI.mat \
  --aff-mov-scalar AUTO \
  --aff-mov-tensor FA_to_MNI.mat \
  --scalar-weight 0.5 \
  --scalar-weight 0.5 \
  -o mmorf \
  --device cuda:0
```

重复的 `--mov-scalar` 和 `--ref-scalar` 按出现顺序配对；上例依次为 T1 和 FA。`--aff-mov-scalar` 的第一个值是 T1 → T1 模板的已有矩阵，第二个 `AUTO` 让内部 PyTorchFLIRT 配准 FA → FA 模板；`--aff-mov-tensor` 是 tensor → 输出空间的已有矩阵。两次 `--scalar-weight` 分别设置两组标量代价。其他缺失矩阵默认自动计算；若第二张 reference scalar 不与首张同网格，可重复 `--aff-ref-scalar` 并用 `AUTO` 占位需要自动计算的位置。`--no-auto-linear` 会把缺失矩阵改为 identity。`-o` 指定目录，`--device` 指定设备；覆盖已有结果必须显式加 `--overwrite`。

## 4. 原软件调用

在验证环境中按[原版 GPU 命令](../../validation/standard/independent/README.md#mmorf-原版对照)构造 `arguments`，对同一份 b0、六通道张量和单位矩阵执行以下命令。原版直接写入位移场与 Jacobian，两端均关闭偏置场估计和配准掩膜。

```bash
CUDA_VISIBLE_DEVICES=0 FSLOUTPUTTYPE=NIFTI "${FNIT_MMORF_CUDA:-mmorf_cuda}" "${arguments[@]}"
```

[历史多标量模板配置](../../validation/mmorf/readme_archive_20261005.md#对应的官方-mmorf-032-调用)与当前双壳扩散输入分开报告。

## 5. 最新精度和运行时间

### 官方 GPU 对照

[单项或全组执行](../../validation/mmorf/README.md)在同一张卡上依次调用 FSL 的 `mmorf_cuda` 和 FNIT，核对原版二进制、GPU UUID、命令日志及全部图像摘要。只比较共同输出的位移场和 Jacobian。原软件计时含命令启动与磁盘读写，FNIT 计时含调用、GPU 同步及读写。

[ds003138 的 4 名参与者](../../validation/eddy/independent_1213/README.md)中，1、2 号用于算法开发，3、4 号预先留出。每人 52 帧分为两个互斥子集，各含一张 b0、10 个 b1000 方向和 15 个 b2000 方向。另用 ds000114 原 10 人做回归。两端共用每人的标量、六通道张量和单位矩阵。这项测试评估同一受试者不同方向子集的小形变，不能推断跨受试者或模板配准的性能。

位移误差取参考脑掩膜内三维差向量的欧氏长度，按人报告均值和第 99 百分位。Jacobian 比较行列式的平均绝对误差与相关系数，非正体素数另在全图统计。计算时间比时先对每位参与者用原版 GPU 墙钟时间除以 FNIT 墙钟时间，再对队列取中位数。

**2026-12-13 标准组已完成 10/10**　[逐例计时、评分和摘要](../../validation/mmorf/ds000114-gpu.csv)。每人把同次采集的扩散方向分为两组，用原网格五级 SCG。两个程序在同一张共享 H200 上依次执行，后台作业会影响绝对用时。逐人耗时比的分子是原版命令用时，分母是 FNIT 调用用时。两端的内部阶段边界不同，均已包含在各自全程用时中。精度指标先按人在三维前景内计算，再对十人等权平均。原版的进程采样可能低于瞬时峰值。独立四人和多模态流程不计入本表。

| 指标 | 标准 10 人 |
|---|---:|
| 官方 GPU 命令耗时中位数 | 188.583 秒 |
| FNIT 调用耗时中位数 | 5.498 秒 |
| 原版日志配准阶段中位数 | 187.242 秒 |
| FNIT 求解和重采样中位数 | 3.656 秒 |
| 逐人耗时比中位数 | 32.95× |
| 逐人耗时比范围 | 24.94–38.76× |
| FNIT 用时较短 | 10/10 |
| 前景位移平均差 | 0.013191 mm |
| 逐人前景 P99 的均值 | 0.067668 mm |
| 前景 Jacobian MAE | 0.002406 |
| 前景 Jacobian 相关系数 | 0.986373 |
| 非正 Jacobian 体素数，官方 / FNIT | 0 / 0 |
| FNIT 显存分配峰值 | 16.818 GB |
| 原版进程显存采样最大值 | 4396 MiB |

**独立组完成 4/4**　[逐例结果与输出摘要](../../validation/mmorf/ds003138-gpu.csv)。同卡测量，单列开发和预留参与者。时间与耗时比取逐人中位数，误差和相关系数按人等权平均。

| ds003138 | 官方 GPU 秒 | FNIT 秒 | 耗时比 | 位移均距 mm | Jacobian MAE | Jacobian r |
|---|---:|---:|---:|---:|---:|---:|
| 开发 01–02 | 208.063 | 5.860 | 35.52× | 0.013814 | 0.002506 | 0.986174 |
| 预留 03–04 | 265.427 | 6.304 | 41.85× | 0.012960 | 0.001686 | 0.995966 |
| 全部四人 | 215.008 | 5.860 | 38.07× | 0.013387 | 0.002096 | 0.991070 |

四人均为 FNIT 用时较短，内部求解与重采样时间中位数为 4.365 秒。前景位移差的逐人第 99 百分位均值为 0.075786 mm。全图检查中，原版 GPU 在开发组第 1 人有 2 个非正 Jacobian 体素，FNIT 四人共 0 个。两边均保留原始数值。

**原网格五级 SCG 单例**　2026-12-13 在同一张共享 H200 上复核 ds000114 标准组第 1 人。FSL MMORF CUDA 1.0.1 用时 164.501 秒，FNIT 用时 6.596 秒，耗时比 24.94 倍。53,801 个前景体素的三维位移平均差为 0.003095 mm，第 99 百分位为 0.012494 mm。Jacobian 平均绝对误差为 0.000392，相关系数为 0.998642。两端均无非正 Jacobian。此例仅用于展示误差分布，十人组和独立四人组另行验收。

![首例官方 GPU 与 FNIT 的位移和 Jacobian 对照](../../validation/mmorf/mmorf-gpu.png)

两行分别展示位移模长和 Jacobian 行列式。左、中两列使用相同色标，右列显示三维位移差的模和 Jacobian 绝对差。白色轮廓标出评分掩膜。图下注明整个三维前景的均值。[绘图脚本](../../validation/mmorf/plot_gpu.py)按复核后的摘要核对图像。

### 求解器与精度

[MMORF 1.0.1](https://git.fmrib.ox.ac.uk/fsl/MMORF/-/tree/362d89429cce520c919c84d65fb3391e865cb28d) 的 SCG 过程使用解析样条导数，接受更低代价后更新模态尺度。FNIT 使用 0.01 的归一化曲率探测步幅，避免在小变形的单精度梯度差上损失有效位。非线性求解期间，矩阵乘法使用 FP32，卷积仍允许 TF32。该设置在进程内共享，求解完成时还原矩阵乘法设置。不同精度的任务应分进程运行。

SCG 在同级相同采样频率下复用基函数、位移和导数。对 3×3 矩阵用余子式求逆转置，以平方差计算 SPRED，并在 GPU 上对不超过 512 的轴做镜像样条预滤波。预滤波线性运算用双精度累加，各轴完成后恢复 float32。输出另查实际体素网格，包括斜切网格。若出现非正或非有限值，控制点位移减半后重算，最多六次，仍异常则抛错。`mmorf_report.json` 记录 `solver_target`、每层目标值、求值次数和 `output_backtracks`。没有证明与原版逐位一致。

### 历史多标量配准示例

早期的真实 T1、FA 和张量联合模板配准另见[冻结的原版 GPU 对照报告](../../validation/mmorf/report.public.json)。下图来自该次模板配准，当前同人分组后的小形变评测使用独立输入。

![真实 T1 和 FA 的官方与 FNIT 配准切片](figures/mmorf_fsl_comparison.png)

## 6. 最近版本和 benchmark

| 日期 | commit/version | 变化 | benchmark |
|---|---|---|---|
| 2026-12-15 | 网格采样 | 移除未使用的按形状缩放函数，保留按影像坐标执行的采样。 | [采样几何单元测试](../../tests/mmorf/test_sampling_plan.py) |
| 2026-12-13 | 统一 SCG | 采用解析导数、更新模态尺度并复核正 Jacobian | [GPU 独立评测](../../validation/mmorf/README.md) |
| 2026-10-02 | 九图传播版本 | 新增固定warp/affine采样计划复用 | [九图真实记录](../../validation/dmri_pipeline/map_propagation_20261002.md)，热调用0.517→0.270s，排除输入/保存 |
| 已发布联合配准版 | 源码SHA见报告 | 多标量+tensor、自动线性与显式矩阵入口 | [官方0.3.2对照](../../validation/mmorf/report.public.json)；未数值等价 |
| 原始实现 | 版本见历史报告 | 单标量/单tensor基础配准 | [完整历史](../../validation/mmorf/readme_archive_20261005.md) |

## 7. 参考文献、原软件和资源

当前原版对照见 [MMORF GPU 1.0.1](https://git.fmrib.ox.ac.uk/fsl/MMORF/-/tree/362d89429cce520c919c84d65fb3391e865cb28d)。其他源码见 [官方 MMORF 0.3.2 固定提交](https://git.fmrib.ox.ac.uk/fsl/MMORF/-/tree/1c1c13b8368f05e1a79a6dafe919d6b61df36bd6)；[FNIT 求解与采样](../../src/fnit/mmorf/core.py)；[单次调用入口](../../src/fnit/mmorf/standalone.py)。代码改写遵守 [FSL 6.0 非商业许可](../../licenses/FSL-6.0.txt)。

- 参考文献：Lange et al., *MMORF—FSL’s MultiMOdal Registration Framework*, Imaging Neuroscience (2024), [doi:10.1162/imag_a_00100](https://doi.org/10.1162/imag_a_00100)。
- 原实现代码库：[FSL `MMORF`](https://git.fmrib.ox.ac.uk/fsl/MMORF)。

| 资源 | 用途 | 官方来源 | 大小 | SHA-256 | 是否允许 FNIT 再分发 |
|---|---|---|---|---|---|
| T1/FA/tensor模板 | 定义标量和张量目标空间 | [FSL MMORF官方资料](https://fsl.fmrib.ox.ac.uk/fsl/docs/registration/mmorf.html) | 按文件，本报告未集中记录 | 按文件，见实际输入报告 | 未证明文件级再分发许可；从原站获取 |

本功能不使用模型权重，发行包不包含官方MMORF源码/程序。

[完整历史说明与调试证据](../../validation/mmorf/readme_archive_20261005.md) · [返回主页](../../README.md)

<!-- 旧版文档锚点兼容 -->
<a id="输入"></a> <a id="python-单被试调用"></a> <a id="命令行单被试调用"></a> <a id="输出目录与坐标定义"></a> <a id="对应的官方-mmorf-032-调用"></a> <a id="源码对应与剩余差异"></a> <a id="真实数据-benchmark"></a> <a id="来源与许可"></a> <a id="2026-10-02同网格多指标图传播"></a> <a id="reference"></a>
