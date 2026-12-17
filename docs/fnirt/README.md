# FNIT_fnirt

> 统一 Python 入口：[`FNIT_fnirt`](../API_REFERENCE.md)，从 `fnit` 导入。下文配置、结果类型和细分算子保留高级兼容接口。

| 项目 | 内容 |
|---|---|
| 输入 | 3D个体/参考影像、可选FLIRT初值及参考掩膜 |
| 输出 | FSL样条系数、目标图像、Jacobian和QC |
| 对应原软件 | FSL fnirt；default/gm/t1/tbss预设 |
| Python / CLI | run_fnirt、TorchFNIRT / fnit fnirt、fnit-fnirt |
| CPU / GPU | CPU或CUDA；样条和求解器保留FP64 |

## 1. 功能简介

`TorchFNIRT` 是 FNIT 的 PyTorch FNIRT 非线性配准核心。直接调用且不传配置时，
使用 FSL `fnirt` **不带 `--config`** 的参数默认值；GM、T1w 和 UKB TBSS
各有独立预设。FNIT 配准运行时不启动 FSL。可查看[单次命令、批量耗时与脑图](../../validation/nonlinear_registration/README.md)。

CUDA 默认允许 TF32 matmul 和 cuDNN，但图像和写出的 coefficient NIfTI 为 float32，优化器内部 coefficient state 和
主计算为 float64；不使用 float16 或 bfloat16。实际设置写入
`result.qc["tf32"]`。

## 2. Python 调用

如需在 T1 配准的优化阶段使用三次样条，请传入 `config=T1FNIRTConfig(image_interpolation="spline")`。详见[调用示例、10 例配对结果和误差脑图](../../validation/fnirt/image_spline/README.md)。

```python
from fnit.fnirt.standalone import run_fnirt

moving_image_path = "/data/T1_brain.nii.gz"  # 个体3D去脑T1
reference_image_path = "/data/MNI152_T1_2mm_brain.nii.gz"  # 目标模板
reference_mask_path = "/data/MNI152_brain_mask.nii.gz"  # 模板同网格二值掩膜
forward_matrix_path = "/data/T1_to_MNI.mat"  # input→reference的FLIRT scaled-mm初值
coefficient_output_path = "/data/T1_to_MNI_coeff.nii.gz"  # FSL intent-2007系数
registered_output_path = "/data/T1_in_MNI.nii.gz"  # 完整目标网格影像
nonlinear_result = run_fnirt(
    input=moving_image_path, reference=reference_image_path,
    affine=forward_matrix_path, refmask=reference_mask_path,
    cout=coefficient_output_path, iout=registered_output_path,
    config="t1", device="cuda:0",  # 完整T1六级预设
)
```

### 输入数据格式

input/reference为单张有限3D NIfTI；reference决定输出shape、affine和空间。affine为input→reference的FLIRT scaled-mm矩阵，省略为identity；refmask必须同参考网格，GM/T1预设必需。GM输入是灰质概率图，TBSS输入是FA；不能以改预设替代输入预处理。

| 名称 | Python 配置 | 独立命令 `--config` | 流程默认入口 |
|---|---|---|---|
| `default` | `FNIRTConfig()` | 省略 `--config`，或写 `default` | 直接 `TorchFNIRT()`、`run_fnirt()` |
| `gm` | `GMFNIRTConfig()` | `gm` 或未修改的 `GM_2_MNI152GM_2mm.cnf` | FastVBM 灰质配准 |
| `t1` | `T1FNIRTConfig()` | `t1` 或未修改的 `T1_2_MNI152_2mm.cnf` | fMRI volume 的 T1→MNI |
| `tbss` | `TBSSFNIRTConfig()` | `tbss` | dMRI pipeline 的 UKB 三阶段 FA 配准 |

### 输入参数

| 参数 | 必需 | 类型 | 默认值 | 含义 |
|---|---|---|---|---|
| `input` | 是 | 路径 / NIfTI | 无 | 待处理影像，网格与空间由 NIfTI affine 定义。 |
| `reference` | 是 | 路径 / NIfTI / None | 无 | 参考图；决定输出空间、shape、affine。 |
| `affine` | 否 | 路径 / (4,4)数组 / None | `None` | source/input→reference的 FSL scaled-mm 矩阵。 |
| `cout` | 否 | 路径 / None | `None` | FSL intent-2007 系数；未给时默认<input>_warpcoef。 |
| `iout` | 否 | 路径 / None | `None` | reference网格上的重采样图。 |
| `jout` | 否 | 路径 / None | `None` | 仅非线性形变的无量纲Jacobian。 |
| `refmask` | 否 | 路径 / NIfTI / None | `None` | reference同网格二值掩膜；GM/T1预设必需。 |
| `config` | 否 | 配置对象 / str / None | `None` | 本功能配置或预设；接受范围见本页。 |
| `device` | 否 | str / torch.device / None | `None` | 计算设备；显式 CUDA 不可用时报错。 |
| `execution` | 否 | str | `'optimized'` | 执行策略；本页说明实际支持值。 |
| `overwrite` | 否 | bool | `False` | 是否覆盖已有结果，默认保护原文件。 |

### 配置参数

| 参数 | 必需 | 类型 | 默认值 | 含义 |
|---|---|---|---|---|
| `subsampling` | 否 | tuple[int, ...] | `(4, 2, 1, 1)` | 每层降采样倍数。 |
| `maximum_iterations` | 否 | tuple[int, ...] | `(5, 5, 5, 5)` | 每层最大迭代/接受步数。 |
| `input_fwhm_mm` | 否 | tuple[float, ...] | `(6.0, 4.0, 2.0, 2.0)` | 输入每层Gaussian FWHM，mm。 |
| `reference_fwhm_mm` | 否 | tuple[float, ...] | `(4.0, 2.0, 0.0, 0.0)` | 参考每层FWHM，mm。 |
| `regularization` | 否 | tuple[float, ...] | `(120.0, 60.0, 30.0, 30.0)` | 各层形变正则化权重。 |
| `estimate_intensity` | 否 | tuple[bool, ...] | `(True, True, True, False)` | 各层是否估计强度模型。 |
| `apply_reference_mask` | 否 | tuple[bool, ...] | `(True,) * 4` | 各层是否使用参考掩膜。 |
| `minimization_methods` | 否 | tuple[str, ...] / None | `None` | 各层lm/scg；None沿用预设。 |
| `process_stages` | 否 | tuple[int, ...] / None | `None` | TBSS多阶段交接编号；None为普通流程。 |
| `implicit_reference_mask` | 否 | bool | `True` | 参考零值是否隐式排除。 |
| `implicit_input_mask` | 否 | bool | `True` | 输入零值是否隐式排除。 |
| `warp_resolution_mm` | 否 | tuple[float, float, float] | `(10.0, 10.0, 10.0)` | 控制点分辨率，mm。 |
| `warp_resolution_schedule_mm` | 否 | tuple[tuple[float, float, float], ...] / None | `None` | 逐层控制点分辨率，None沿用固定值。 |
| `jacobian_range` | 否 | tuple[float, float] | `(0.01, 100.0)` | Jacobian允许范围。 |
| `ssd_weighted_lambda` | 否 | bool | `True` | 正则化是否乘SSD。 |
| `intensity_model` | 否 | str | `'global_non_linear_with_bias'` | global_linear或global_non_linear_with_bias。 |
| `intensity_order` | 否 | int | `5` | 多项式系数个数，最高次数为本值减1。 |
| `bias_resolution_mm` | 否 | tuple[float, float, float] | `(50.0, 50.0, 50.0)` | 偏置场控制点分辨率，mm。 |
| `bias_regularization` | 否 | float | `10000.0` | 偏置场正则权重。 |
| `image_interpolation` | 否 | str | `linear` | 移动图像及其空间导数的插值。可选 `spline`，掩膜仍用三线性 |

T1/GM/TBSS覆写对应层数、平滑、正则、强度及掩膜设置；[全部预设的具体数值与覆盖规则](../../validation/fnirt/readme_archive_20261005.md#选择预设)。逐层列表长度须与预设一致。intensity_order为系数个数；5对应常数至四次项。`TorchFNIRT`使用world-RAS初值，直接调用参数见[源码入口](../../src/fnit/fnirt/registration.py)；不要将其初值与run_fnirt的scaled-mm矩阵混用。

### 输出

```text
/data/
├── T1_to_MNI_coeff.nii.gz
└── T1_in_MNI.nii.gz
```

`run_fnirt` 和 `TorchFNIRT` 返回 `TorchFNIRTResult`：

| 属性 | shape/类型 | 含义 |
|---|---|---|
| `coefficient_image` | intent-2007 NIfTI | 与 `cout` 相同，可交给 FNIT `TorchApplyWarp`。 |
| `coefficients` | `[Cx,Cy,Cz,3]` NumPy array | cubic residual coefficient，不是 reference-grid dense displacement。 |
| `moved` | reference-grid `FNITNifti1Image` | 与 `iout` 相同。 |
| `nonlinear_jacobian` | reference-grid `FNITNifti1Image` | 与 `jout` 相同，排除 affine determinant。 |
| `full_pull_jacobian` | reference-grid `FNITNifti1Image` | 包含 affine 的完整 pull Jacobian；FSL `fnirt --jout` 不写这一项。 |
| `pull_transform` | `DenseWarp`（`nibabel.Nifti1Image` 子类） | reference → input 的 world-RAS 毫米位移场，保存 source/target geometry。 |
| `qc` | `dict` | schedule、mask、优化、拓扑、设备、TF32 和数值验证状态。 |

FLIRT `.mat` 不是 NIfTI world affine。设 `Vin`、`Vref` 是 input/reference voxel
到 FSL scaled-mm 的矩阵，`Win`、`Wref` 是 voxel-to-world affine，`A` 是
`--aff`，则 FNIT 传给配准器的 input → reference world-RAS affine 为：

```text
Wref · inverse(Vref) · A · Vin · inverse(Win)
```

`cout` 的 sform 保存 forward FLIRT affine；qform offset 保存 dense reference field
size；pixdim 保存 knot spacing；intent parameters 保存 dense field voxel size。展开系数
得到 residual `d` 后，FSL scaled-mm pull 关系为：

```text
x_input = inverse(A) · x_reference + d(x_reference)
```

因此 coefficient array 不能当作 `[X,Y,Z,3]` dense warp 使用。`jout` 定义为 `det(I + ∂d_nonlinear/∂x_reference)`。

NIfTI结果以float32写出，moved和两类Jacobian的shape为reference.shape，affine来自reference；Jacobian无量纲。系数为(Cx,Cy,Cz,3)，不是dense场；pull_transform为reference→input的world-RAS毫米位移。

### 算法对应与数值边界

| FSL 行为 | 当前实现 |
|---|---|
| SPM-like mean normalization、float32 image scaling | 相同顺序实现 |
| implicit input/reference zero mask | 使用 `1e-16` 判零；reference mask 在归一化前建立，input mask 在 float32 归一化后建立 |
| warped input mask | 按 FSL `volume<char>` 语义，三线性插值后先截断为 char，再执行 `>0.5` |
| 有效 FOV 边界 | 三轴容差 1e−8。三线性模式在域外补零，样条模式在域内反射越界系数并对域外查询返回零 |
| input masked smoothing 与 reference zero-padded Gaussian smoothing | 已实现 |
| cubic B-spline field、bending regularization、SSD-weighted lambda | 已实现 |
| LM stages | matrix-free analytic `JᵀJ` + FP64 PCG |
| T1 强度映射 | 5 系数全局多项式、B 样条乘性偏置场与形变联合进入 LM 法方程；强度关闭的末级固定上一层参数 |
| `minmet=scg` stages | 按 MISCMATHS `sccngr` 更新顺序实现 |
| `inwarp`/`intin` process handoff | 在内存中执行 float32 coefficient/header、10 位 intensity 交接 |
| `FullResKsp` 与 `ZoomField` | 按每个进程最后 subsampling 计算 full-grid spacing |
| coefficient NIfTI | 输出 FSL intent 2007，shape、spacing、sform 契约已验证 |
| `ForceJacobianRange` | 移植稠密场约束，另加系数级修正。仍有数值差异 |

独立 GM schedule 为 `subsampling=4,2,1,1`、`maxiter=5,5,10,5`、input FWHM
`6,4,2,2 mm`、reference FWHM `4,2,0,0 mm`、bending lambda
`150,75,50,30`、10 mm warp resolution，四层使用 LM。dMRI/TBSS schedule 见
[dMRI 页面](../dmri_pipeline/README.md#ukb-tbss-对应关系)。

### 计算、精度与质控

独立 Python 函数与命令行会优先使用 CUDA。直接构造 `TorchFNIRT` 时可传 `device="cuda:0"`，底层类保留 CPU 默认值。FastVBM 的 `fnirt` 分支、fMRI 的 T1 到 MNI 分支、dMRI 的 TBSS 和独立入口共用同一求解器。调用方指定的后端与设备保持有效。

- **坐标与插值**　分别检查 moving 和 reference 的存储方向。内部在 FSL 放射学坐标中平滑、估计和写系数。输出图、掩膜与世界坐标位移按参考图存储顺序对齐。只取值和同时取梯度分别遵循 NEWIMAGE 的舍入顺序。读取旧结果时可用 `TorchApplyWarp` 回放系数检查方向。
- **求解与强度**　LM 拒绝一步后复用当前点的梯度与法方程，仅更新阻尼。联合拟合按原多项式参数的残差范数停止。偏置先在全分辨率上拟合常数，再变换至各级网格。固定强度的级别不再加偏置惩罚。SCG 只求梯度时跳过多余的能量计算。各预设的层数、迭代上限与 PCG 容差保持不变。
- **拓扑**　先约束含仿射的完整变换，再将场拟合回样条。对仍越界的体素，FNIT 额外沿最差点的行列式梯度修正局部系数，最多 32 步。只接受全图越界平方和下降的更新。由修正后的系数重算位移、图像和导数。每层 `qc["levels"][i]["topology_projection"]` 的 `range_after_refit`、`coefficient_repairs`、`range`、`succeeded` 分别记录修正前范围、接受步数、最终范围与达标状态。未达标时默认告警，底层类可设 `strict_topology=True` 中止。网格上全部为正仍不能保证连续空间处处可逆。
- **调制**　FastVBM 选择 FNIRT 时，CPU 与 GPU 都用解析非线性 Jacobian 调制 GM。稠密场有限差分保留作质控。`jout` 不含仿射，和上述拓扑检查的量不同。
- **BOLD 的视野边界**　同一倾斜网格的单位初值保留精确的 FSL scaled-mm 坐标，真实的微小平移照常生效。空间梯度按图像头记录的各轴体素尺寸相除。目标函数只用视野内的有效点。输出 `iout` 时，跨越边界的三线性插值仍保留视野内邻点的贡献，域外邻点取零。用 `applywarp` 回放时请在共同有效区域比较。
- **GM 和 T1 的稳定性**　只要输入图像有一个轴的体素间距不是 2 的整数次幂，且至少一级有迭代，这两个预设就会独立计算两次。一次将空间梯度乘以体素间距的倒数，另一次直接相除。将已约束的辅助系数与直接解末级系数、对应强度参数分别等权平均，再检查拓扑并重算输出。两次使用同一目标函数。CPU 和 `reference` 也遵循此规则。BOLD 的 `default`、FA 的 `tbss` 都只计算一次。
- **质控记录**　`qc["gradient_evaluations"]` 给出梯度计算顺序，`reciprocal_levels` 记录辅助解的迭代，单次求解时为空。合并时末级的 `direct_before_merge` 记录直接解合并前的代价与残差平方和。PCG 和收敛状态反映各自的求解过程，末级代价和残差平方和按最终估计重算。

### GPU 执行方式

默认 `execution="optimized"`。单个 CUDA 模块同时提供平滑、三线性采样与求导、空间法方程、样条弯曲能和拓扑约束的计算。样条 Gram 矩阵只需处理七条非零对角线。小网格批量执行 FFT，长 PCG 系统用 CUDA Graph 重放，保留首次达到停止条件的解。使用环境中的 NVRTC 与 CUDA 驱动，不要求另行安装 CUDA 编译工具链。缺少兼容的运行时编译器时使用 PyTorch 张量操作。

Linux 上从新进程运行单例命令并显式指定 `--device cuda:0` 时，默认在导入 PyTorch 期间初始化所选 GPU 和编译内核。更换卡号即可选择其他可见设备。CPU、已导入 PyTorch 的进程、自动选择设备以及 `--execution reference` 保留普通启动方式。两种方式的读写、求解精度和迭代上限相同。

`execution="reference"` 用于对照 PyTorch 执行策略。它保留逐偏移平滑、逐次主机判断和稠密弯曲能量算子，同样采用当前几何和强度模型。两种模式均不调用原软件。图像为 FP32，优化器、样条、法方程累加和关键归约保留 FP64，默认允许 TF32。未新增依赖。

### CPU 执行方式

`device="cpu", execution="optimized"` 使用设备对应的保序平滑、弯曲能量、角点筛选和法方程缓冲。空间法方程在每次线性化时固定权重布局，PCG 中按原 FP64 运算顺序处理八个体素；尾部、非连续布局和非有限值块使用原标量算式。函数遵循调用方的 CPU 线程预算，不自行修改全局线程数。没有新增运行依赖，CPU helper 使用主页环境已有的 Numba；CUDA、需要梯度的 CPU 张量和 `execution="reference"` 保留各自路径。布局内存、逐位门槛、真实精度及速度见 [CPU 专页](CPU_BENCHMARK.md)。

历史 v27 的 CPU 采样合并图像值、FOV 判定与所需梯度，SCG 梯度跳过未使用的代价计算。当时的插值舍入、真实 cost、有效 lambda 和 CUDA 路径保持原方式。当前组合源 v28 保留该注册器和采样 helper 的相同 SHA。[完整真实 SCG 阶段检查](CPU_BENCHMARK.md#v27-的完整-scg-阶段检查)记录了输出与迭代轨迹的逐位一致性；[完整功能报告](assets/cpu-functional-v27-node8-20261004.public.json)包含 13 项预设/参数分支在 1/8 线程预算的 26 项完整输出检查及八项新官方配对。

## 3. 命令行调用

```bash
# --in：待变形的单张 3D 影像；--ref：目标 3D 影像和输出网格。
# --aff：input→reference 的 FSL scaled-mm 初始矩阵；省略时使用单位矩阵。
# --config：default 使用 FSL 不带配置文件的参数默认值。
# --cout：保存 FSL intent-2007 系数；--iout：保存目标网格上的变形图像。
# --device：选择 PyTorch 设备；省略时优先 CUDA。
python -m fnit.fnirt \
  --in moving.nii.gz --ref reference.nii.gz \
  --aff moving_to_reference.mat --config default \
  --cout warp_coeff.nii.gz --iout moving_in_reference.nii.gz \
  --device cuda:0
```

| 命令行选项 | `FNIRTConfig` 字段 | 输入规则 |
|---|---|---|
| `--subsamp`、`--miter` | `subsampling`、`maximum_iterations` | 各级逗号分隔整数 |
| `--infwhm`、`--reffwhm`、`--lambda` | `input_fwhm_mm`、`reference_fwhm_mm`、`regularization` | 各级逗号分隔数值；FWHM 单位 mm |
| `--estint`、`--applyrefmask` | `estimate_intensity`、`apply_reference_mask` | 各级逗号分隔的 0/1 |
| `--warpres`、`--biasres` | `warp_resolution_mm`、`bias_resolution_mm` | `x,y,z`，单位 mm；TBSS 的 `--warpres` 覆盖全部级别 |
| `--jacrange` | `jacobian_range` | 最小值、最大值 |
| `--interp` | `image_interpolation` | 默认 `linear`，可选 `spline`。适用于估场阶段和 `iout`，不改变位移样条阶数 |
| `--intmod`、`--intorder` | `intensity_model`、`intensity_order` | 当前支持 `global_linear` 或 `global_non_linear_with_bias`；后者的 `intorder` 为系数个数 2–5，最高次数为 `intorder−1` |
| `--biaslambda`、`--ssqlambda` | `bias_regularization`、`ssd_weighted_lambda` | 正则化数值、0/1 |
| `--imprefm`、`--impinm`、`--minmet` | `implicit_reference_mask`、`implicit_input_mask`、`minimization_methods` | 0/1、`lm` 或 `scg`；优化器可写各级列表 |

各级列表必须与所选预设的级数相同；更改级数时，需要同时给出对应的全部列表。
`--ssqlambda=0` 还须显式给出 `--lambda`，因为 FSL 的默认 λ 随该开关变化。
Python 配置另可设置 `process_stages` 和逐级 `warp_resolution_schedule_mm`。

基础参数`--in/--ref/--aff/--cout/--iout/--jout/--refmask/--config/--device/--execution/--overwrite`逐项对应`input/reference/affine/cout/iout/jout/refmask/config/device/execution/overwrite`。配置覆盖项只接受上表已实现参数；GM/T1掩膜必须显式给出。

### 批量命令

多名受试者可以共用一个进程。以下清单按顺序处理一个 BOLD 配对和一张 T1。将它保存为 UTF-8 编码的 `cases.json`，相对路径以清单所在目录为准。

```json
[
  {"name": "bold-01", "input": "bold/frame_1.nii", "reference": "bold/mean_2_10.nii"},
  {"name": "t1-02", "input": "anat/T1_brain.nii", "reference": "mni/T1_2mm.nii",
   "config": "t1", "affine": "anat/T1_to_MNI.mat", "refmask": "mni/brain_mask.nii"}
]
```

| 参数 | 含义 |
|---|---|
| `name` | 唯一的结果子目录名，可以用字母、数字、下划线和短横线 |
| `input`、`reference` | 待配准和参考三维 NIfTI 文件。四维 BOLD 需先提取指定帧或均值 |
| `config` | 可选 `default`、`gm`、`t1`、`tbss`，默认 `default` |
| `affine` | 可选的 FLIRT scaled-mm 初始矩阵文件，输入指向参考。省略时用单位矩阵 |
| `refmask` | 参考网格上的二值掩膜。GM 和 T1 必填 |
| `--manifest`、`--output-dir` | JSON 清单路径和将要创建的结果根目录，拒绝覆盖已有目录 |
| `--device` | 默认 `cuda:0`，也可传入 `cpu` 或其他可见的 CUDA 设备 |

```bash
# 在仓库根目录执行。time 统计从启动到退出的完整耗时
time python tools/fnirt_batch.py --manifest cases.json --output-dir results --device cuda:0
```

每例在 `results/<name>/` 下保存 `coef.nii`、`out.nii`、`jac.nii` 和 `summary.json`，依次为样条系数、参考网格上的配准图、非线性 Jacobian 行列式和该例执行记录。根目录 `summary.json` 的 `cases` 逐例记录状态与秒数，`sum_case_seconds` 为各例耗时之和，`batch_seconds` 从清单校验后开始，包含初始化和写盘。进程导入、退出耗时单独用 `time` 计入。单例失败后写入错误并停止。

## 4. 原软件调用

同一输入的原版 FSL 调用不传 `--config`：

```bash
# --in、--ref、--aff 分别是 moving、reference 和 input→reference 初始矩阵。
# --cout 写系数图，--iout 写 reference 网格上的 warped input。
fnirt --in=moving.nii.gz --ref=reference.nii.gz \
  --aff=moving_to_reference.mat \
  --cout=warp_coeff.nii.gz --iout=moving_in_reference.nii.gz
```

等价的原软件调用形式是：

```bash
fnirt \
  --in=subject_GM.nii.gz \
  --ref=template_GM.nii.gz \
  --aff=subject_GM_to_template_GM.mat \
  --cout=subject_GM_to_template_GM_warp.nii.gz \
  --iout=subject_GM_to_template_GM.nii.gz \
  --jout=subject_GM_JAC_nl.nii.gz \
  --refmask=MNI152_T1_2mm_brain_mask_dil.nii.gz \
  --config=GM_2_MNI152GM_2mm.cnf
```

两条命令的参数角色和输出文件类型一致；`--device`、`--execution`、`--overwrite` 是 FNIT 选项。
当前验证尚未达到逐体素数值等价，因此这里的“等价调用”只表示接口与文件契约对应。

同输入的原软件命令是：

```bash
flirt -in T1_brain.nii.gz -ref MNI152_T1_2mm_brain.nii.gz \
  -dof 12 -omat T1_to_MNI_affine.mat
fnirt --in=T1_brain.nii.gz --ref=MNI152_T1_2mm_brain.nii.gz \
  --aff=T1_to_MNI_affine.mat --refmask=MNI152_T1_2mm_brain_mask.nii.gz \
  --config=T1_2_MNI152_2mm.cnf --cout=T1_to_MNI_coeff.nii.gz \
  --iout=T1_in_MNI.nii.gz
```

## 5. 最新精度和运行时间

### 2026-12-14　解析雅可比和 LM 试探步

[十人同进程复验及逐人记录](../../validation/opt1628/warp/README.md)使用 BOLD 首帧和其余帧均值。三个方向共享六份样条矩阵，试探步只读取一次候选代价，完整变换的有限差分检查复用设备上的位移。H200 预热后调用至写盘中位数从 1.49622 秒降至 1.46253 秒，逐人时间比中位数为 1.029×，8/10 人用时缩短。30 份输出文件的 SHA-256 与 d230979a 相同。对 FSL 的图像相关均值为 0.998295，非线性雅可比相关均值为 0.837216，仍需改善局部形变。

### 独立进程和多种输入的既有对照

[41 组实测与逐例误差](../../validation/nonlinear_registration/README.md)覆盖 10 名真实受试者，两个 BOLD 时间窗来自同一批人。五组在已安装环境中首次运行的加速比中位数均超过 10×，有 37/41 组单例超过 10×。若重建全部 Python 字节码，两个 BOLD 时间窗分别达到 9.73× 和 6.94×。

每次都从一个全新的命令行进程开始。计时从创建进程到退出，包含 Python 导入、CUDA 初始化、内核编译、配准、GPU 同步和三个 NIfTI 文件的读写。没有预热，也没有扣除首例。两种启动条件均在各自的新目录运行。

- **首次运行**使用已安装的 Python 环境和依赖自带的字节码。显式指定 `--device cuda:0`，启动时并行导入和编译，绑定同一 NUMA 节点的四个 CPU 核。BOLD 每例启动三次，先取该例中位数。GM、T1 和 FA 每例测一次。FNIT 从源码加载。CUDA、Triton、Numba、Torch 扩展与 TorchInductor 缓存均为空。
- **全空缓存**是额外的压力测试。使用同一数值求解器，串行启动，不绑定 CPU 核，每例测一次。强制 Python 把第三方库和标准库的字节码重新生成到独立空目录，额外开销计入总时长。两种测试都未清除操作系统文件缓存。

各列取受试者中位数。倍数先用同一受试者的原版时间除以 FNIT 时间，再取中位数。FSL 使用单线程。两端读相同的仿射初值，FLIRT 耗时单列。

| 任务 | 配对数 | FSL 秒 | 首次运行秒 | 首次加速 | 超过 10× | 全空缓存秒 | 全空缓存加速 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BOLD 第 1 帧 | 10 | 83.06 | 5.89 | **14.46×** | 10/10 | 8.62 | 9.73× |
| BOLD 第 91 帧 | 10 | 48.73 | 4.54 | **10.41×** | 6/10 | 6.51 | 6.94× |
| GM → 灰质模板 | 8 | 158.67 | 6.93 | **22.77×** | 8/8 | 7.53 | 20.74× |
| T1 → MNI | 8 | 224.13 | 8.71 | **24.82×** | 8/8 | 10.04 | 22.31× |
| FA → FMRIB58 | 5 | 881.61 | 7.55 | **112.13×** | 5/5 | 7.92 | 110.88× |

与 [760d6eea 旧版](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/tree/760d6eea8b92750520e550832e6e720bbfbde445/validation/nonlinear_registration) 相比，五组图像和非线性 Jacobian 的平均相关性都提高了。下表的采样差由两端系数和逆仿射展开后计算，越小越接近 FSL。J 为不含仿射的 Jacobian 行列式。

| 任务 | 图像 r 旧 → 新 | J 的 r 旧 → 新 | 采样差 RMS 旧 → 新，mm | RMS 下降例数 |
|---|---:|---:|---:|---:|
| BOLD 第 1 帧 | 0.996040 → 0.998295 | 0.815797 → 0.837216 | 1.3157 → 1.0818 | 8/10 |
| BOLD 第 91 帧 | 0.996871 → 0.999982 | 0.699040 → 0.862942 | 1.5544 → 0.7053 | 9/10 |
| GM → 灰质模板 | 0.993214 → 0.994003 | 0.996163 → 0.996896 | 0.1876 → 0.1746 | 6/8 |
| T1 → MNI | 0.998846 → 0.999143 | 0.994562 → 0.996597 | 0.2605 → 0.2114 | 7/8 |
| FA → FMRIB58 | 0.999095 → 0.999380 | 0.996065 → 0.997511 | 0.1396 → 0.1040 | 5/5 |

![五组真实影像和原生结果的差异](../../validation/nonlinear_registration/comparison.png)

### 整批运行

原版按例累计秒数。清单命令和直接循环调用 API 的脚本各自从创建进程计到退出，均重建 Python 字节码与 GPU 缓存，含首例。

| 任务 | 原版总秒 | 清单命令总秒 | 整批加速 | API 脚本总秒 | API 脚本加速 | 核对输出数 |
|---|---:|---:|---:|---:|---:|---:|
| BOLD 第 1 帧 | 834.76 | 18.40 | 45.37× | 18.69 | 44.66× | 30 |
| BOLD 第 91 帧 | 472.64 | 14.67 | 32.22× | 13.79 | 34.27× | 30 |
| GM → 灰质模板 | 1318.20 | 22.98 | 57.36× | 22.79 | 57.85× | 24 |
| T1 → MNI | 1743.40 | 44.16 | 39.48× | 41.17 | 42.35× | 24 |
| FA → FMRIB58 | 4381.75 | 18.43 | 237.77× | 16.35 | 268.06× | 15 |

<details>
<summary>2026 年 10 月的历史 CPU 实验与误差定位</summary>


2026-10-06 新增[共享真实系统的有限诊断](../../validation/fnirt_shared_followup_20261006/README.md)：严格 CSC 乘法、直接除法与独立官方算术上下文配套后，固定 Hessian 的 PCG 自然停止于69轮，每轮向量／标量及最终1177个Double解逐位同官方。该算术进程只用于隔离benchmark，生产不得依赖它或安装FSL。当前FNIT第二个接受点的完整H相对差1.03e−9、RHS相对差8.36e−7；只改变Jte顺序降至7.37e−7，未解决完整组装差异。本轮未改生产、重跑完整配准或测GPU；以下完整精度／时间仍绑定原版本。

随后[自有 Numba/llvmlite 求和候选](../../validation/fnirt_cpu_reductions_20261006/README.md)复现了这一保存系统：93行的465项标量和186项相对范数逐位相同，动态求解自然停止于69轮，逐轮向量与最终解不同bit数均为0。自有计算不调用FSL算术桥；运行前后503项输入/源码绑定通过。范数按原 `sqrt(SumSquare)` 两链平方累加实现，点积按现场观察的COOPERLAKE FMA顺序实现。这里只通过一个保存线性系统的核验，尚未接入生产矩阵自由回调，其他CPU/BLAS分支及完整组装、配准仍待验证；原CUDA分支未修改。

恢复真实状态后的[矩阵自由 PCG 两臂](../../validation/fnirt_cpu_matrixfree_pcg_20261006/README.md)已完成：当前 Torch / 自有候选自然迭代49/53轮，同一 callback 的实际相对残差为7.102e−4 / 6.770e−4，均达到原1e−3门。两更新向量相对L2仍差6.9665%；这是位移系数和强度参数的混合坐标，不能解释为体素位移。首次方向已在预条件阶段分叉，后续归约和更新也不同。没有原生同系统解或新完整配准结果，候选未接入默认；源码、实际调用和原始报告已[独立复核](../../validation/fnirt_cpu_matrixfree_pcg_20261006/root_review.public.json)。

[初始预条件诊断](../../validation/fnirt_cpu_initial_precondition_20261006/README.md)已复现上述两个首方向：内部下限没有改变数值，倒数再乘与直接除法使332/1177个元素相差1 ULP；同方向下的点积和同RHS范数也有末位差。只读取两个保存数组、执行4次点积和2次范数，没有再次求解。该结果解释首方向的局部分叉，不能单独解释最终6.97%更新差或完整非线性误差；[独立核验](../../validation/fnirt_cpu_initial_precondition_20261006/root_review.public.json)保留这一范围。


[冷初始化缓存前缀对照](../../validation/fnirt_native_cache_prefix_result_20261006/README.md)已完成一次独立 Conda 编译与一次捕获。v3 修正了隔离观察器的动态库搜索标签；22 个实际加载库均符合原允许身份。与已保存 Python state 比较，重采样图 2425/16128 个 FP32 值不逐位同，最大绝对差 9.9182e−5、相对 L2 差 2.1212e−7；掩膜差异0。原生 Deriv 前后重采样缓存改变，掩膜保持。ScaledRef 目前没有直接保存的 Python 成员可对照，历史 solve3 缓存、完整梯度/H/PCG与最终非线性输出仍未验收。41.164秒仅为捕获外层时间，不能作为完整配准 benchmark；生产 CPU/GPU 实现未改，v2 原运行库门失败记录保留。 后续[保存参考图与缩放控制](../../validation/fnirt_saved_scaled_reference_20261006/README.md)通过参考图/scale身份门，原dtype乘法派生的16128个ScaledRef值逐位同；这排除了该固定状态下的参考图与缩放差异，但不恢复历史cache或证明完整梯度/配准一致。

[单moving输入控制](../../validation/fnirt_cpu_rhs_moving_control_20261006/README.md)先复现当前梯度、原始fixed、SSD和mask，再只换成官方保存的平滑moving图，参数、坐标、scale、basis和λ固定。总g相对误差由8.364e−7降至2.359e−7，FSL顺序控制由7.366e−7降至2.484e−7；三个位移系数分量仅改善约21%–30%，总变化主要受scale项影响。这证明平滑moving有贡献，尚未定位全部残差；官方SSD未单独保存，控制不重算λ。只调用一次采样，没有H/diag/PCG/native或完整配准，官方图只作诊断，不进入生产。[独立原结果核验](../../validation/fnirt_cpu_rhs_moving_control_20261006/root_review.public.json)。

随后[当前Numba CPU平滑桥接](../../validation/fnirt_cpu_smoothing_bridge_20261006/README.md)完成：当前plain与旧保存图、按声明头方向翻转后调用成熟blur的候选与官方保存图，各18,579,456个FP32值逐位相同。31项输入/源码、12项worker绑定和精度状态前后相同；仅2次blur、1次adapter，无归一化、梯度、求解或完整配准。早先完整orientation候选使最终系数/warp/Jacobian误差扩大的负结果仍保留；本次只补足当前编译器/运行时的预处理身份，不修改默认或据此声明整体精度改善。[独立核验](../../validation/fnirt_cpu_smoothing_bridge_root_review_20261006.json)。

[真实体积上的CPU采样候选](../../validation/fnirt_cpu_sampler_case_20261006/README.md)已通过独立API对照：在同一18,579,456体素moving和16,128个实际记录坐标上，plain值、partial值及三个体素导数均逐位同原生，129,024个角点先通过同输入门。当前helper仍有2338/813/0/913/1520个值或导数word差；候选修正plain差值混合顺序与partial三个左项的标量Double提升，GPU代码未改。代码保存在验证目录，尚未替换默认注册器。四次顺序API调用包含首编译，不作为速度倍率；第一组原checkpoint坐标门未过：两侧各16128个唯一XX位键，交集0，未执行采样/RHS，失败记录保留。随后[按实际3×4消费者转换的同目标控制](../../validation/fnirt_cpu_sampler_case_20261006/affine_coordinate_v3/README.md)通过全部97门：实际消费的12个矩阵words、16128个坐标位键、顺序输出、mask及129024个角点均同；原第4行未消费且字节保留。候选partial值和三个导数逐位同，FSL累计序正梯度总相对L2由4.1597e−7降至8.7145e−10，但1177个Double words仍不同；三系数块相对差为9.07e−8/3.21e−8/3.16e−8，总误差主要受scale项范数影响。原始输入的完整H/diag/求解、动态lambda/cost缓存、完整配准及fallback/GPU保护尚待验收；当前生产仍未替换。

[后续Float32除法投影控制](../../validation/fnirt_cpu_sampler_case_20261006/projection_division_v1/README.md)复用已匹配的采样状态，48,384个投影值连同符号零全部逐位同源定义参考。固定lambda下，FSL累计序正梯度相对L2进一步降至5.26766e−15；三系数块为3.14e−15/1.47e−15/2.16e−15，最大绝对差约1.3e−16，scale最大差5.51e−14。1,170/1,177个Double words仍不同，LM序仍为3.62e−8。候选的输入身份核对与资源收尾均完成，但未运行H/diag、求解、完整配准或GPU；默认实现未替换，不据固定状态时钟报告端到端加速。

[同投影Hessian对角线对照](../../validation/fnirt_cpu_sampler_case_20261006/diagonal_only_v2/README.md)已完成：未加扰及乘1.001后的1177项对角线相对L2分别为7.08786e−16、7.08078e−16；三个392项系数块约1.5e−15至2.4e−15，整体范数由scale项主导。两向量仍各有1166个Double words不同，不能称逐位同。仅执行一次对角线计算，未计算非对角项、完整H或求解；完整缓存、非线性配准及GPU保护仍待验收。

[保存状态的 X0 单列对照](../../validation/fnirt_cpu_sampler_case_20261006/hcol_x0_v1/README.md)已完成：196项合同门通过，组合列59/1177个Double词不同，相对L2为2.94287e−15。该边界方向的候选数据项全部为正零，结果主要验证bending及接口，不能代表非零数据项或完整H。data列含冷JIT为1.362秒，worker为88.437秒；其余导入和核验时间未细分，没有API或端到端加速结论。下一步用原始输入自产内部图像与坐标，核对cf/grad缓存、FSL顺序RHS和连续PCG，再验完整CPU配准及GPU保护。

前置证据分别见[保存warped字节分类](../../validation/fnirt_saved_warped_reference_20261006/README.md)、[实际自然采样捕获](../../validation/fnirt_natural_sampler_capture_20261006/README.md)和[记录操作数控制](../../validation/fnirt_recorded_operand_reference_20261006/README.md)。保存Python warped既不等于原plain缓存也不等于partial缓存；实际moving与旧保存Python moving身份不同。因此，局部采样一致不能单独解释历史2425个差异或完整非线性误差。

2026-10-04正式CPU对照绑定v27，组合源v28保留其注册器/采样SHA；官方FSL6.0.7.4，Intel Xeon Gold6418H、1/8线程预算，四种预设各1例完整观察（不是队列）。float32图像/输出，float64系数/法方程。

| 完整预设 | 线程上限 | 原版完整进程 | FNIT 完整进程 | FNIT 已导入 API（含读写） | 脑掩膜内 iout Pearson r | Jacobian MAE |
|---|---:|---:|---:|---:|---:|---:|
| default | 1 | 181.04 s | 149.12 s | 146.56 s | 0.956660 | 0.050896 |
| default | 8 | 172.21 s | 57.68 s | 55.67 s | 0.955977 | 0.051218 |
| T1 六级 | 1 | 224.02 s | 293.71 s | 291.49 s | 0.999078 | 0.008707 |
| T1 六级 | 8 | 221.80 s | 169.21 s | 166.93 s | 0.999243 | 0.008490 |
| TBSS 六级/三阶段 | 1 | 836.24 s | 795.22 s | 793.07 s | 0.999704 | 0.011844 |
| TBSS 六级/三阶段 | 8 | 831.94 s | 400.19 s | 398.29 s | 0.999032 | 0.019836 |
| GM 四级/末级 SCG | 1 | 548.11 s | 143.57 s | 141.42 s | 0.970540 | 0.029834 |
| GM 四级/末级 SCG | 8 | 556.22 s | 63.28 s | 60.73 s | 0.973537 | 0.028395 |

七项观察快于官方，T1单核仍较慢；原版与FNIT优化轨迹存在差异。完整进程含启动、导入、读写；已加载API另列。[正式来源和源码SHA](assets/cpu-primary-v27-node8-20261004.public.json)。

### 分步骤 benchmark

| 阶段 | FNIT | FSL |
|---|---|---|
| T1六级法方程乘积 | 独立instrumented累计158.905s；API362.182s，不能与正式总时钟相加 | 未记录 |
| TBSS完整六级/三阶段GPU API | v28两组14.854/14.102s；peak3,565,562,368B | 本轮未测GPU |

GPU为共享H100、TF32、20GB上限，完整TBSS保存16次，与FNIT基线1d31e7b逐位一致，不是本轮FSL等价对照。[GPU报告](../../validation/multimodal_cpu_20261004/gpu_cpu_final_v28_ready_retry_20261004.public.json)。

![公开T1的FNIRT配准及差异](assets/cpu-public-v27-node8/fnirt_warped.png)

![同例非线性Jacobian及差异](assets/cpu-public-v27-node8/fnirt_jacobian.png)

公开ds000114 CC0脑图绑定v27 CPU8，分别展示重采样T1和非线性Jacobian；[图示范围/SHA](assets/cpu-public-v27-node8/figures.public.json)。


<!-- FNIT-UNIFIED-BENCHMARK-20261008 -->
### 本轮统一 benchmark 摘要（2026-10-08）

新增的 saved-basis 有限对照包含 **392** 项累加：最大绝对误差 `1.1926e-18`、relative L2 `3.2073e-15`，参考计算约 **1.074 s**、监督总计约 **1.468 s**。该范围不含完整 1177 项 Hessian、PCG、采样和最终非线性配准；生产 CPU/GPU 路径未因该诊断改变，因此不能外推为完整 FNIRT 等价或速度结论。见 [有限阶段报告](../../validation/fnirt_bending_saved_basis_first392_20261007/README.md)和[统一 benchmark 索引](../BENCHMARK_INDEX.md)。

</details>

## 6. 最近版本和 benchmark

| 日期 | 更新与验收 |
|---|---|
| 2026-12-15 | 去掉仅供测试使用的 T1 参数拼接函数。[梯度单元测试](../../tests/fnirt/test_t1w.py)复用现有系数排列规则。 |
| 2026-12-13，第二轮 | 修正倾斜网格、BOLD 边界和空间导数。GM/T1 合并两种舍入顺序的估计。新增批量清单命令、启动并行和 41 组配对核查。[耗时与误差](../../validation/nonlinear_registration/README.md) |
| 2026-12-13，第一轮 | 统一样条方向、偏置场、PCG 判停与 CUDA 加速。补齐统一命令行的 `--execution` 透传。用解析 Jacobian 做 GPU GM 调制。[当时的 13 组配对](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/tree/760d6eea8b92750520e550832e6e720bbfbde445/validation/nonlinear_registration) |
| 2026-10-07，系数文件单位 | 修复 `make_fsl_coefficient_image` 未写空间／时间单位的问题，按 NEWIMAGE 写出 mm／sec（`xyzt_units=10`）；两项已有 I/O 测试通过。既有真实系数文件核对确认原候选为 0、官方为 10；没有重跑配准或新增速度结论。另明确完整 GM 对照的 moved／调制参考来自后续 `applywarp`／`fslmaths`，不是 FNIRT `--iout`。[保存合同与对照范围](../../validation/fnirt_output_header_20261007/README.md)。 |
| 2026-10-06，有限共享系统 | 固定真实H/RHS的69轮算术恢复、第二接受点组装定位；生产与GPU未改，[报告](../../validation/fnirt_shared_followup_20261006/README.md)。这不是新的完整FNIRT benchmark。 |
| 2026-10-06，自有CPU归约 | Numba/llvmlite的465项标量、186项相对范数及69轮保存系统轨迹逐位通过；生产未接入，[报告](../../validation/fnirt_cpu_reductions_20261006/README.md)。完整组装和非线性配准仍待验收。 |
| 2026-10-07，保存状态X0单列 | 同状态固定投影/λ，成熟CPU normal与bending的组合列相对L2为2.94e−15，59个词不同；该方向候选数据项全零，只验证边界正则项与接口。未运行完整H、PCG或配准，没有速度验收。[范围与时钟](../../validation/fnirt_cpu_sampler_case_20261006/hcol_x0_v1/README.md)。 |
| 2026-10-06，当前系统两臂 | 复用当前H/g/独立diagonal，旧/新求解器自然53/49轮，真实相对残差7.82e−4/4.17e−4，均通过原1e−3门；对另一存档原生系统解的距离不是同系统精度验收。保存解差方向解释了停止门下的参数分叉，未计算全局条件数、改生产或重跑完整配准。[结果、绑定与计时范围](../../validation/fnirt_cpu_current_replay_20261006/README.md)。 |
| 2026-10-06，当前状态重建 | 一次真实solve3 linearize/evaluate的count、SSD、bending、λ/cost及1177项gradient/独立diagonal与当前已存系统逐位相同；2.104秒为单点诊断时间，无callback/H/PCG或完整配准速度结论。私有checkpoint只保存于服务器；随后已完成下行的有限布局/callback验证，生产CPU/GPU未变。[报告](../../validation/fnirt_cpu_level_rehydrate_20261006/README.md)及[独立复核](../../validation/fnirt_cpu_level_rehydrate_20261006/root_review.public.json)。 |
| 2026-10-06，恢复后的矩阵作用 | 两臂各68个数组恢复原byte strides和逻辑值，三个unit列与存档H逐位同；七个真实/单位方向的优化CPU与原Torch callback全部逐位同。与CSC的四真实方向仅有maxabs≤3.55e−15的舍入差。共14callback/7CSC，0新evaluate/linearize/assembly/solver/native；3.515秒包含冷JIT，不是ABBA速度。本轮未接生产。[原始状态与计数](../../validation/fnirt_cpu_matrixfree_restore_20261006/README.md)及[独立复核](../../validation/fnirt_cpu_matrixfree_restore_20261006/root_review.public.json)。 |
| 2026-10-06，当前编译CPU平滑 | 一次保存图控制两幅18,579,456个FP32值均逐位相同，Numba实际parallel/OMP上下文及全部绑定保持。无新归一化/solver/完整配准，旧完整方向候选仍不采用。[报告](../../validation/fnirt_cpu_smoothing_bridge_20261006/README.md)。 |
| 2026-10-06，真实 callback 上的 PCG | 同一恢复半量LM系统的旧/新PCG自然49/53轮，实际相对残差7.102e−4 / 6.770e−4；更新向量相对L2差6.9665%。控制tau=0.001，未证明为历史solve3阻尼。两个保存系统的轮数不能交叉比较；没有完整配准或速度结论，CPU/GPU默认未变。[完整范围与首差](../../validation/fnirt_cpu_matrixfree_pcg_20261006/README.md)。 |
| 2026-10-06，首方向表达式 | 内部下限改值0；倒数再乘/直接除法产生332个1 ULP差异。两方向均匹配前轮保存值；同输入点积/范数末位差另列。0 callback/PCG/影像/官方运行，默认未接入。[原始标量和范围](../../validation/fnirt_cpu_initial_precondition_20261006/README.md)。 |
| 2026-10-06，平滑moving输入 | 唯一有限控制的12项前置/替换门通过；同点总g相对误差8.364e−7→2.359e−7，三coef分量各仅改善21%–30%。固定λ、没有新的solver/官方/整链；CPU/GPU生产未变。[单输入结果](../../validation/fnirt_cpu_rhs_moving_control_20261006/README.md)。 |
| 2026-10-04，最新 v27/v28 | CPU float32 采样的值、FOV 和梯度融合；SCG 梯度跳过未使用的能量/cost。83 项采样专项、33 项 SCG 专项和[完整真实末阶段轨迹](assets/cpu-scg-cost-skip-stage3-node8-20261004.public.json)通过；CPU评测节点 [26 项完整功能输出检查](assets/cpu-functional-v27-node8-20261004.public.json)及[八项新官方单次配对](assets/cpu-primary-v27-node8-20261004.public.json)完成，T1 单线程未达速度目标。H100 default 和完整 TBSS 各 16 次保存逐位相同、对应位置 allocation 不增加。 |
| 2026-10-04，normal SIMD v2 | FP64 空间法方程按原运算顺序执行八点 SIMD；105 项局部回归通过，完整 default/T1 的输出 SHA、停止条件和 PCG 计数保持一致。CPU评测节点 的四项完整官方单次配对见[历史报告](assets/cpu-default-t1-normal-simd-v2-20261004.public.json)。 |
| 2026-10-04 | CPU Gaussian 合并 offset 循环，bending 保留 dense 展开/原 sum 并融合逐元素乘方，FP64 法方程缓冲/固定 weight 布局复用，Jacobian limiter 保序筛选角点。216 项函数专项通过；v17/v19/v20 在完整公开 default 的 1/8 预算三输出 SHA 一致。最新 CPU 官方观测与 GPU 门槛见[专页](CPU_BENCHMARK.md)。 |
| 2026-10-02 | 跳过无用插值梯度、T1 强度映射复用、联合 PCG 增量场复用；三种预设在完整 pipeline 中实际执行，固定输入逐位比较，见[最新报告](../../validation/registration_lossless_20261002/README.md) |
| 2026-10-01 | T1 六级 joint intensity/bias、GPU smoothing/PCG/Gram 优化与同输入 FSL 对照，见[历史报告](../../validation/fmri/registration_gpu.current.public.json) |

## 7. 参考文献、原软件和资源

源码位置：[原软件 `fnirt-2203.0/fnirt.cpp`](https://git.fmrib.ox.ac.uk/fsl/fnirt/-/blob/27f514a182b5972094e30d8ea79f4fad89cbf03d/fnirt.cpp)；[FNIT `fnirt/registration.py`](../../src/fnit/fnirt/registration.py)。固定 tag/commit、Git tree 及每文件 SHA-256 见[来源清单](../../licenses/fsl/manifest.json)。

代码改写沿用 [FSL 6.0 非商业许可证](../../licenses/FSL-6.0.txt)，完整来源与再分发要求见[第三方声明](../../THIRD_PARTY_NOTICES.md)。

### 支持范围与许可

独立 CLI 支持一个 3D input/reference、可选 4×4 FLIRT affine、显式 binary reference
mask，以及上表四种预设和已实现参数的覆盖。传入官方 GM/T1 配置文件路径时，
先核对文件 SHA-256；不支持任意 `.cnf`、DCT basis、quadratic spline、局部
intensity model 或通用 `--inwarp`。TBSS 预设在直接配准时可选，dMRI pipeline
仍负责 weighted FLIRT 与九张参数图传播。

实现依据 FSL FNIRT 2203.0、basisfield 2203.1、miscmaths 2203.2、newimage
2203.11 和 warpfns 2203.0，受
[`FSL Software Licence, Release 6.0`](../../licenses/FSL-6.0.txt) 约束，仅用于该许可
允许的非商业用途。本项目不是官方 FSL 发布。上游版本、commit 和文件哈希见
[`licenses/fsl`](../../licenses/fsl/README.md)。

### 参考文献

- 参考文献：Andersson, Jenkinson & Smith, *Non-linear registration, aka spatial normalisation*, FMRIB Technical Report TR07JA2 (2007), [原文](https://www.fmrib.ox.ac.uk/datasets/techrep/tr07ja2/tr07ja2.pdf)。
- 原实现代码库：[FSL `fnirt`](https://git.fmrib.ox.ac.uk/fsl/fnirt)。

| 资源 | 用途 | 官方来源 | 大小 | SHA-256 | 是否允许 FNIT 再分发 |
|---|---|---|---|---|---|
| 本功能无模型权重；用户自备参考影像、掩膜或变换 | 定义目标网格/变换 | 各文件原作者 | 按实际文件 | 按实际文件 | 不随本功能发布用户数据 |

[完整历史说明与调试证据](../../validation/fnirt/readme_archive_20261005.md) · [返回主页](../../README.md)

<!-- 旧版文档锚点兼容 -->
<a id="1-功能简介"></a> <a id="2-python-调用输入输出与参数"></a> <a id="选择预设"></a> <a id="配置与覆盖规则"></a> <a id="pythongm-专用预设"></a> <a id="python-与命令行t1w-专用预设"></a> <a id="输出结构与坐标"></a> <a id="算法对应与数值边界"></a> <a id="gpu-执行方式"></a> <a id="cpu-执行方式"></a> <a id="3-命令行调用"></a> <a id="命令行无配置默认值"></a> <a id="命令行gm-专用预设"></a> <a id="t1w-六级预设"></a> <a id="4-原软件调用"></a> <a id="5-最新真实数据精度耗时与脑图"></a> <a id="2026-10-04最新-v27-的同-cpu-预算官方对照"></a> <a id="2026-10-02同输入无损复用"></a> <a id="t1w-专用预设当前-gpu-修复版"></a> <a id="其他预设的独立验证"></a> <a id="6-最近版本与-benchmark-记录"></a> <a id="7-参考文献原实现与许可"></a> <a id="支持范围与许可"></a> <a id="参考文献"></a>

### 世界坐标输出修复

估场可以继续使用 TF32。写出 `pull_transform` 时，高精度计算两组仿射坐标的差，再将毫米位移存为 float32，避免大体素坐标先被舍入。详见[同系数 10 例实测、脑内 Jacobian、误差与耗时](../../validation/fnirt/image_spline/coordinates/README.md)。
