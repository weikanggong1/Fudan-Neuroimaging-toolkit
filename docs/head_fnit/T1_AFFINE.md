# 全脑 T1 的 1 mm 网格与仿射初始化

## 功能和流程

该步骤从 BIDS 三维全脑 T1w 生成 1 mm 等方图、初始脑掩膜和个体到 MNI 的仿射。它为后续非线性配准提供初值。初始脑掩膜仅用于配准，不用于计算最终组织体积。全程使用 nibabel 与 FNIT 的 PyTorch 实现，不调用 FSL，不执行梯度非线性校正。

```mermaid
flowchart TD
    A[全脑 T1w] --> B[转换到 RAS 并保留物理中心]
    B --> C[抗混叠后重采样至 1 mm]
    C --> D[全头 BET 迭代更新中心]
    D --> E{体积及仿射质控}
    E -->|通过| F[初始脑掩膜与 12 自由度仿射]
    E -->|失败| G[定位头顶并裁剪至多 170 mm]
    G --> H[三档 BET 并回填全头网格]
    H --> I[小角度仿射搜索与质控]
    I -->|有合格候选| J[按模板 Dice 选取最优候选]
    J --> F
    I -->|全部失败| K[记录失败原因并停止该次初始化]
```

原始 T1w 按照物理轴向转为 RAS。仅当输入采样间距小于 1 mm 时，才沿对应方向做高斯抗混叠。按源体素计算的标准差为 `sqrt(max((1 / spacing_mm)^2 - 1, 0)) / sqrt(8 ln 2)`。在物理中心不变的条件下三线性插值，边界复制最近体素。图像保存为 float32，网格和曲率等对舍入敏感的中间量使用 float64。

初次提脑的分数阈值为 0.50。算法根据掩膜内强度大于 0.001 的体素计算加权质心，重新初始化网格，直到质心移动小于一个体素或完成 11 轮。掩膜体积必须大于 600 mL 且小于 2200 mL。通过体积检查后，`TorchFLIRT` 以相关比为代价，按 8、4、2、1 mm 尺度进行 12 自由度仿射配准，三轴角度搜索范围为 ±90°。参考图为 1 mm MNI152 脑图。此步不使用权重图。

全头初始化失败时，按切片亮体素占比确定顶部，保留至多 170 mm 的头部区域，分别用 0.36、0.45、0.55 三档阈值提脑。将掩膜回填原工作网格后，用相同代价及 ±25° 搜索。每个候选的线性部分行列式须在 (0.55, 2.2) 内，三列方向与各自坐标轴的余弦均须大于 0.60。最近邻映射后的脑掩膜与 Oxford 模板掩膜 Dice 须至少为 0.85。通过检查的候选中取 Dice 最高者。若没有候选通过，检查采集覆盖范围、方向、模板及 `affine_qc.json` 中的失败记录。

## Python 调用

```python
from pathlib import Path
import nibabel as nb
from fnit.head_fnit.engine.src.t1_affine import to_iso, initialize

# 原始三维 T1w 和经过核验的 1 mm 标准参考。只读取原始数据。
subject_t1 = Path("/data/study/bids/sub-example/ses-01/anat/sub-example_ses-01_T1w.nii.gz")
resources = Path("/data/study/resources")
reference_brain = nb.load(resources / "MNI152_T1_1mm_brain.nii.gz")
reference_mask = nb.load(resources / "oxford_t1/MNI152_T1_1mm_brain_mask.nii.gz")
working_directory = Path("/data/study/run/t1_initialization")
working_directory.mkdir(parents=True, exist_ok=True)

# 保持体素中心对应的物理位置，写出并返回 1 mm 图像。
isotropic_t1 = to_iso(subject_t1, working_directory / "T1_iso.nii.gz", device="cuda:0")
brain_mask, forward_matrix, quality_control = initialize(
    isotropic_t1, reference_brain, reference_mask, working_directory, device="cuda:0"
)
print(quality_control["initialization"]["selected"])
```

| 参数 | 类型和用途 |
|---|---|
| `to_iso(path, out)` 的 `path` | 原始全脑三维 T1w NIfTI 路径，有效的 sform 或 qform，数值有限，至少一个正值。 |
| `to_iso` 的 `out` | 1 mm NIfTI 文件路径，父目录须已存在。函数返回 nibabel 图像。 |
| `initialize` 的 `image` | `to_iso` 返回的 RAS 三维 1 mm 个体图像。 |
| `reference` | 1 mm MNI152 T1 去颅骨模板的 nibabel 图像，维度为 182 × 218 × 182。 |
| `template_mask` | 与参考图网格一致的 Oxford 1 mm 脑掩膜，取大于 0.5 的区域，仅用于质控。 |
| `initialize` 的 `out` | 该例独立工作目录。函数自动创建目录，并写入下表中的中间文件。 |
| `device` | 两个函数默认均为 `cuda:0`，表示当前可见的第一张 GPU。初始化使用 CUDA 快速搜索。 |

| 返回值或文件 | 内容 |
|---|---|
| `brain_mask`、`T1_initial_mask.nii.gz` | 个体 1 mm 网格上的布尔张量，文件以 uint8 保存。 |
| `T1_initial_brain.nii.gz` | 初始掩膜与 1 mm T1 图像的逐体素乘积。 |
| `forward_matrix`、`T1_to_MNI_linear.mat` | 个体到模板的 4 × 4 FSL scaled-mm 矩阵。应用到 RAS 世界坐标前需转换坐标系。 |
| `T1_brain_linear.nii.gz` | 仿射后在参考网格重采样的 T1 脑图。后续非线性结果另行生成。 |
| `quality_control`、`affine_qc.json` | 返回 FLIRT 质控字典，键 `initialization` 对应 JSON 内容。记录选中方案、所有候选的裁剪边界、阈值、迭代中心、网格自交评分、掩膜体积、验收结果和耗时。 |

以上路径是独立调用时的中间产物。完整 HEAD 流程的最终文件按[统一布局](README.md)归档。

## 命令行

通过访视入口运行。以下命令包含其他可用模态。

```bash
FNIT_Head_fnit --bids /data/study/bids --subject sub-example --session ses-01 \
  --assets /data/study/resources --work-root /data/study/run --batch t1-check
```

## 对照软件

下列命令用于说明独立参考流程。原版在相同 1 mm 工作网格上先做全头提脑。若体积或仿射质控失败，按上述三档阈值逐一尝试裁剪分支。FNIT 运行时不需要这些命令。

```bash
reference="$FSLDIR/data/standard/MNI152_T1_1mm_brain"
bet T1_iso whole -R -m
flirt -in whole -ref "$reference" -dof 12 -cost corratio -omat whole.mat
flirt -in whole_mask -ref "$reference" -applyxfm -init whole.mat \
  -interp nearestneighbour -out whole_mapped

# 仅在全头分支失败时执行。每档先检查掩膜体积。
robustfov -i T1_iso -r crop -m crop2full.mat
for fraction in 0.36 0.45 0.55; do
  prefix="attempt_$fraction"
  bet crop "${prefix}_crop" -R -m -f "$fraction"
  flirt -in "${prefix}_crop_mask" -ref T1_iso -applyxfm -usesqform \
    -interp nearestneighbour -out "${prefix}_mask"
  fslmaths T1_iso -mas "${prefix}_mask" "$prefix"
  flirt -in "$prefix" -ref "$reference" -dof 12 -cost corratio \
    -searchrx -25 25 -searchry -25 25 -searchrz -25 25 -omat "$prefix.mat"
  flirt -in "${prefix}_mask" -ref "$reference" -applyxfm -init "$prefix.mat" \
    -interp nearestneighbour -out "${prefix}_mapped"
done
```

## 实测

### 两次 HEAD 访视

两套结果均从同一批全脑 BIDS T1w 出发。这里比较原版已归档的初始化结果，本轮没有再次运行原软件。配准误差按 Oxford 1 mm 脑掩膜中的 1,959,699 个模板体素计算。分别用两套仿射逆变换得到个体空间采样点，统计二者的欧氏距离。

| 访视 | 选中方案 | 1 mm 图像最大绝对差 | 初始掩膜体素数 | 对照掩膜 Dice | 逆采样距离均值 / P95 / 最大值，mm |
|---|---|---:|---:|---:|---:|
| A | 全头，0.50 | 0 | 1,386,517 | 1.000000 | 0.01279 / 0.02577 / 0.03319 |
| B | 裁剪后，0.36 | 5.82 × 10⁻¹¹ | 1,387,121 | 1.000000 | 0.01753 / 0.02959 / 0.03883 |

A 的 1 mm 图像逐体素一致。B 有 5,862 个体素存在微小浮点差异，平均绝对差为 1.44 × 10⁻¹⁵。B 的全头候选体积为 3,231.922 mL，未通过检查。两套算法独立得到相同的裁剪区间，起于从零计数的第 81 层，共 170 层。三档候选的体积均与对照一致，依次为 1,387.121、1,299.480 和 1,196.133 mL。

| 访视 | FNIT 重采样，秒 | FNIT 掩膜与仿射，秒 | FNIT 合计，秒 | FNIT 显存峰值，GB | 原版掩膜与仿射时间估算，秒 |
|---|---:|---:|---:|---:|---:|
| A | 5.646 | 7.100 | 12.746 | 1.552 | 47.480 |
| B | 2.574 | 19.054 | 21.628 | 1.442 | 100.512 |

FNIT 在一张共享 GPU 上顺序执行，按同步后的实际耗时统计，含读取和中间文件写入。A 首先运行，B 复用了已加载的代码。原版未记录该子步骤的独立计时。经逐字节核对，旧运行目录的两份 T1 图像、掩膜和两份 JSON 与原版交付结果一致。表中原版的估算仅取原运行目录中 `T1_grid.json` 与 `affine_qc.json` 的写入时间差，受共享存储和调度影响，未据此推算加速比。后续非线性配准和其他模态不在本表计时范围内。

### FNIT 标准测试集

10 例均从各自的三维 BIDS T1w 开始。原始网格包括 256 × 156 × 256 和 156 × 256 × 256 两种排列，较粗方向的采样间距约为 1.30 mm。每例均核查掩膜回读、仿射矩阵有限性、重采样结果网格及模板质控。10/10 例通过，均选用全头分支。独立的裁剪分支由 HEAD 访视 B 覆盖。

| 例号 | 重采样，秒 | 掩膜与仿射，秒 | 合计，秒 | 与模板脑掩膜 Dice |
|---|---:|---:|---:|---:|
| 01 | 1.906 | 9.339 | 11.245 | 0.92837 |
| 02 | 3.195 | 6.862 | 10.057 | 0.93348 |
| 03 | 1.650 | 4.679 | 6.330 | 0.95407 |
| 04 | 1.844 | 5.641 | 7.485 | 0.93327 |
| 05 | 1.942 | 6.804 | 8.746 | 0.93948 |
| 06 | 2.177 | 4.971 | 7.148 | 0.93172 |
| 07 | 1.679 | 4.619 | 6.298 | 0.93062 |
| 08 | 1.797 | 4.019 | 5.815 | 0.94391 |
| 09 | 1.802 | 4.641 | 6.443 | 0.94620 |
| 10 | 1.713 | 5.909 | 7.621 | 0.91266 |
| 中位数 | 1.823 | 5.306 | 7.317 | 0.93337 |

10 例合计 77.189 秒，最高显存分配为 1.446 GB。各列中位数独立计算。标准集缺少同输入的原软件初始化结果，表中 Dice 衡量配准后脑掩膜与模板的重叠，不能据此判断与原版的吻合程度。这 10 例覆盖的采样和视野范围有限。

### 脑图质控示例

在上面的 Python 示例之后运行以下代码，可将线性配准后的 T1 与模板外轮廓叠加。轴位检查左右偏移，冠状位检查上下位置与脑顶覆盖。静态图只显示两个截面，复核时还应浏览完整体积。

```python
import matplotlib.pyplot as plt
import numpy as np

registered = nb.load(working_directory / "T1_brain_linear.nii.gz").get_fdata(dtype=np.float32)
standard_mask = reference_mask.get_fdata(dtype=np.float32) > 0.5
figure, axes = plt.subplots(1, 2, figsize=(7, 4))
for panel, axis, index in zip(axes, (2, 1), (93, 113)):
    panel.imshow(np.take(registered, index, axis=axis).T, cmap="gray", origin="lower")
    panel.contour(np.take(standard_mask, index, axis=axis).T, levels=[0.5], colors=["cyan"])
    panel.set_axis_off()
figure.savefig(working_directory / "T1_affine_qc.png", dpi=150, bbox_inches="tight")
plt.close(figure)
```

## 修订记录

- 旧版使用另一种初始脑掩膜。A、B 与原版的掩膜 Dice 为 0.92349、0.91453，逆采样误差均值为 1.75633、0.89989 mm。
- 首次加入 1 mm 网格对齐、迭代 BET、自动裁剪和仿射搜索范围控制后，A 的初始掩膜逐体素一致。B 仍相差 59,116 个体素，Dice 为 0.97864，逆采样误差均值为 0.16455 mm。将输入换成对照的 1 mm 图像也出现相同差异。
- 进一步核查发现，曲率增益的双曲正切在 GPU 和参考标量运算间存在末位舍入差异。反复移动网格时，最近邻采样可能跨过不同的体素边界。仅在 T1 路径启用按参考舍入顺序计算的双精度 PyTorch 曲率函数后，两例掩膜的差异体素数均为零。标量核查覆盖 −30 至 30 的 1,500,001 个等距输入。当前设备上与参考标量双曲正切逐点一致。
- FNIT 已有 `feat_scaling.initial_shape` 新增可选的体素坐标 `centre`，`evolve` 新增 `fraction`、`curvature_tanh`。省略时仍按原 FEAT 的初始质心、0.30 阈值和 `torch.tanh` 执行。`TorchFLIRT(search_limit_deg=25)` 设置三轴角度搜索上限的绝对值，取值范围为 (0, 180] 度，默认 90。关闭角度搜索时不生效。以上变更不改变其他调用的默认参数。

## 实现与文献

- [FNIT T1 初始化](../../src/fnit/head_fnit/engine/src/t1_affine.py)、[FNIT FEAT 网格](../../src/fnit/feat/feat_scaling.py)、[FNIT FLIRT](../../src/fnit/flirt/core.py)。
- FSL 原实现包括 [BET 迭代脚本](https://git.fmrib.ox.ac.uk/fsl/bet2/-/blob/2111.9/bet)、[BET2 网格演化](https://git.fmrib.ox.ac.uk/fsl/bet2/-/blob/2111.9/bet2.cpp)、[robustfov](https://git.fmrib.ox.ac.uk/fsl/bet2/-/blob/2111.9/robustfov.cc)、[FLIRT](https://git.fmrib.ox.ac.uk/fsl/flirt) 和 [NEWIMAGE](https://git.fmrib.ox.ac.uk/fsl/newimage/-/blob/2601.0/newimage.cc)。
- 双曲正切的数值方法参考 [fdlibm 的指数减一近似](https://www.netlib.org/fdlibm/s_expm1.c) 和 [双曲正切的分段求值](https://www.netlib.org/fdlibm/s_tanh.c)。生产运行不链接这些源文件。
- [Smith，2002，快速自动脑提取](https://doi.org/10.1002/hbm.10062)、[Jenkinson 与 Smith，2001，仿射配准的全局优化](https://doi.org/10.1016/S1361-8415(01)00036-6)、[Alfaro-Almagro 等，2018，UK Biobank 多模态影像处理](https://doi.org/10.1016/j.neuroimage.2017.10.034)。

