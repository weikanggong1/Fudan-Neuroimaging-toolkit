# HEAD 静息态 BOLD 的 WM、CSF 和 12 项头动回归

[原生 FNIT](../head_fnit/README.md) 和 [原软件参考流程](../head_orig/README.md) 默认在空间映射之前联合回归白质与脑脊液平均信号、刚体运动及其一阶差分。无需增加开关。原有高通和非激进 ICA-AROMA 保留。使用新批次运行，防止沿用旧时序、网络或表面配准缓存。

```mermaid
flowchart TD
   A[经运动和畸变校正的 BOLD] --> B[非激进 ICA-AROMA 和高通]
   T[T1 分割概率图] --> E[按 BBR 变换映射至原生 EPI 网格]
   E --> W[脑掩膜内分别提取 WM 和 CSF 平均信号]
   B --> W
   R[6 列刚体运动] --> D[原 6 列和 6 个一阶差分]
   W --> N[14 列联合回归并恢复各体素均值]
   D --> N
   B --> N
   N --> V[2 mm MNI 体积]
   N --> S[皮层采样和双侧 fsLR 32k]
   V --> C[91k CIFTI]
   S --> C
   V --> F[体积网络与双回归]
   C --> G[表面网络与双回归]
   F --> I[FC、偏相关和节点振幅]
   G --> I
```

## 模型及输入

每次访视、每套流程各拟合一次。白质和脑脊液概率图分别取自 T1 分割的 PVE 2 和 PVE 0，按本次配准三线性插值到校正后的原生 EPI 网格。脑掩膜内，以组织概率至少 0.90 且另一组织概率低于 0.90 的位置取均值。空组织、恒定组织时间序列、非有限数据、错位时序和没有剩余自由度的模型会报错。

设计矩阵前两列为白质和脑脊液平均信号，接着是沿 x、y、z 的旋转量（弧度）、平移量（毫米），最后六列为当前帧减前一帧，首帧差分为零。保留全部时间点。没有额外加入全局信号、头动平方项、FD、DVARS 或删帧。

对各列去均值和归一化，利用 SVD 求有效列空间的正交基 Q。每个体素的输出为原始序列减去其去均值信号在 Q 上的投影。这样在带截距回归后恢复原始时间均值，便于计算 tSNR。设计相关时按实际秩计算本步骤剩余自由度，该值未包含此前滤波或 ICA 的自由度损失。投影采用双精度计算并按块写入 float32，降低大均值造成的残余误差，原生空间重采样等其余步骤保留原有精度设置。

## Python 调用

```python
from pathlib import Path
import nibabel as nib
import numpy as np
from fnit.head_regress import regress, save_design

# 使用已完成 ICA-AROMA 和高通、尚未做本次联合回归的序列
native_directory = Path("work/native")
bold_image = nib.load(native_directory / "post_aroma_hp.nii.gz")
bold_signal = bold_image.get_fdata(dtype=np.float32)

def read_native_map(filename):
    image = nib.load(native_directory / filename)
    assert image.shape == bold_image.shape[:3]
    np.testing.assert_allclose(image.affine, bold_image.affine, rtol=0, atol=1e-4)
    return image.get_fdata(dtype=np.float32)

brain_mask = read_native_map("func_mask.nii.gz") > 0
white_matter = read_native_map("wm_pve.nii.gz")
cerebrospinal_fluid = read_native_map("csf_pve.nii.gz")
motion_parameters = np.loadtxt(native_directory / "motion.par")
clean_signal, design_matrix, report = regress(
    bold_signal, brain_mask, white_matter, cerebrospinal_fluid, motion_parameters
)
output_directory = Path("derived/func")
save_design(output_directory, design_matrix, report)
output_image = nib.Nifti1Image(clean_signal, bold_image.affine, bold_image.header.copy())
output_image.set_data_dtype(np.float32)
nib.save(output_image, output_directory / "clean_native.nii.gz")
```

| 参数 | 格式与含义 |
|---|---|
| `data` | 末轴为时间的四维 BOLD 或 V × T 矩阵，支持 NumPy 数组及指定设备的 PyTorch 张量。 |
| `mask` | 与空间维度匹配的脑掩膜，正数表示纳入。已选取脑内体素的矩阵可传 None。掩膜外返回零。 |
| `wm_pve`、`csf_pve` | 已在同一 BOLD 网格的白质、脑脊液概率，取值 0 至 1。矩阵输入时按同一体素顺序提供向量。 |
| `motion` | T × 6，旋转在前、平移在后，按 BOLD 帧顺序排列。 |
| `folder`、`design`、`qc` | `save_design` 写入的目标目录、回归返回的 T × 14 双精度设计矩阵和审查字典。 |
| `apply_design(data, mask, design)` | 仅在时间点和模型完全相同、空间操作为固定线性映射时复用已估计设计。输入末轴为时间，返回同形状 float32。请勿对已经回归的最终序列重复调用。 |

## 命令行

两套流程均从 BIDS 读取。资源、环境及可选参数见上方对应入口。以下示例的工作目录和批次应指向新的输出。

```bash
FNIT_Head_fnit --bids "$BIDS" --subject "$SUBJECT" --session "$SESSION" \
  --assets "$ASSETS" --work-root "$WORK_ROOT" --batch rest14
# 原软件验证环境单独执行
python -B "$REF/pipeline.py" --subject "$SUBJECT" --session "$SESSION" --cpus 16 --execute
# SESSION_NEW 和 SESSION_PREVIOUS 是同一受试者、同一流程的两份访视目录
python validation/head_regress/verify_endpoints.py \
  --session "$SESSION_NEW" --previous "$SESSION_PREVIOUS" --out "$QC_DIRECTORY"
```

验收命令按当前设计回查本次与之前的同网格时间序列。参数 `--session` 指向新交付的 ses 目录，`--previous` 为旧版同一访视，`--out` 保存 `nuisance_endpoints.json` 与 `nuisance_endpoints.png`。报告包括各混杂变量的残余相关、投影能量、MNI 切片、示例时间序列和灰坐标对应检查。

### 独立原软件对照

可在单独的 AFNI 验证环境用相同脑掩膜和 14 列设计检查投影。下列命令移除常数项和混杂变量，再将原均值加回。FNIT 运行路径只调用本项目的实现。

```bash
tail -n +2 "$DESIGN_TSV" > nuisance.1D
3dTproject -input "$PRE_REGRESSION_BOLD" -mask "$BRAIN_MASK" -polort 0 -ort nuisance.1D -prefix residual.nii.gz
3dTstat -mean -prefix temporal_mean.nii.gz "$PRE_REGRESSION_BOLD"
3dcalc -a residual.nii.gz -b temporal_mean.nii.gz -c "$BRAIN_MASK" -expr '(a+b)*step(c)' -datum float -prefix clean_native.nii.gz
```

## 主要输出

| 相对路径 | 内容 |
|---|---|
| `func/clean_native.nii.gz` | 原生空间回归后的四维时序。 |
| `func/nuisance.tsv` 和 `func/nuisance.json` | 14 条实际回归量、体素数、有效秩、自由度及文件摘要。原有 `confounds.tsv` 另保留头动和质量指标。 |
| `mni/func/*_desc-AROMA_bold.nii.gz` | 唯一标准空间 BOLD 时间序列，2 mm，已完成全部去噪和本次回归。保留旧文件名以便现有下游读取。核查 JSON 中的 `nuisance` 确认版本。 |
| `func/surface/fsLR32k/{L,R}.rest.func.gii` 及 `*.rest.sm2.func.gii` | 左右半球原始分辨率与 2 mm 平滑的回归后表面信号，每侧 32,492 个顶点。 |
| `mni/func/surface/rest.91k.dtseries.nii` | T × 91,282，合并 fsLR 皮层信号和 MNI 皮层下信号。 |
| `func/networks/`、`idp/` | 四组节点时序、完整和偏相关、振幅及全模态汇总表。网络核对使用相关系数 r 和 amplitude 列。 |

## 实测与版本记录

本次使用两次真实访视，复用已核验的运动、解剖变换及 ICA 上游。原软件从 ICA 输出重新执行高通、组织投影和回归，两个访视均与其增量计算结果逐体素一致，设计文件逐字节一致。体积和表面复用同一组固定空间算子，另对首、中、末帧执行 FSL 和 Workbench 直接重投影，最大相对 RMS 为 9.20 × 10⁻⁸。FNIT 从高通后原生时序开始，重新计算 MNI、表面采样、MSMAll、网络和双回归。独立 CPU 最小二乘转为 float32 后与两套输出分别一致。没有将独立 AFNI 示例当作实测。

| 访视与流程 | 帧数 | WM / CSF 体素 | 秩 / 剩余自由度 | MNI 残余相关 P99 | CIFTI 残余相关 P99 |
|---|---:|---:|---:|---:|---:|
| 5 T 原软件 | 300 | 21,732 / 12,015 | 14 / 285 | 5.47e−7 | 7.30e−7 |
| 5 T FNIT | 300 | 21,699 / 12,036 | 14 / 285 | 6.86e−7 | 1.34e−6 |
| 3 T 原软件 | 240 | 7,433 / 3,865 | 14 / 225 | 1.03e−6 | 1.06e−6 |
| 3 T FNIT | 240 | 7,426 / 3,783 | 14 / 225 | 1.32e−6 | 2.18e−6 |

每个位置计算去均值后与 14 列的最大绝对相关，再取空间第 99 百分位。忽略标准差低于正值中位数 5% 的近常量位置。四份结果各七个输出的该指标均低于 2.41e−6。皮层和皮层下灰坐标分别与对应平滑表面及 MNI 位置逐值相等。每张表重算了 6,591 项网络值和 38 项标量，其中 10 项清洗后标量发生变化。原软件振幅沿用样本标准差，原生流程沿用总体标准差。

| 耗时，5 T / 3 T，秒 | 原软件参考 | 原生 FNIT |
|---|---:|---:|
| 原软件高通、组织投影与回归，或 FNIT 原生回归及读写 | 73.68 / 16.66 | 6.69 / 2.36 |
| 原软件增量投影，或 FNIT 体积映射及网络 | 85 / 58 | 64.55 / 45.29 |
| 原软件功能指标重算，或 FNIT 初次表面采样和网络 | 149.25 / 83.04 | 34.73 / 28.76 |
| 原生 MSMAll 和 DeDrift | 沿用已验证的映射 | 309.17 / 322.27 |

各阶段边界不同，部分步骤并行或互相包含。这里是分支复核耗时，不能相加推算整例加速。旧版本和整例耗时见[验证索引](../BENCHMARK_INDEX.md)。此前标准空间保留去噪前序列。本版移除该交付项，为回归设计、体积、表面、CIFTI 和网络文件增加一致性检查。进入分析时以新结果的质控记录为准，历史文件仅有相同名称不足以证明已完成回归。

参考 [FNIT 混杂回归](../../src/fnit/fmri/confounds.py)、[AFNI 3dTproject](https://afni.nimh.nih.gov/pub/dist/doc/program_help/3dTproject.html)、[Ciric 等的混杂回归对照](https://pmc.ncbi.nlm.nih.gov/articles/PMC5483393/) 和 [ICA-AROMA](https://github.com/maartenmennes/ICA-AROMA)。
