# 六张 DTI 参数图的 FA 配准与白质骨架采样

`FNIT_tbss_dti` 对单个受试者的 FA 估计一次仿射和非线性形变，将六张原生 DTI 图转换到 FMRIB58 1 mm 参考网格。白质骨架沿用 Oxford BIP 的单人模板掩膜。可选输出将原生六图直接采样到 MNI 2 mm。输入可以来自单壳或多壳采集的 DTI 拟合，无需提供 NODDI 图。该接口不处理原始 4D 扩散序列，也不实施群体 TBSS 的统计分析。

```mermaid
flowchart LR
    tensor[原生 FA、MD、MO、L1、L2、L3] --> fa[FA 预处理与配准权重]
    fa --> linear[12 自由度 FLIRT]
    linear --> warp[Oxford 三级 FNIRT]
    warp --> standard[1 mm 六图]
    tensor --> standard
    standard --> skeleton[FA 支持域和模板骨架]
    warp --> extra[可选 2 mm 六图]
    tensor --> extra
```

## Python 调用

```python
from pathlib import Path
from fnit.dmri_pipeline.tbss_dti import FNIT_tbss_dti

# 三个目录分别放原生 DTI 图、标准模板和全新输出。
native_directory = Path("native")
template_directory = Path("templates")
output_directory = Path("result")
tensor_maps = {
    name: native_directory / f"dti_{name}.nii.gz"
    for name in ("FA", "MD", "MO", "L1", "L2", "L3")
}
result = FNIT_tbss_dti(
    maps=tensor_maps,
    reference=template_directory / "FMRIB58_FA_1mm.nii.gz",
    skeleton=template_directory / "FMRIB58_FA-skeleton_1mm.nii.gz",
    reference_2mm=template_directory / "MNI152_T1_2mm.nii.gz",
    output_dir=output_directory,
    device="cuda:0",
    overwrite=False,
)
print(result.coefficients.shape, result.skeleton_mask.shape)
```

所有输入参数图使用同一原生网格和仿射，格式为 3D NIfTI 或单帧 4D NIfTI。各键值可以是 NIfTI 路径或已加载的 nibabel 图像。输入应已完成脑掩膜处理，背景为零，数值须有限。模板由使用者按原发布方许可准备，程序不下载或分发模板。

| Python 参数 | 命令行参数 | 含义 |
|---|---|---|
| `maps["FA"]` | `--fa` | 各向异性分数，无量纲。配准取不大于 1 的值，再处理脑边缘。 |
| `maps["MD"]` | `--md` | 平均弥散率，通常为 mm²/s。 |
| `maps["MO"]` | `--mo` | 扩散张量模式，无量纲，可为负值。 |
| `maps["L1"]` | `--l1` | 第一特征值，即轴向弥散率，通常为 mm²/s。 |
| `maps["L2"]` | `--l2` | 第二特征值，单位同 L1。 |
| `maps["L3"]` | `--l3` | 第三特征值，单位同 L1。 |
| `reference` | `--reference` | FMRIB58 1 mm FA 模板路径，配准目标和 1 mm 输出网格。 |
| `skeleton` | `--skeleton` | 同网格浮点或整数模板骨架路径，必须采用原始放大尺度，阈值为 2000。 |
| `reference_2mm` | `--reference-2mm` | 可选 MNI 2 mm 网格路径，原点及方向须与 1 mm 模板一致。缺省仅写 1 mm。 |
| `output_dir` | `--output-dir` | 输出目录。不同输入、目标或配置建议使用新目录。 |
| `device` | `--device` | 默认 `cuda:0`。必须有可用 CUDA 设备。 |
| `overwrite` | `--overwrite` | 默认 False，指定后允许覆盖同名结果。不会删除本次未请求的旧文件。 |

函数返回 `TBSSResult`。其中 `standard_maps`、`skeleton_maps` 是按上述六个键索引的 nibabel 图像字典。`affine` 为 FLIRT 4×4 矩阵。`coefficients`、`jacobian`、`preprocessed_fa`、`registration_weight`、`skeleton_mask` 是对应图像，`qc` 给出算法设置与收敛信息。2 mm 图单独写盘。

| 相对输出路径 | 结构及含义 |
|---|---|
| `dti_FA_preprocessed.nii.gz`、`dti_FA_registration_weight.nii.gz` | 原生 3D。配准用 FA 和输入权重。权重为 1 减去支持域两次膨胀的结果，再加原支持域。 |
| `dti_FA_to_MNI_affine.mat` | 原生 FA 到 1 mm 目标的 FLIRT 缩放毫米矩阵。 |
| `dti_FA_to_MNI_warp.nii.gz` | 末级三分量样条系数，头信息已携带仿射。应用时勿再传入同一仿射。系数网格与体素位移场不同。 |
| `dti_FA_to_MNI_jacobian.nii.gz` | 1 mm 非线性雅可比行列式图，可检查局部体积改变。 |
| `standard/{键}.nii.gz` | 1 mm 六张 3D 图。FA 使用预处理图，且限制在模板与实际 FA 的非零交集。 |
| `skeleton_mask.nii.gz`、`skeleton/{键}.nii.gz` | 1 mm 二值骨架及掩膜后的六张 3D 图。骨架取模板骨架 ≥2000 与 FA 有效域的交集。 |
| `voxel_2mm/{键}.nii.gz` | 可选 2 mm 六张原生标量的直接重采样。FA 使用未腐蚀的原图。 |
| `tbss_report.json`、`dti_report.json` | 逐级优化设置、算法限制、主要步骤耗时及 PyTorch 显存峰值。 |

## 命令行

```bash
native_directory=native
template_directory=templates
output_directory=result
python -m fnit.dmri_pipeline.tbss_dti \
  --fa "$native_directory/dti_FA.nii.gz" --md "$native_directory/dti_MD.nii.gz" \
  --mo "$native_directory/dti_MO.nii.gz" --l1 "$native_directory/dti_L1.nii.gz" \
  --l2 "$native_directory/dti_L2.nii.gz" --l3 "$native_directory/dti_L3.nii.gz" \
  --reference "$template_directory/FMRIB58_FA_1mm.nii.gz" \
  --skeleton "$template_directory/FMRIB58_FA-skeleton_1mm.nii.gz" \
  --reference-2mm "$template_directory/MNI152_T1_2mm.nii.gz" \
  --device cuda:0 --output-dir "$output_directory"
```

新入口启用 `TBSSConfig(tensor_only=True, cuda_masks=True, oxford_roi=True)`。三个参数分别控制仅接受六张张量标量、用 CUDA 处理掩膜、使用 Oxford 边界定义。底层接口三个参数的默认值均为 False，原九图调用保持原行为。CUDA 使用 TF32 矩阵运算，标量图为 float32，沿用 FNIRT 原求解精度。未使用 float16。

## 原软件与验证

正式处理不调用 FSL。独立对照使用 FSL 的 FLIRT、三次 FNIRT 和 applywarp。每例先执行 `fslmaths -min 1 -ero -roi 1 X 1 Y 1 Z 0 1`，X、Y、Z 为实际尺寸。FSL 对越界邻居不做零填充，ROI 从索引 1 开始，长度为整个轴长，因而可保留末端面上的有效值。若直接清空双端，在本次十例中有两例分别改变 2 和 56 个体素。该差别集中在最高轴向层。新路径按字面 ROI 实现，并检查两套软件的预处理 FA 和配准权重逐体素相等。

```bash
# 在独立验证目录运行，配置、模板和 FSL 按相应许可自行准备。
flirt -ref "$reference" -in fa -inweight mask -dof 12 -omat affine.mat
fnirt --ref="$reference" --in=fa --aff=affine.mat \
  --config="$config/oxford_s1.cnf" --cout=s1 --intout=intensity
fnirt --ref="$reference" --in=fa --inwarp=s1 --intin=intensity.txt \
  --config="$config/oxford_s2.cnf" --cout=s2
fnirt --ref="$reference" --in=fa --inwarp=s2 --intin=intensity.txt \
  --config="$config/oxford_s3.cnf" --cout=warp
applywarp -i "$native_fa" --ref="$reference_2mm" -w warp \
  --rel --interp=trilinear -o FA_2mm
```

其余操作及完整调用见 [独立验证脚本](../../../validation/tbss_dti/README.md)。第一级为 8、4、2、2 倍下采样和四轮 LM 优化，各最多迭代 5 次。第二、三级在完整网格上采用 SCG，最多迭代 50 和 25 次。额外 2 mm 是输出网格，不改变三个拟合阶段。FNIT 在内存中传递强度参数、矩阵和系数。求解器浮点运算和拓扑修正与 FSL 仍有差异。

## 真实数据结果

### 2026-12-20 六图入口配对复测

比较新旧 FNIT 从启动独立进程到输出文件写完的时间。每例两版在同一张 H200 上交替先后运行，排队和离线比较不计时。基线为 `d7f80606`，发布代码为 `15a1d357`，与实测候选 `42e750f9` 的运行代码和测试一致。每对使用同一份 FA、MD、L1、L2、L3、MO 和相同模板。这项测试覆盖独立的 1 mm 标准空间和骨架输出，不计上游 EDDY、张量拟合或可选的 2 mm 输出。

| 队列 | 例数 | FNIT 基线（秒） | FNIT 候选（秒） | 用时减少 | FSL（秒） | FSL / 候选 | 标准空间 r | 骨架 r | 骨架掩膜 Dice |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 标准十人 | 10 | 21.498 | 19.387 | 9.82% | 932.423 | 48.10× | 0.996171 | 0.988395 | 0.999439 |
| ON-Harmony 补充组 | 11 | 22.116 | 19.699 | 10.93% | 1382.244 | 70.17× | 0.995751 | 0.995239 | 0.999861 |

表中时间和 Dice 为逐例均值，r 对六张图等权平均。FSL 每例使用单个 CPU 线程。标准十人的 FSL 结果为本轮补测，补充组沿用上轮同输入记录。两版的 357 张 NIfTI 和 21 份仿射逐字节相同。与 FSL 对照时，两版各图的相关、平均绝对误差和相对 L2 相同。

| 队列与版本 | 配准和计算（秒） | 读写等 API 其余时间（秒） | 进程内其余时间（秒） |
|---|---:|---:|---:|
| 标准十人，基线 | 10.035 | 4.219 | 7.244 |
| 标准十人，候选 | 10.045 | 3.226 | 6.116 |
| ON-Harmony 补充组，基线 | 10.435 | 4.415 | 7.266 |
| ON-Harmony 补充组，候选 | 10.110 | 3.236 | 6.353 |

| FSL 单线程（秒） | 预处理 | FLIRT | FNIRT 第一级 | 第二级 | 第三级 | 图像输出 |
|---|---:|---:|---:|---:|---:|---:|
| 标准十人 | 1.083 | 20.330 | 68.341 | 542.638 | 279.448 | 20.578 |
| ON-Harmony 补充组 | 0.839 | 21.301 | 102.215 | 797.042 | 426.733 | 34.098 |

标准十人有 9 人提速，补充组有 9 次提速。六图入口按需导入模块，复用已解码的 FA 模板，对独立图像并行压缩。耗时下降主要来自计算之外的步骤。

标准组取[标准十人](../../../validation/standard/README.md)每人一次扫描。[ON-Harmony 2.0.1](https://doi.org/10.18112/openneuro.ds004712.v2.0.1) 补充组中，10 次缺少第二个扩散壳，1 次反向采集几何不匹配。11 次来自不同的人，无法在该子集内估计同人跨扫描仪 ICC。原始多壳流程另列。

### 早期 1 mm 与 2 mm 对照

对十例真实数据，向 FNIT 和 FSL 提供逐例相同的六张原生 DTI 标量图。原软件为 FSL 6.0.7.4，每例单 CPU 线程。FNIT 在 NVIDIA H100 PCIe 上逐例运行，设置两个主机线程。验证前检查每例六图与三个模板的 SHA-256 和参考网格。表中汇总个体中位数，含图像读取及保存。所报时间不含 DTI 拟合、逆变换、排队或离线评分。共享节点负载会影响速度。

| 项目 | FNIT | FSL |
|---|---:|---:|
| 预处理、FA 配准、1 mm 六图与骨架 | 21.49 s | 见下方分项 |
| 预处理与 FLIRT | 计入上项 | 1.63 s、22.16 s |
| 三级 FNIRT | 计入首项 | 75.98 s、553.29 s、285.76 s |
| 1 mm 六图与骨架 | 计入首项 | 24.47 s |
| 2 mm 原生六图直接采样 | 0.50 s | 34.38 s |
| 端到端 | **21.97 s** | **995.11 s** |

FNIT 的内部计时显示，从开始预处理 FA到生成 1 mm 各图的中位耗时为 18.32 秒，未包含写盘。其余步骤未单独同步，不拆分计时。逐例用 FSL 时间除以 FNIT 时间，速度比中位数为 **43.4 倍**。十例中 PyTorch 最高显存分配量为 6.86 GB。预处理 FA 和配准权重十例均逐体素相同。骨架 Dice 中位数 0.999368，最低 0.998857。不同阶段的中位数不能直接相加。

每格为 Pearson r / MAE。1 mm 和 2 mm 均采用固定 FA 模板非零区域，分别为 1489274 和 186149 个体素。骨架使用 FSL 的有效骨架，体素数中位数 134307。每种支持域内保留任一端的零值。FA、MO 无量纲，其余指标单位为 mm²/s。

| 参数 | 1 mm 模板 | 1 mm 骨架 | 2 mm 体素图 |
|---|---:|---:|---:|
| FA | 0.99707 / 0.004993 | 0.99733 / 0.005277 | 0.99670 / 0.005134 |
| MD | 0.99700 / 1.687e-5 | 0.98664 / 8.785e-6 | 0.99701 / 1.683e-5 |
| MO | 0.98804 / 0.030497 | 0.99178 / 0.025095 | 0.98814 / 0.030370 |
| L1 | 0.99656 / 1.819e-5 | 0.98502 / 1.020e-5 | 0.99657 / 1.814e-5 |
| L2 | 0.99705 / 1.734e-5 | 0.98924 / 9.485e-6 | 0.99706 / 1.730e-5 |
| L3 | 0.99732 / 1.689e-5 | 0.99213 / 9.300e-6 | 0.99733 / 1.687e-5 |

### 边界检查和误差脑图

固定使用原版 ROI 的 FSL 结果，分别比较清空双端与保留有效末端的 FNIT 实现。8 例的六图 2 mm 输出逐体素相同。其余 2 例各有 2 和 56 个末端 FA 体素发生改变。前一例 FA MAE 由 0.004616 降至 0.004514，后一例由 0.004546 升至 0.007052。两例 FA 的相关系数均略降。修订使掩膜与原软件逐体素一致，未使所有个体的最终配准误差下降。非线性配准对边界和数值优化路径敏感。

[误差脑图脚本](../../../validation/tbss_dti/figure.py) 使用本地验证结果绘制横断面图。十例复测已生成该图，图像保留在受控环境中。运行以下命令可在获准使用的输出目录重绘。

```bash
python validation/tbss_dti/figure.py --root "$output_directory" \
  --out "$output_directory/accuracy/mean_absolute_error.png"
```

图中从上至下为 FA、MD、MO，三列为 MNI z 坐标 −8、10、28 mm。颜色反映同一体素上十例绝对误差的平均值。每行统一色标，MD 按 10⁻³ mm²/s 表示。这里只报告图像处理复现度。

## 更新记录

独立调用六图入口时，只加载配准和重采样所需的模块。计算有效掩膜时复用配准已经读入的 float32 模板。保存不同图像时最多使用 4 个压缩线程，PyTorch 设为单线程或图像共用头信息时仍按顺序写入。所有文件写完后才写质控报告。上述调整保留配准参数、骨架阈值、输出数据类型和文件结构。

| 版本 | 变更及实测范围 |
|---|---|
| 初始九图实现 | 原接口要求六张 DTI 图和三张额外模型图，不能直接运行本次六图输入。 |
| CUDA 六图首轮 | 增加独立六图入口、CUDA 掩膜和可选 2 mm 输出，原双端清边定义的十例三级对照，FNIT 22.70 秒、FSL 998.63 秒，骨架 Dice 0.999247。 |
| Oxford 边界修订 | 按原始 ROI 保留有效末端体素，同输入重测十例，FNIT 21.97 秒、FSL 995.11 秒，骨架 Dice 0.999368。两次边界定义不同，速度与精度的小幅波动不能归因于某一项改动。 |

## 原实现与论文

[Oxford BIP 1.9.2 的扩散配准代码](https://git.fmrib.ox.ac.uk/fsl/bip/-/blob/1.9.2/bip/pipelines/dMRI_diff/diff_tbss.py) 给出掩膜、三级配准和模板骨架的调用顺序。[FSL TBSS 手册](https://fsl.fmrib.ox.ac.uk/fsl/docs/diffusion/tbss.html) 介绍群体统计的完整流程。算法背景见 [Smith 等，NeuroImage，2006](https://pubmed.ncbi.nlm.nih.gov/16624579/)。

