# V-SHARP 背景场去除与 iLSQR 偶极反演

这两个 PyTorch 函数处理尚未反演的相对场，输出未扣除脑脊液参考值的磁化率图。已重建的厂商 QSM 直接进入 [HEAD 后处理](../head_fnit/QSM_VALIDATION.md)，无需再次反演。多回波幅相的选择、解缠、符号和合并见[幅相重建流程](RECONSTRUCTION.md)。

## 输入及输出

| 名称 | 含义 |
|---|---|
| `total_ppb` | 三维 `torch.float32` 张量，已完成解缠、基线相位校正和回波合并的相对总场，单位 ppb。输入必须有限。此时仍包含背景场。 |
| `local_ppb` | 同一网格、类型和单位的局部场。使用 `FFT(local_ppb) = D × FFT(chi_ppb)` 的符号约定，方向相反的采集须在输入前转换。保留完整 V-SHARP 有效区内的局部场。后续质量掩膜只限制方程拟合与最终输出，不提前清零掩膜外的局部场。 |
| `mask` | 与场在同一设备、同一网格上的三维 `torch.bool` 张量。V-SHARP 接收可靠脑区，iLSQR 接收经 V-SHARP 和相位质量筛选后的有效区。 |
| `voxel_mm` | 按数组三个轴的顺序填写体素边长，均需为有限正数。 |
| `b0_direction` | 主磁场沿三个图像轴的方向余弦，输入非零向量后在函数内归一化。斜位采集需将扫描仪方向投到图像轴。 |
| `max_radius_mm` | V-SHARP 的最大球半径，默认 12 mm，接受 2 至 64 的整数，逐次递减 1 mm 到 2 mm。 |
| `pad_mm` | iLSQR 在掩膜外沿每个轴的每一侧补零的目标厚度，默认 64 mm，可设非负数。网格边长再向上扩到下一个 16 的倍数。 |
| `max_iter` | 两次 LSQR 各自的最大迭代数，正整数，默认 100。 |
| `tol`、`streak_tol` | 初始反演和条纹估计的停止容差，默认 0.01 和 0.001，均在 0 与 1 之间。 |
| `threshold` | 第二步估计条纹使用的频带满足 `abs(D) < threshold`，不含直流项。默认 0.1，可取大于 0 且小于 1/3 的数。 |

`vsharp` 返回原网格局部场、有效掩膜和字典。字典的 `counts_1mm` 按 `radii_mm` 的顺序记录每个半径在工作网格覆盖的体素数。`valid_voxels` 记录映射回原网格后的有效数。没有完整球体时会报错。

`ilsqr` 返回原网格的磁化率和字典。输出图用 ppb 表示，掩膜外置零，需把掩膜与图一起保存。字典记录实际网格、方向、参数、条纹估计的均方根值和两次迭代详情。`initial` 与 `streaking` 各自记录迭代次数、相对残差、正规方程残差和停止原因。`iteration_limit` 表示到达上限，不能解释为已收敛。零右端项、非有限输入、空掩膜或不匹配的形状会报错。

## Python 调用

示例从已经换算为相对场的 NIfTI 开始。假定扫描仪主磁场沿 RAS 的上下轴，仿射不含剪切。输入为其他方向时，应使用已核实的方向代替示例向量。

```python
from pathlib import Path
import json
import nibabel as nib
import numpy as np
import torch
from fnit.head_qsm.dipole import vsharp, ilsqr

def invert_field(field_file, mask_file, output_dir):
    field_image = nib.load(field_file)            # 相对总场，ppb
    mask_image = nib.load(mask_file)              # 相位可靠的脑区
    if field_image.shape != mask_image.shape or not np.allclose(
        field_image.affine, mask_image.affine, atol=1e-4
    ):
        raise ValueError("场与掩膜必须在同一网格")
    voxel_mm = tuple(float(x) for x in field_image.header.get_zooms()[:3])
    axes = field_image.affine[:3, :3] / np.asarray(voxel_mm)[None, :]
    if not np.allclose(axes.T @ axes, np.eye(3), atol=1e-4):
        raise ValueError("请先检查方向和剪切")
    direction = axes.T @ np.array([0., 0., 1.])  # 从 RAS 转成图像轴分量
    device = torch.device("cuda:0")
    total = torch.as_tensor(field_image.get_fdata(dtype=np.float32), device=device)
    brain = torch.as_tensor(mask_image.get_fdata() > 0.5, device=device)
    local, valid, background_qc = vsharp(
        total, brain, voxel_mm, max_radius_mm=12
    )
    # 若另有按回波计算的可靠性掩膜，在这里与 valid 取交集。
    susceptibility, inverse_qc = ilsqr(
        local, valid, voxel_mm, direction,
        pad_mm=64, max_iter=100, tol=0.01, streak_tol=0.001, threshold=0.1
    )
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    for stem, image in [("local_ppb", local), ("valid_mask", valid.byte()),
                       ("QSM_ppb", susceptibility)]:
        nib.save(nib.Nifti1Image(image.cpu().numpy(), field_image.affine),
                 folder / (stem + ".nii.gz"))
    report = {"VSHARP": background_qc, "iLSQR": inverse_qc}
    (folder / "QSM_ppb.json").write_text(
        json.dumps({"Units": "ppb", "Reference": "unreferenced", **report},
                   allow_nan=False, indent=2), encoding="utf-8"
    )
```

## 命令行与原软件对照

把示例保存为 `invert_field.py` 后可运行下列命令。两个函数属于中间算子，完整命令见[幅相重建流程](RECONSTRUCTION.md)。

```bash
python -c 'from invert_field import invert_field; invert_field("field_ppb.nii.gz", "mask.nii.gz", "qsm")'
```

[Oxford 双回波处理脚本](https://git.fmrib.ox.ac.uk/falmagro/uk_biobank_pipeline_v_1.5/-/blob/41a97c95cdabbddcd10b3f398e7e48d7764c6209/bb_QSM_pipeline/bb_QSM_main)在独立的原软件环境中使用下列入口。`subject_dir` 必须是该流程要求的完整被试目录，`-ne 2` 选择双回波，`-GDC 0` 关闭后续梯度非线性校正。脚本对已有配准和变形文件有额外要求。此命令不能用于上面的单幅场图，FNIT 不调用原软件。

```bash
"${BB_BIN_DIR}/bb_QSM_pipeline/bb_QSM_main" -subjdir "$subject_dir" -ne 2 -GDC 0
```

## 算法与核验范围

1. **球均值背景场。** 先按掩膜裁剪，再在 1 mm 等体素网格上从最大半径向内递减。每个位置选择能完全放入可靠区的最大球。计算平均值时不含中心，离散半径向外补 1/6 个网格。只把估计的平滑背景映射回原网格，再从原场扣除。对厚层图像，插值时以有效覆盖率归一化，减小掩膜外零值引起的稀释。该实现不额外做频域反卷积。
2. **初始反演。** 频率按各轴实际体素尺寸构造。偶极核为 `D(k) = 1/3 − (b·k)² / |k|²`，直流设为零。对局部场计算拉普拉斯权重时，单独使用直流项 10⁶，然后对绝对值取脑内第 60 和 99.9 百分位，区间内权重从 1 降到 0.2。第一次 LSQR 求解 Li 等式（6）的加权方程。
3. **边界估计。** 依据 Li 等式（8）至（14），将图像中心作为原点，用偶极核的符号和两轮锥面邻域平滑估计 FastQSM 图。球核按去掉中心的 146 个点归一化，再由闭运算补回中心。分位数按完整频谱的最接近的序号（从 1 起计）计算。以阈值为 1/8 的截断除法图拟合过原点的比例系数。该图只用于确定梯度权重。三个方向的前向差分合并后取绝对值的第 50 和 70 百分位，区间内权重从 1 降到 0。
4. **条纹扣除。** 第二次 LSQR 最小化加权梯度残差，将待估计的条纹限制在偶极核接近零的频带内。最终从初始估计中扣除条纹，返回原始网格。

FNIT 用实数 FFT 和 PyTorch 迭代求解器独立实现以上步骤。频率坐标用 float64 构造，拉普拉斯权重的直流偏移和排序同样使用 float64，其余体数据和迭代向量用 float32。为控制显存，工作网格超过 1.5 亿体素会报错。处理这类高分辨率输入前先检查体素单位，若降低补零厚度，需记录参数并重新验证边界误差。

公开方法、STI Suite 与 SEPIA 的参数和离散化存在差异。这里的边界插值、分位数排序、斜位 Nyquist 频率对称化、停止判据及拉普拉斯直流处理都可能改变数值。相同方法名不足以证明逐体素相等。

### v16 与 STI Suite 3.0 原程序的直接比较

[双回波、三回波的端到端结果、计时及误差图](OXFORD.md)使用两例公开实测数据。下表单独对照 iLSQR，用牛津生成的完整局部场和最终掩膜。按标称 3 T 与 42.576 MHz/T 换算，未减 CSF。原版用 MATLAB R2018b 和 STI Suite 3.0，FNIT 在共享 H100 上同步计时。均不含文件读写。此表为独立算子单次计时，流水线多次中位数另列。

| 数据 | 有效体素 | v15 → v16 的 r | v15 → v16 的 MAE，ppb | 原版 / v15 / v16，秒 |
|---|---:|---:|---:|---:|
| Siemens | 1,445,104 | 0.994449 → 0.99999999986 | 1.59222 → 0.000561 | 441.39 / 1.83 / 1.82 |
| GE | 1,407,432 | 0.983297 → 0.99999999993 | 2.37715 → 0.000599 | 446.64 / 4.15 / 2.51 |

第一轮分别为 93 和 92 次，去条纹阶段均达到 100 次上限，正规方程残差约 0.00227 和 0.00239。两例在牛津初筛区上重算 V-SHARP，支持区逐点相同。另将旧版全回波场和掩膜送入 STI，用实际中心频率归一化，iLSQR MAE 分别从 3.123、2.855 ppb 降至 0.00121、0.00117 ppb。该补充对照的 GE V-SHARP 两组掩膜有 9 个体素不同，1,432,980 个共同体素的 MAE 为 0.000039 ppb。

### 独立的 QSM.rs 算法核验

使用同一公开数据集的 Siemens 和 GE 扫描。为单独核对各算子，V-SHARP 的两个实现读取完全相同的总场和初始掩膜，iLSQR 的两个实现读取完全相同的局部场和最终掩膜。两组输入来自上一版的完整回波流程，未使用后续版本新估计的场。外部对照为 [QSMxT 13.3.0](https://github.com/QSMxT/QSMxT/releases/tag/v13.3.0) 中的 [QSM.rs 0.47.0](https://github.com/astewartau/QSM.rs/releases/tag/v0.47.0)，是独立实现。结果只验证与该实现的数值一致性，不能据此判断与 STI Suite 原程序或组织真实磁化率的误差。

下列命令只在外部对照环境运行。场图以 ppm 输入，体素边长取自 NIfTI 头，两例的 B0 均沿第三轴。将 `local_ppm.nii.gz`、`chi_ppm.nii.gz` 分别乘以 1000 再与 FNIT 的 ppb 图比较。为隔离反演误差，反演命令读取预先固定的 `same_local_ppm.nii.gz` 和 `same_mask.nii.gz`。

```bash
export RAYON_NUM_THREADS=8
qsmxt bgremove vsharp total_ppm.nii.gz --mask initial_mask.nii.gz \
  --output local_ppm.nii.gz --output-mask vsharp_mask.nii.gz \
  --vsharp-max-radius 12 --vsharp-min-radius 2 --vsharp-radius-step 1 \
  --vsharp-deconvolve false
qsmxt invert ilsqr same_local_ppm.nii.gz --mask same_mask.nii.gz \
  --output chi_ppm.nii.gz --b0-direction 0 0 1 --ilsqr-pad-mm 64 \
  --ilsqr-max-iter 100 --ilsqr-tol 0.001 --ilsqr-precision single
```

表中 MAE 为直接取绝对差的平均值，不去均值。NRMSE 为差值的二范数除以对照图的二范数。V-SHARP 在双方有效区交集内比较。iLSQR 在传入的同一掩膜内比较。

| 算子 | 扫描 | 体素数 | 旧版 → 本版 MAE（ppb） | 旧版 → 本版 r | 本版 FNIT / 外部对照（秒） |
|---|---|---:|---:|---:|---:|
| V-SHARP | Siemens | 1,459,736 | 0.000025 → 0.000025 | 均 >0.99999999 | 0.033 / 4.217 |
| V-SHARP | GE | 1,432,986 | 0.000028 → 0.000028 | 均 >0.99999999 | 0.010 / 4.596 |
| iLSQR | Siemens | 1,413,898 | 3.12266 → 0.000205 | 0.957574 → >0.99999999 | 2.271 / 84.591 |
| iLSQR | GE | 1,376,701 | 2.85449 → 0.000179 | 0.960582 → >0.99999999 | 2.001 / 88.304 |

FNIT 在共享 H100 PCIe 上交替运行两版，预热后取 3 次 CUDA 同步计算时间的中位数，不含读写。旧版 iLSQR 分别为 2.534 和 1.611 秒。外部对照为 8 线程 CPU 单次命令计时，含进程启动和 NIfTI 读写。计时范围不同，不能直接计算加速比。两例 iLSQR 的 NRMSE 分别从 28.90% 和 27.88% 降至 0.00271% 和 0.00248%。Siemens 的 V-SHARP 掩膜完全相同。GE 有 3 个位于原掩膜空洞内的中心点被对照纳入，FNIT 的有效区始终限制在原掩膜内。

本版修复了反演前过早清零局部场、拉普拉斯权重直流项、FastQSM 窗口原点、球核归一化、分位数秩和截断除法比例拟合。首次 LSQR 在第 97 和 99 次迭代满足停止条件。第二次均达到 100 次上限，正规方程残差为 0.00240 和 0.00245，仍高于 0.001。以修复后版本为基准，若单独恢复过早清零，两例 MAE 分别回升至 2.832 和 2.621 ppb。单独恢复旧版窗口原点则升至 1.024 和 0.954 ppb。去掉拉普拉斯权重直流项时升至 0.898 和 0.860 ppb。这些影响相互作用，不能直接相加。

对同一局部场只更新反演步骤，在下表相同的三方交集上，Siemens 对 FANSI / MEDI 的相关性为 0.800 / 0.792，GE 为 0.799 / 0.790。两份公开参考图本身使用不同的反演方法，彼此的相关性分别为 0.842 和 0.882。修正 iLSQR 的数值实现后，与其他反演方法的相关性仍可在 0.8 左右。

### 初版验证


首次加入这两个算子时，单元测试覆盖了完整球体、谐波背景、厚层与掩膜空洞、算子伴随性、矩形最小二乘、符号和比例、错误输入。双次迭代通过返回的两组停止记录分别检查。最新真实幅相数据的输入、全流程耗时、参考算法与质控见[同版重建记录](RECONSTRUCTION.md)。比较其他反演方法时，相关性衡量方法间的一致程度，不能代替相同输入下的原版 iLSQR 验证。

下表为首次接入时的单次 GPU 分步记录，使用[Chan、Marques、Spincemaille 和 Wang 提供的双厂商实测扫描](https://doi.org/10.5281/zenodo.7795492)（v0.2.1，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，重新整理为幅相对并重建）的全部单极性回波。共同覆盖为 FNIT、FANSI 和 MEDI 掩膜交集。局部场对照采用数据集提供的 SEPIA 结果。计时排除文件读写及前面的相位处理，受同时段设备负载影响。

| 扫描 | 共同体素数 | 局部场 r | χ 对 FANSI / MEDI 的 r | V-SHARP / iLSQR 用时 | 初始 / 条纹迭代次数 |
|---|---:|---:|---:|---:|---:|
| Siemens 5 回波 | 1,206,885 | 0.934 | 0.804 / 0.796 | 0.107 / 2.963 秒 | 98 / 100 |
| GE 6 回波 | 1,171,727 | 0.915 | 0.800 / 0.793 | 0.012 / 6.688 秒 | 99 / 100 |

两例的条纹估计均达到 100 次上限，正规方程残差分别约为 0.00239 与 0.00244，高于 0.001。保留这项记录以区分实际停止原因。

## 文献和软件

- [UK Biobank 的 QSM 论文及方法](https://pmc.ncbi.nlm.nih.gov/articles/PMC9174052/)和[牛津处理脚本](https://git.fmrib.ox.ac.uk/cwang/uk_biobank_qsm_pipeline)。
- [Li 等，2015，条纹估计和扣除](https://pmc.ncbi.nlm.nih.gov/articles/PMC4406048/)与[Paige 和 Saunders，1982，LSQR](https://doi.org/10.1145/355984.355989)。
- [V-SHARP 背景场分析](https://pmc.ncbi.nlm.nih.gov/articles/PMC5136354/)、[STI Suite 主页及授权](https://people.eecs.berkeley.edu/~chunlei.liu/software.html)、[公开球核与工作网格参数核查](https://astewartau.github.io/QSM.rs/api/qsm_core/bgremove/vsharp/index.html)、[iLSQR 参数说明](https://astewartau.github.io/QSM.rs/api/qsm_core/inversion/ilsqr/struct.IlsqrParams.html)和[SEPIA 的 V-SHARP 文档](https://sepia-documentation.readthedocs.io/en/latest/method/bfr/VSHARP.html)。

