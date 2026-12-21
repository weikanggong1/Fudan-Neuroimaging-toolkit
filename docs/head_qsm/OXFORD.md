# 牛津 QSM 与 FNIT 的逐步验证

本次在 Siemens Prisma 和 GE Discovery MR750 单极性 GRE 上，分别运行牛津双回波和三回波重建。**同协议的终点是未归零的原空间 QSM，单位 ppb**。另用两次 Skyra 六回波采集检验符号、CSF 归零、1 mm MNI 投影和分区输出。联影 3 T 和 5 T 保留厂商 QSM。

```mermaid
flowchart LR
  S[Siemens 前两回波] --> A[通道合并与初相位校正]
  A --> L[拉普拉斯解缠和有效 TE 合并]
  G[GE 前三回波] --> B[实虚部校正与相位线性拟合]
  L --> V[相位质量初筛与 V-SHARP]
  B --> V
  V --> M[第二次质量筛选]
  M --> I[iLSQR 及条纹扣除]
  I --> Q[原网格磁化率与有效掩膜]
```

## 数据与运行方式

使用 [Chan、Marques、Spincemaille 和 Wang 的公开示例 v0.2.1](https://doi.org/10.5281/zenodo.7795492)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）。两例均为 3 T、1 mm 等体素，主场沿第 3 轴。主对照统一采用公开 SEPIA 的 `mask_QSM` 作初始支持，排除脑提取的差异。结果衡量软件间一致性，不能据此推断组织真值。

| 输入 | 回波时间 ms | 换算 |
|---|---|---|
| Siemens，176 × 256 × 144 | 5.25、11.08 | 读取 NIfTI 缩放后乘 π/4096，符号 +1。牛津入口还原到其期望的 0–4096 编码。 |
| GE，256 × 256 × 144 | 4.404、9.740、15.076 | 牛津从原始实虚部做频域层移。FNIT 输入在实虚部上隔层反号后取相角，符号 −1。两种校正仅执行其一。 |

牛津组使用[双回波源码](https://git.fmrib.ox.ac.uk/cwang/uk_biobank_qsm_pipeline/-/tree/71cc42533091765a8b0161b2eff2ecc0a1b6473b/QSM_only_scripts_MATLAB)与[三回波源码](https://git.fmrib.ox.ac.uk/falmagro/uk_biobank_pipeline_v_1.5/-/tree/41a97c95cdabbddcd10b3f398e7e48d7764c6209/bb_QSM_pipeline/to_compile)，调用 FSL 6.0.7.4 的 fslmaths、PRELUDE 和 [STI Suite 3.0](https://people.eecs.berkeley.edu/~chunlei.liu/software.html) 的原函数。用完整 MATLAB R2018b 运行。输入适配包括从已核验的元数据提供体素大小、方向和 B₀，以及给已合并的 Siemens 数据显式保留单通道维。另加计时和中间图保存。未运行 UKB 全队列的 DICOM 整理、GDC 或 T1 分区脚本。

```matlab
% 仅在具备相应授权、输入目录和依赖的原软件环境运行
addpath(genpath(sti_suite_directory))
addpath(oxford_two_echo_directory)
UKBiobank_QSM(siemens_directory, 'mask', '5.25', '11.08')
% GE 入口和 Matlab_Scripts 在独立环境加载
addpath(oxford_ge_directory)
addpath(fullfile(oxford_ge_directory,'Matlab_Scripts'))
QSM_GE_3echo(ge_directory, 'mask', '4.404', '9.740', '15.076')
```

原脚本的 `mask` 为 SWI 目录下的掩膜基名，TE 以毫秒字符串传入。双回波使用 `MAG_TE1`、`PHA_TE1` 等目录，三回波用文件名含 REAL、IMAGINARY 和 TE 的文件。原版从 DICOM 读方向，未适配的入口需提供相应 DICOM。输出为 `SWI/QSM/QSM.nii.gz`。[MATLAB Runtime v96](https://www.mathworks.com/products/compiler/matlab-runtime.html) 对应 R2019a，已安装并通过运行库初始化检查。本机只有 R2018b Compiler，另行编译的两个入口用 v95 验证至读取步骤。此处反演成绩均来自完整 MATLAB 和原函数。FNIT 的[调用示例、输入与输出](RECONSTRUCTION.md)均独立运行，无需上述软件。

## 端到端结果

下表比较原生输出，另统一中心频率重算误差。牛津使用标称 3 T。FNIT 优先使用头文件中的 123.261、127.771 MHz。统一时只将牛津结果乘以 `3 × 42.57747892 / ImagingFrequency`，保持默认文件不变。相关性对正的常量缩放不敏感。全表均未用线性回归拟合图像尺度，也未扣 CSF。

| 扫描 | 最终共同体素 | 掩膜异或 | Pearson r | 默认 MAE，ppb | 同频 MAE，ppb | 同频绝对误差 P95 / 最大值，ppb |
|---|---:|---:|---:|---:|---:|---:|
| Siemens 双回波 | 1,445,104 | 0 | 0.99999981 | 0.82025 | 0.01412 | 0.040 / 2.34 |
| GE 三回波 | 1,407,432 | 0 | 0.99568096 | 0.45701 | 0.45666 | 1.284 / 1,469.00 |

![同频标尺的牛津与 FNIT 重建及误差图](oxford.png)

图由上述公开数据重新计算并绘制，展示共同掩膜面积最大的轴位。右栏为绝对误差，采用平方根色阶，超过 2 ppb 的值截色。统计包含全部共同体素和极端值。

**新旧版本用相同体素复核。** 在旧版、新版、牛津三方交集上，Siemens 的 1,440,926 个体素中，v15 → v16 的 r 从 0.966857 提高到 0.99999982，同频 MAE 从 5.518 降至 0.014 ppb。GE 的 1,396,469 个体素中，r 从 0.735722 提高到 0.997006，同频 MAE 从 16.869 降至 0.443 ppb。本文中的 v15 对应 [9de28c6](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/commit/9de28c6a2c494fd9ac97ef63062c30501740e87b)。

### 误差从哪一步开始

| 对照 | Siemens | GE |
|---|---|---|
| 相位读取和合并 | 共轭积相位差解缠对 PRELUDE 的 r 为 0.998511，两幅合并相位的圆周 MAE 约 0.000027 rad | 实虚部隔层校正与频域层移采用相同轴，使用同一相位符号 |
| 用牛津的相位重算质量图 | 两幅 MAE 为 1.24 和 1.44 × 10⁻⁷ | 三幅 MAE 为 1.56–1.63 × 10⁻⁷ |
| 双回波拉普拉斯解缠，输入相同 | MAE 9.38 × 10⁻⁹ 和 1.67 × 10⁻⁸ rad | 此分支使用三回波斜率 |
| 初筛掩膜 | 1,580,818，逐体素相同 | 1,540,321，逐体素相同 |
| 总场，前端分别运行 | r > 0.999999，MAE 0.00375 ppb | 共同有信号的 1,540,220 个体素去整圈常量后 r 0.999939，MAE 0.00766 ppb |
| 同一总场、同一掩膜的 V-SHARP | 1,445,194 个体素，MAE 0.0000145 ppb | 1,407,565 个体素，MAE 0.000235 ppb |
| 各自前端至局部场，最终共同掩膜 | r 0.99999994，MAE 0.00303 ppb | r 0.997128，MAE 0.00873 ppb |
| 同一局部场、同一掩膜的 iLSQR | r > 0.99999999，MAE 0.000561 ppb | r > 0.99999999，MAE 0.000599 ppb |

iLSQR 独立测试向 FNIT 输入按标称 3 T、42.576 MHz/T 换算的局部场。两组 V-SHARP 有效掩膜均逐点相同。详见[反演函数验证](DIPOLE.md)。GE 的两种解缠在首末回波间相差两个全局周期，默认总场均值差约 −1,466.73 ppb。只在表中明确标注的总场对照扣除此常量。V-SHARP 自动去掉空间常量。局部分支检查将最终区域内的整圈差异从 12 个体素减至 2 个。两处残差均为一个首末回波周期，约 93.7 Hz，传播到反演图后局部误差很大。应同时检查局部差异图和分位数。

### 更宽的输入掩膜与 GE 实虚部验证

把初始支持换成公开示例的脑掩膜。Siemens 共 1,519,441 个输出体素重叠，两组掩膜相差 15 个体素，r 为 0.999982，同频 MAE 为 0.0617 ppb。GE 在这一较大范围有 1,907 个首回波体素在单独导出的幅度图中为零，但同次实部和虚部仍有非零信号。FNIT 为避免在无首回波信号的位置估计相位，初筛时排除了这些位置，最终两组掩膜相差 2,074 个体素。两侧改用同源实虚部之后，**GE 的 1,485,569 个最终体素完全一致**。在主对照的较小掩膜中，同源幅相与原先的比较结果相同，相关性取六位小数均为 0.995681。

准备 GE 数据时，如果实虚部和独立重建的幅度都有，应优先以同一组复数数据生成成对输入。以下只适用于已核实需要在第 3 轴纠正隔层极性的偶数层数据。每个回波单独操作，NIfTI 写回时保留原仿射并同步更新相位 JSON 的单位和符号来源。

```python
import nibabel as nib
import numpy as np
import torch

real_image = nib.load(real_file)
imaginary_image = nib.load(imaginary_file)
assert real_image.shape == imaginary_image.shape
assert np.allclose(real_image.affine, imaginary_image.affine, atol=1.e-4)
real_part = torch.as_tensor(real_image.get_fdata(dtype=np.float32), device="cuda")
imaginary_part = torch.as_tensor(imaginary_image.get_fdata(dtype=np.float32), device="cuda")
signal = torch.complex(real_part, imaginary_part)
assert signal.ndim == 3 and signal.shape[2] % 2 == 0
signal[:, :, 1::2] *= -1  # 仅限上述已核实的 GE 导出方式
for path, volume in [(magnitude_file, signal.abs()), (phase_file, signal.angle())]:
    nib.save(nib.Nifti1Image(volume.cpu().numpy(), real_image.affine), path)
```

## 运行时间

单位为秒。原版采用共享 CPU、MATLAB 最多 6 线程和独立 PRELUDE 进程。FNIT 使用共享 H100 PCIe，开启 TF32，反演体数据为 float32。旧新版按交替顺序预热后各跑 3 次，取各列中位数，CUDA 在步骤边界同步。FNIT 端到端包括成对 BIDS 读取、摘要、写图和 QC。原版从准备好的 SWI 目录开始，包括 NIfTI 读写和中间检查点。两者均不计安装、外部数据准备和进程启动。独立中位数不能直接相加，机器负载与 I/O 边界不同。

| 协议与程序 | 初始相位至初筛及总场 | V-SHARP 与二次筛选 | iLSQR | 端到端 |
|---|---:|---:|---:|---:|
| Siemens 牛津 | 74.46 | 8.26 | 441.39 | 534.75 |
| Siemens FNIT v15 | 0.085 | 0.011 | 2.336 | 5.65 |
| Siemens FNIT v16 | 0.143 | 0.026 | 2.834 | 5.34 |
| GE 牛津 | 219.76 | 8.96 | 446.64 | 690.26 |
| GE FNIT v15 | 0.216 | 0.031 | 2.695 | 6.18 |
| GE FNIT v16 | 0.189 | 0.077 | 3.636 | 7.01 |

原版 Siemens 读入与构建共轭积 14.78 秒，掩膜及 PRELUDE 36.12 秒，初相估计、平滑与合并 7.47 秒，质量图 3.57 秒，两次 MRPhaseUnwrap 和合并 12.52 秒。GE 读取与复数校正 38.81 秒，三个 PRELUDE 及掩膜 154.60 秒。GE 首次保存检查点时因 MATLAB 变量名与函数名相同中断，复用了已完成的三份解缠图。从读取这些图到写出 QSM 为 496.85 秒。表中 GE 总时间为三段成功耗时之和，排除失败尝试和等待时间。

FNIT v16 在两种协议上的重建显存峰值均低于 2.3 GB。Siemens 的端到端时间略降，GE 略增。单独将逐层 8 连通与三维 26 连通的掩膜处理改为 PyTorch 整数标签和路径压缩，四张真实掩膜的结果与原先 CPU 实现逐体素一致。预热后每张中位数从 0.63–0.99 秒降至 0.013–0.019 秒。

## 为什么过去只有约 0.8

旧版约 0.8 是与公开 FANSI 或 MEDI 图的跨方法相关性。公开参考使用全部回波和各自的场估计、去背景与正则化。对齐到牛津的双回波或三回波后，**牛津原版本身**对全回波 FANSI 的 r 分别为 0.77183 和 0.71248，FNIT 分别为 0.77183 和 0.71273。比较区域取两种重建、FANSI 覆盖及 MEDI 非零区的交集，共 1,225,493 和 1,196,845 个体素。

恢复全部回波后，使用公开的初始脑掩膜，在旧版、新版、FANSI 覆盖和 MEDI 非零区的共同体素上计算。下表的 r 全部使用相同分母。

| 扫描 | 体素 | 局部场 r，v15 → v16 | FANSI r，v15 → v16 | MEDI r，v15 → v16 | FANSI 对 MEDI |
|---|---:|---:|---:|---:|---:|
| Siemens 五回波 | 1,206,798 | 0.9341 → 0.9884 | 0.8039 → 0.8389 | 0.7967 → 0.8317 | 0.8418 |
| GE 六回波 | 1,171,648 | 0.9146 → 0.9911 | 0.7996 → 0.8612 | 0.7928 → 0.8511 | 0.8815 |

固定旧版支持区、V-SHARP 和反演，只换成数据集的 ROMEO 总场，FANSI 的 r 即从 0.8036、0.7995 升到 0.8422、0.8633。再换成参考局部场为 0.8432、0.8656。说明旧版总场估计有可修复的误差。原来只在低相干位置修复整圈跳变，局部平滑但跨回波错圈的区域会漏过。新版在所有回波按共同斜率决定圈数。不同算法和回波数的差异仍然存在。

## Skyra 相位方向

两次独立的 3 T Skyra E11 单极性六回波访视，TE 为 5.75、10.80、15.84、20.89、25.95、31.00 ms。核对 DICOM、NIfTI 的斜率和截距后，只对缩放后数值乘一次 π/4096。两例审计视图均显式给出 `QSMPhaseSign=+1`，原始 BIDS 没有方向标签。以下核验支持这两例的选择，不能推广为 Siemens 默认值。没有体模绝对标定，`PhysicalPolarityConfirmed` 仍保留 false。

| 检验 | Skyra A | Skyra B |
|---|---:|---:|
| 原始相邻回波相位差对独立 GRE 场图，扣二阶匀场后 r | +0.8812 | +0.7357 |
| 反向 EPI 场对原始相邻回波频率 r | +0.4648 | +0.5411 |
| 幅度 R2* 正磁化率代理的偶极场对邻近实测场 r | +0.4632 | +0.2296 |
| 旧新版共同场图比较体素 | 89,936 | 66,335 |
| 总场对独立 GRE，扣二阶匀场后 r，v15 → v16 | 0.8045 → 0.9377 | 0.8705 → 0.9621 |
| v16 正向 / 翻号 MAE，Hz | 1.914 / 8.765 | 1.940 / 12.140 |
| 20 mm 空间分块交叉验证，正向 / 翻号 MAE，Hz | 1.914 / 8.773 | 1.942 / 12.158 |

二阶匀场只用训练区拟合，在留出区计算误差。仅去一次项时，A 的 r 从 0.7128 升至 0.7228，B 从 0.8445 降至 0.7739。不同采集之间的匀场及 EPI 畸变限制了跨序列的绝对精度解释。

两例原空间共同高相干区分别为 2,838,061 和 2,098,929 个体素。旧版至少一个回波与短间隔预测相差整圈的比例为 43.13% 和 39.61%，集中在脑下部。只改变整圈选择，保留旧版权重，总场与新版的平均绝对差即从 11.509、8.621 降至 0.115、0.135 Hz。新版对相邻复相位差的圆周频率 MAE 为 0.472、0.598 Hz，仍有 201、196 个体素超过 10 Hz。

两例重新运行了幅相重建、配准、分区、CSF 归零、1 mm MNI 映射、CSV 导出和 QC。复用已有 T1 处理结果，以上分支分别耗时 84.21 和 85.12 秒，各保留 16 项磁化率。两版在 MNI 共同区的相关性为 0.573、0.653，16 项区域值的平均绝对变化为 14.46、7.09 ppb。这些数值是版本变化量。差异在原空间已存在，建议重提旧版非联影幅相重建得到的 QSM 和下游区域指标，避免两版混用。

## 版本与来源

- v16 修复通道和回波权重、解缠分支、相位质量筛选、两阶段掩膜以及 [iLSQR](DIPOLE.md)，核对两例 Skyra 极性。
- v15 接入非联影幅相重建。历史输入、分母、运行时间和差异见[上一版记录](RECONSTRUCTION.md#v15-真实数据验证)。
- [Wang 等，2022，UK Biobank QSM](https://doi.org/10.1038/s41593-022-01074-w)、[Li 等，2015，条纹估计与扣除](https://pmc.ncbi.nlm.nih.gov/articles/PMC4406048/)、[FSL PRELUDE](https://fsl.fmrib.ox.ac.uk/fsl/docs/registration/fugue.html)、[SEPIA 示例](https://sepia-documentation.readthedocs.io/en/latest/tutorial/SEPIA101/index.html)。
