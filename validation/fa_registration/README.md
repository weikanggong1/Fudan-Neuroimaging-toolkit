# 原生 FA 配准到 FMRIB58

新增 [fa_registration.py](../../src/fnit/dmri_pipeline/fa_registration.py)，为使用 FSL `FA_2_FMRIB58_1mm.cnf` 的队列提供独立的 CUDA 配准入口。保留原有 `FNIT_dMRIPipeline` 的 TBSS 三级配准和默认参数。不同流程采用不同目标函数和形变自由度，跨方案的差异需单独验证。

```mermaid
flowchart LR
 A[原空间 FA] --> B[截断 腐蚀 去边界]
 B --> C[按配置构建输入权重]
 C --> D[FLIRT 12 自由度]
 D --> E[FNIRT 非线性配准]
 E --> F[保存系数和非线性 Jacobian]
 F --> G[同网格标量图复用一次采样计划]
```

## Python

```python
from pathlib import Path
from fnit.dmri_pipeline.fa_registration import fit
from fnit.applywarp import TorchApplyWarp

native_fa = Path("native/FA.nii.gz")
atlas_fa = Path("templates/FMRIB58_FA_1mm.nii.gz")
output_directory = Path("fa_alignment")
# 从 FA 估计变换，参考图是 1 mm FMRIB58
report = fit(native_fa, atlas_fa, output_directory, profile="fmrib58", device="cuda:0")
# 在 2 mm 模板上计算采样坐标，场系数中已经保存仿射矩阵
sampler = TorchApplyWarp(device="cuda:0").prepare(
    native_fa, Path("templates/MNI152_T1_2mm.nii.gz"),
    warp=output_directory / "dti_FA_to_MNI_warp.nii.gz",
    interpolation="trilinear", warp_convention="relative")
sampler.apply(native_fa, output_dtype="float").save(output_directory / "FA_MNI.nii.gz")
print(report["steps"])
```

| 参数 | 格式与作用 |
|---|---|
| `fa` | 原空间三维 FA 文件路径或 nibabel 影像。图像须有限、背景为 0，已完成扩散张量拟合 |
| `reference` | 182×218×182 的 1 mm FMRIB58 FA 模板。请使用来源已核对的原版模板 |
| `out` | 独立输出目录。已有同名结果时拒绝重写 |
| `profile` | 独立入口默认 fmrib58，4 层下采样 8、4、2、2，输入与参照平滑 12、6、2、2 mm，正则权重 300、75、30、30，四轮各最多 5 次迭代。bip 复用原生 TBSSFNIRTConfig 的 3 个阶段及其权重 |
| `device` | Python 端 CUDA 设备，默认 cuda:0。命令行可用 CUDA_VISIBLE_DEVICES 选择物理卡。按 FNIT 环境启用 TF32，非线性求解沿用原精度 |

`estimate` 返回清理后的 FA、输入权重、FNIRT 对象及质控字典。`fit` 保存 `dti_FA_preprocessed.nii.gz` 和 `dti_FA_registration_weight.nii.gz` 两个原空间三维图，另存 `dti_FA_to_MNI_affine.mat`、`dti_FA_to_MNI_warp.nii.gz`、`dti_FA_to_MNI_jacobian.nii.gz` 和 `alignment.json`，分别记录 FSL scaled-mm 的 4×4 矩阵、含仿射的三维样条矢量系数、非线性 Jacobian 及分步秒数、系数尺度和显存。采样其它图时要求同一输入几何。方向向量和张量不应直接按标量图重采样。

## 命令行与对照

```bash
python -m fnit.dmri_pipeline.fa_registration --fa native/FA.nii.gz \
  --reference templates/FMRIB58_FA_1mm.nii.gz --out fa_alignment --profile fmrib58
```

原软件独立参考命令如下。仅外部验证使用 FSL。变量 `native_fa` 是原始 FA，`reference_fa` 是 1 mm 模板，`target_grid` 是 2 mm 输出网格。以下示例在专用目录内运行。

```bash
x=$(fslval "$native_fa" dim1)
y=$(fslval "$native_fa" dim2)
z=$(fslval "$native_fa" dim3)
fslmaths "$native_fa" -min 1 -ero -roi 1 "$((x-2))" 1 "$((y-2))" 1 "$((z-2))" 0 1 fa
fslmaths fa -bin -dilD -dilD mask
flirt -ref "$reference_fa" -in fa -inweight mask -omat FA_to_MNI.mat -dof 12
fnirt --ref="$reference_fa" --in=fa --aff=FA_to_MNI.mat \
  --config="$FSLDIR/etc/flirtsch/FA_2_FMRIB58_1mm.cnf" --cout=FA_to_MNI_warp
applywarp -i "$native_fa" -r "$target_grid" -w FA_to_MNI_warp --rel --interp=trilinear -o FA_MNI
```

## 2026-12-17 实测

固定 [FNIT 基线](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/tree/f01b9a020a67250ae44ce44bba020b24f823a582) 和 [标准集](../standard/README.md) 的 OpenNeuro ds000114 同一访视 10 人。两套参数与外部参考使用相同的 FNIT 张量图、模板及方向。原软件采用 FSL 6.0.7.4 的四级配置。下面是参考 FA 大于 0 的固定体素上逐例计算的 Pearson r 与 MAE 的中位数。

| 图像 | bip r | fmrib58 r | bip MAE | fmrib58 MAE |
|---|---:|---:|---:|---:|
| FA | 0.95071 | 0.99157 | 0.02899 | 0.00722 |
| MD | 0.91270 | 0.98924 | 1.189e−4 | 3.098e−5 |
| MO | 0.82433 | 0.97714 | 0.14489 | 0.03816 |
| L1 | 0.90426 | 0.98719 | 1.305e−4 | 3.412e−5 |
| L2 | 0.91421 | 0.98941 | 1.211e−4 | 3.141e−5 |
| L3 | 0.92354 | 0.99090 | 1.138e−4 | 2.906e−5 |

| 中位秒数 | bip | fmrib58 | FSL CPU |
|---|---:|---:|---:|
| 输入预处理 | 0.082 | 0.086 | 1.18 |
| FLIRT | 2.92 | 3.12 | 24.46 |
| FNIRT | 4.28 | 1.78 | 71.88 |
| 六张图的采样 | 0.165 | 0.042 | 33.87 |
| 配准和六图写出总计 | 9.83 | 6.97 | 130.75 |

配对顺序按样本交替，H100 PCIe 共享负载，进程可见的峰值分配约 5.6 GB。10 人中 9 人总时间缩短。FNIT 的采样单项包括建计划和内存计算，FSL 子进程同时读写文件。总时间包含配准和六张 2 mm 图的输入输出，不含上游 DTIFIT、TBSS 骨架统计、神经纤维追踪或进程初始化。各阶段中位数不能直接相加。首轮工作区实测为 15.20 与 9.89 秒，干净源码复测结果列于表中。60 对图像全部提高相关性并降低 MAE。该结论限定在匹配四级参考的任务，不能据此判断两种形变方案的解剖优劣。

```bash
python validation/fa_registration/verify_fa.py --inputs "$standard_runs" \
  --target "$reference_fa" --grid "$target_grid" --out "$new_results"
python validation/fa_registration/score.py --reference "$external_results" \
  --candidate "$new_results" --csv accuracy.csv
```

`--inputs` 指向含 batch1 到 batch5 的标准测试根，各自使用 FNIT_dtifit 第一次完整输出和 record.json。`--target` 为 FA 参考图，`--grid` 为统一输出网格，`--out` 为本次新建目录。评分的 `--reference` 指向每例目录内含 FA、MD、MO、L1、L2、L3 各自 *_MNI.nii.gz 的独立结果，`--candidate` 指向新结果，`--csv` 指定逐例表文件。首次发布保留原有 TBSS 默认路径。

实现依据包括 [FNIRT 用户指南](https://fsl.fmrib.ox.ac.uk/fsl/docs/registration/fnirt/user_guide.html)、[FSL FNIRT](https://git.fmrib.ox.ac.uk/fsl/fnirt)、[BIP 扩散处理入口](https://git.fmrib.ox.ac.uk/fsl/bip/-/blob/1994e1c3bef167b1056a630a0ed188f874eab857/bip/pipelines/dMRI_diff/diff_tbss.py)及 [Smith 等，2006](https://doi.org/10.1016/j.neuroimage.2006.02.024)。模板和数据请按原作者的授权获取。
