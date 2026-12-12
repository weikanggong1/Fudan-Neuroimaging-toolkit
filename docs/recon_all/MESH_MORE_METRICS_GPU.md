# GPU 软脑膜分区、曲率和灰白质对比度

## 1. 功能

`run_more_metrics` 读取单例已有表面和 T1，生成双侧 8 个文件。三组计算分别回答软脑膜各区面积和厚度多大、整个半球的曲率如何分布、灰白质信号相差多少。几何、邻域、采样、拟合和统计用 PyTorch CUDA，读写用 nibabel。不会读取参考目录，也不启动 FreeSurfer。

```mermaid
flowchart LR
    A[白质面与软脑膜面] --> B[有序邻域和两跳曲面拟合]
    B --> C[34 区软脑膜统计]
    D[smoothwm 与十张顶点图] --> E[四组曲率积分与折叠指数]
    A --> F[沿白质面法线采样原始 T1]
    F --> G[逐顶点对比度及分区统计]
```

## 2. Python 调用与数据格式

```python
from pathlib import Path
from fnit.recon_all.mesh_more_metrics_gpu import run_more_metrics

subject_directory = Path("/data/subjects/sub-06")  # 已有该被试的表面与分区
cuda_device = "cuda:0"  # 当前进程可见的第一张卡
metrics_report = run_more_metrics(subject_directory, cuda_device)
print(metrics_report["contrast_source"], metrics_report["total_seconds"])
```

- `root` 是被试目录，接受字符串或 Path。若 8 个目标文件中任一已存在会停止，以保留既有结果。
- `device` 是带编号的 CUDA 设备，沿用调用者的 TF32 设置，不启用半精度。
- `mri/orig.mgz` 提供表面坐标与原始影像之间的对应关系。优先采样三维 `mri/rawavg.mgz`。缺失时依次选 `brain.mgz`、`orig.mgz`，这会改变测量口径，报告明确写出所用文件。
- 以下 `H` 表示 lh 或 rh。`surf/H.white`、`H.pial`、`H.smoothwm` 必须共用有序面，顶点坐标是 tkReg RAS 毫米，三角面为三个顶点下标。`H.area`、`H.area.pial` 是白质面和软脑膜面的顶点面积（mm²），`H.thickness` 是皮层厚度（mm）。
- `surf/H.curv`、`H.sulc` 与 `H.smoothwm.{K,H,K1,K2,S,C,BE,FI}.crv` 各含一个同序顶点向量。离散曲率由 [mesh_folding_gpu.py](../../src/fnit/recon_all/mesh_folding_gpu.py) 计算。本步只统计已有纹理。
- `label/H.aparc.annot` 给出 DK 脑区及名称，`label/H.cortex.label` 给出皮层顶点集合。

| 每侧输出 | 内容 |
|---|---|
| `stats/H.aparc.pial.stats` | 每个非空脑区一行，依次为区名、顶点数、软脑膜面积 mm²、双面平均面积与厚度导出的灰质体积 mm³、厚度均值与标准差 mm、平均曲率、Gaussian 曲率、折叠指数、内在曲率指数。表头提供该半球的顶点数、面积和平均厚度，不附全脑体积和 eTIV。 |
| `stats/H.curv.stats` | 全表面十组纹理的均值、总体标准差、极值与位置、边长和面积，按原值、绝对值、正值和负值绝对值积分，并给出 FI、ICIp、ICIn 和 ICIt。面积归约采用 GPU 并行求和。 |
| `surf/H.w-g.pct.mgh` | FP32，形状为 (N,1,1)。白质信号 W 在白质面向内 1 mm 处采集，灰质信号 G 在向外 0.3 倍皮层厚度处采集。结果为 200 × (W − G) / (W + G)，皮层外及分母为零处记零。 |
| `stats/H.w-g.pct.stats` | 各非空分区的顶点数、白质面面积、对比度均值、样本标准差、范围与均值/标准差。标准差为零时信噪比未定义，保留原表的非有限标记。 |

返回字典包含 `outputs` 相对路径、`contrast_source`、`device`、`tf32_matmul`、双侧 `hemispheres` 的顶点与分区数、曲率指数、采样质控和分步秒数，以及 `total_seconds`。采样质控中 `outside_cortex_samples` 计皮层内至少一个采样点落在体数据外的顶点数。

## 3. 命令行

```bash
python -m fnit.recon_all.mesh_more_metrics_gpu \
  --subject-dir /data/subjects/sub-06 --device cuda:0 --report /data/sub-06-more.json
```

`--subject-dir` 必填，对应 root。`--device` 默认 cuda:0。`--report` 可选，指向现有目录下的新 JSON 文件，不指定时只打印报告。

## 4. 原软件独立参考

FreeSurfer 8.2.0 的对照命令如下。在单独的参考目录运行，FNIT 运行时不调用这些程序。

```bash
export SUBJECTS_DIR=/data/reference
recon-all -i /data/sub-06_T1w.nii.gz -sd "$SUBJECTS_DIR" -s sub-06 -all -openmp 4
# 单侧对应阶段，执行前确保参考目录内的输入已齐全
cd "$SUBJECTS_DIR/sub-06/scripts"
mris_anatomical_stats -no-th3 -mgz -cortex ../label/lh.cortex.label \
  -f ../stats/lh.aparc.pial.stats -b -a ../label/lh.aparc.annot sub-06 lh pial
mris_curvature_stats -m --writeCurvatureFiles -G -o ../stats/lh.curv.stats -F smoothwm sub-06 lh curv sulc
pctsurfcon --s sub-06 --lh-only
```

## 5. 真实对照与耗时

用[离线脚本](../../tools/compare_mesh_more_metrics.py)比较两个被试目录。三个参数依次指定候选目录、同源官方目录与输出 JSON。要求双方有同网格、同数值的 rawavg 作为配对依据。

```bash
python tools/compare_mesh_more_metrics.py --candidate /data/subjects/sub-06 \
  --reference /data/reference/sub-06 --output /data/sub-06-comparison.json
```

使用 [OpenNeuro ds000114](https://doi.org/10.18112/openneuro.ds000114.v1.0.2) 两例，参考为 FreeSurfer 8.2.0。先核对 rawavg 网格和每个体素，再按半球与 DK 名称匹配。两例均匹配 68/68 区，两个重建的顶点数不同，仅比较各自分区汇总。两例均从 rawavg 采样，皮层内越界和分母为零的顶点均为 0。

| V6 自产重建与官方的平均绝对误差 | sub-06 | sub-07 |
|---|---:|---:|
| 软脑膜面积 mm² / 各区相对误差均值 | 181.16 / 7.20% | 150.84 / 6.94% |
| 灰质体积 mm³ | 428.43 | 331.44 |
| 厚度 mm | 0.13994 | 0.11238 |
| 灰白质对比度的分区均值，百分点 | 1.53978 | 1.88970 |
| 灰白质对比度的区内标准差，百分点 | 1.48932 | 1.63715 |
| 折叠指数 FI，按左右两个半球 | 30.04 | 489.34 |

sub-07 右半球 FI 为 1122.89，官方为 1935.11。此差距值得单列。把相同的官方网格、分区、T1 和纹理分别交给本模块与原软件时，右半球 FI 为 1935.10901 和 1935.10889。这说明统计归约本身无法解释独立重建的差距。两例同输入对照中，软脑膜表 136 行的九个数值列在原表显示精度下全部相同。对比度分区均值 MAE 分别为 0 和 0.000040 个百分点。只有在有序坐标和面完全一致时才比较顶点，sub-06 双侧图完全一致，sub-07 左右图 MAE 为 0.000175 和 0.000163 个百分点。

| H200 单卡双侧，含各步读写，秒 | sub-06 | sub-07 |
|---|---:|---:|
| V6 表面读取与拓扑 | 0.588 | 0.308 |
| 软脑膜统计 | 1.167 | 0.991 |
| 曲率 | 0.270 | 0.268 |
| 对比度 | 0.065 | 0.043 |
| V6 输入的模块总耗时，含共享 MRI 加载与初始化 | 2.992 | 2.070 |
| 换用官方既有网格的模块总耗时 | 1.784 | 1.629 |
| 原软件完整 recon-all 历史秒数 | 5735.36 | 6138.30 |

模块总耗时从 Python 调用到完成八项写出，PyTorch 峰值分配分别为 244.23、242.85 MB。共享卡单次计时，首例包含初始化。官方未提供这三个阶段在同一台 GPU 主机上的独立计时。表中整例参考取自[原始 T1 归档](../../validation/recon_all/optimizations/20261016_accelerator-a-1_cbaffa_two_case/README.md)，与本模块分开计时，不计算整例加速比。

## 6. 更新记录

2026-12-13，增加双侧八项 CUDA 输出。在原有两跳曲面拟合、区域统计和曲率汇总上加入 GPU 有序拓扑和信号采样。完成两例自产网格、两例同参考网格验证。

## 7. 实现与文献

[FNIT 实现](../../src/fnit/recon_all/mesh_more_metrics_gpu.py) · [原版 recon-all](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/scripts/recon-all) · [FreeSurfer 参考手册](https://surfer.nmr.mgh.harvard.edu/fswiki/recon-all) · [Desikan 等，2006，皮层分区](https://doi.org/10.1016/j.neuroimage.2006.01.021) · [Fischl 与 Dale，2000，皮层厚度](https://doi.org/10.1073/pnas.200033797)。
