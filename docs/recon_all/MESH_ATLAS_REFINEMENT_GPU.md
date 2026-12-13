# GPU 球面配准与皮层细分区

## 1. 功能

从 FNIT 生成的皮层表面、沟深、曲率和 Desikan–Killiany（DK）分区出发，得到双侧配准球、Desikan–Killiany–Tourville（DKT）与 Destrieux 分区、BA 和 VPNL 标签。v15 在两例开发数据上逐步调整配准和分类，在固定参数后检查第三例。三例 DKT 体积宏 Dice 均有小幅上升。Destrieux 在一例回落，第三例的 BA 与 VPNL 表面 Dice 也略有下降。

```mermaid
flowchart TD
    A[沟深与曲率] --> C[多尺度球面配准]
    B[个体 DK 分区和固定折叠图谱] --> C
    C --> D[注册球与翻面检查]
    D --> E[双向投影 fsaverage 标签]
    D --> F[查找 GCS 空间先验和曲率模型]
    G[smoothwm 曲率] --> F
    F --> H[邻域投票与边界清理]
    H --> I[DKT 和 Destrieux 表面及体积]
    E --> J[BA 和 VPNL 分区]
    I --> K[区域统计]
    J --> K
```

[球面配准](../../src/fnit/recon_all/mesh_sphere_gpu.py)从 ico2 到 ico6 逐级求解后插值至 ico7。每一级对折叠图谱的经纬网格做两轮平滑，第一轮半径为该级半径的一半向下取整且最少为 1，第二轮半径依次为 11、7、4、2、1。方位角按周期补齐。提高最后两级曲率项的权重至 0.8，DK 项权重设为 1.5。局部面积、边长与翻面约束沿用 v14。

[图谱分类](../../src/fnit/recon_all/mesh_atlas_gpu.py)在 ico7 查询 GCS 位置先验，在 ico4 查询各类别的曲率均值和方差。用平滑白质面平均曲率的 0.9 倍计算残差。DKT 的类别方差增加 0.01，匹配个体 DK 编号的候选得分增加 0.15。Destrieux 保留原方差，独立于 DK 类别编号。八轮同步投票后再处理四轮局部边界。与当前类别一致的邻点至多一个时，采用非零票数最多的类别。一致邻点恰为两个时，获胜类至少需要四票。非皮层顶点保持未分区。这个近似解法不复现串行 Gibbs 采样。

## 2. Python 调用、资源与文件

先按[扩展模式](MESH_EXTENDED.md)安装 FNIT 及模板。资源与 v14 相同，不增加依赖。正式入口核验[固定资源清单](../../src/fnit/recon_all/mesh_extended_gpu.py)中的大小和 SHA-256。下列调用用于已完成前置步骤的新被试目录，运行前应确认目录中没有旧的图谱输出。

```python
from pathlib import Path
from fnit.recon_all.mesh_sphere_gpu import register_spheres
from fnit.recon_all.mesh_labels_gpu import run_labels, write_ctabs
from fnit.recon_all.mesh_atlas_gpu import run_atlases

subject_root = Path("/data/fnit/sub-06")    # 含下列体积与表面输入
mesh_assets = Path("/data/mesh")           # 含 fsaverage_ico.npz
atlas_weights = Path("/data/weights")      # 含 average、subjects/fsaverage 和 lib/bem
cuda_device = "cuda:0"                      # PyTorch 逻辑卡号

sphere_report = register_spheres(
    root=subject_root, assets=mesh_assets, weights=atlas_weights, device=cuda_device,
)
label_report = run_labels(subject_root, atlas_weights, cuda_device)
atlas_report = run_atlases(root=subject_root, weights=atlas_weights, device=cuda_device)
table_sizes = write_ctabs(subject_root)
print(sphere_report["lh"]["registered"], atlas_report["lh.aparc.a2009s"])
```

`root` 为被试根目录。`assets` 为外置网格模板目录，`weights` 为 FNIT 扩展资源目录，`device` 为带编号的 CUDA 设备。`register_spheres` 返回每侧翻转三角形数、局部面积比范围和图谱相关性。`run_atlases` 返回非零顶点数、区域统计行数和每侧耗时。`H` 表示 `lh` 或 `rh`。

| 文件 | 含义 |
| --- | --- |
| `surf/H.white`、`H.pial`、`H.smoothwm`、`H.inflated` | 输入，顶点顺序一致的 ico7 白质面、软脑膜面、平滑白质面和膨胀面，tkReg RAS 毫米 |
| `surf/H.curv`、`H.sulc`、`H.thickness` | 输入，每顶点曲率、沟深和厚度 |
| `label/H.aparc.annot`、`H.cortex.label` | 输入，个体 DK 编号和有效皮层顶点。DK 与 DKT 共用 36 位颜色表编号 |
| `mri/aseg.mgz` | 输入，256³、1 mm LIA 组织标签，皮层体素投影到同侧表面 |
| `mri/aseg.presurf.mgz`、`surf/H.orig.nofix`、`H.white.preaparc` | [表面标签步骤](MESH_LABELS_GPU.md)的附加输入，用于解剖掩膜 |
| `surf/H.sphere`、`H.sphere.reg`、`H.jacobian_white`、`H.avg_curv` | 输出，半径 100 的个体球和注册球、相对白质面的面积变化、图谱平均曲率 |
| `label/H.{aparc.DKTatlas,aparc.a2009s,BA_exvivo,BA_exvivo.thresh,mpm.vpnl}.annot` | 输出，五种表面注释，BA 和 VPNL 由模板双向映射生成 |
| `stats/H.*.stats`、`mri/aparc.{DKTatlas,a2009s}+aseg.mgz` | 输出，除 VPNL 外四组区域形态表，以及融合组织分割的两份体积标签 |

## 3. 命令行与独立检查

```bash
# 从原始 T1w 开始重建，使用新的被试目录
fnit-recon-all-mesh /data/sub-06_ses-test_T1w.nii.gz /data/fnit/sub-06 \
  --assets-dir /data/mesh --weights-dir /data/weights --device cuda:0 --extended

# 在仓库根目录运行测试。三项环境变量分别指定真实 FNIT 上游、图谱目录和网格资源
FNIT_ATLAS_SUBJECT=/data/fnit/sub-06 FNIT_WEIGHTS_DIR=/data/weights FNIT_MESH_ASSETS=/data/mesh \
  python -m pytest -q tests/recon_all/test_mesh_atlas_refinement_gpu.py

# 在完整输出上另行评估。位置参数依次为候选、参考、报告
mkdir -p /data/check
python tools/audit_mesh_extended.py /data/fnit/sub-06 /data/fs/sub-06 /data/check/atlas-06.json
python tools/evaluate_recon_gpu.py --candidate /data/fnit/sub-06 \
  --reference /data/fs/sub-06 --output /data/check/recon-06.json
```

[测试脚本](../../tests/recon_all/test_mesh_atlas_refinement_gpu.py)在临时目录链接 FNIT 自身的前置输入，独立执行配准、标签投影和分类，核对球面、注释、统计行数和体积几何。测试也覆盖方位角接缝与不属于皮层的顶点。缺少环境变量时只运行局部测试。

## 4. FreeSurfer 原软件调用

独立参考来自 FreeSurfer 8.2.0，涉及 `mris_register`、`mri_label2label` 和 `mris_ca_label`。以下命令生成完整参考。FNIT 生产入口无需参考被试。

```bash
export SUBJECTS_DIR=/data/fs
recon-all -s sub-06 -i /data/sub-06_ses-test_T1w.nii.gz -all -openmp 4 -seed 1234
```

## 5. 固定上游实测

[OpenNeuro ds000114](https://openneuro.org/datasets/ds000114/versions/1.0.2) 的三例 ses-test 均固定使用 FNIT v14 生成的表面与组织图。先在 sub-06 和 sub-07 上选择一套通用参数，随后在 sub-08 上评估。生产进程只读 FNIT 输入和固定模板，参考只供事后评分。下表每格按 v14 → v15 排列。

| 宏 Dice | sub-06 | sub-07 | sub-08 |
| --- | ---: | ---: | ---: |
| DKT 体积 | 0.91118 → 0.91195 | 0.91759 → 0.91847 | 0.90911 → 0.90997 |
| Destrieux 体积 | 0.80393 → 0.80484 | 0.80853 → 0.80769 | 0.81011 → 0.81110 |
| DKT 表面 | 0.90559 → 0.90746 | 0.91310 → 0.91558 | 0.91060 → 0.91220 |
| Destrieux 表面 | 0.80528 → 0.80726 | 0.80883 → 0.80891 | 0.81346 → 0.81574 |
| BA 表面 | 0.81342 → 0.81671 | 0.82791 → 0.82944 | 0.82019 → 0.81707 |
| 阈值 BA 表面 | 0.78648 → 0.78972 | 0.79987 → 0.79863 | 0.80346 → 0.80060 |
| VPNL 表面 | 0.71057 → 0.71564 | 0.76512 → 0.76087 | 0.74942 → 0.74686 |

体积 Dice 包含双方并集内的所有非背景编号，包含共同的皮层下结构。表面评分按[最近白质面顶点](../../tools/audit_mesh_extended.py)将参考分区映射到候选表面，排除背景和未知区，先平均各区 Dice，再平均两侧。六个半球均无翻转三角面，每侧 DKT、Destrieux 和 BA 分别得到 31、74 和 14 行统计。分区误差仍包括配准差异和参考标签投影误差。BA 与 VPNL 的[标签显示示例](MESH_LABELS_GPU.md)使用更早的固定 v11 上游。

| 耗时，秒 | sub-06 | sub-07 | sub-08 |
| --- | ---: | ---: | ---: |
| 球面配准 | 3.40 → 3.52 | 2.57 → 2.91 | 2.57 → 3.72 |
| 双向投影与解剖掩膜 | 3.21 → 3.15 | 3.04 → 3.96 | 2.90 → 3.28 |
| 图谱分区和区域统计 | 7.64 → 8.97 | 7.88 → 10.09 | 7.51 → 8.37 |
| **三步合计** | **14.25 → 15.64** | **13.48 → 16.96** | **12.97 → 15.37** |
| 原版 mris_register 汇总 | 471.81 | 605.24 | 524.36 |
| 原版 mri_label2label 汇总 | 324.32 | 267.06 | 315.31 |
| 原版 mris_ca_label 汇总 | 66.60 | 57.97 | 68.14 |

单卡共享 H200，CUDA 同步计时含文件读写，每个版本各一次。三步总耗时平均增加 2.42 秒，最大增加 3.47 秒，PyTorch 峰值已分配显存低于 0.92 GB。共享卡负载和文件系统会影响耗时，连未修改的标签步骤也有波动。原版时间来自历史日志，同名命令可能被其他阶段复用，不能与三步一一相除。实际端到端读数见[扩展模式](MESH_EXTENDED.md)。

## 6. 版本记录

- v14 使用一次图谱平滑、八轮邻域更新，BA 和 VPNL 沿用双向模板投影。
- v15 在周期图谱上追加一次平滑，调整曲率和 DK 权重，增加四轮局部边界修整。开发数据上减弱 DK 约束虽改善阈值 BA，却会降低 DKT 和 Destrieux 的平均表面 Dice，因此保留较强的 DK 约束。

## 7. 参考

- Fischl 等，1999，High-resolution intersubject averaging and a coordinate system for the cortical surface。[球面配准源码](https://github.com/freesurfer/freesurfer/tree/d932c45b7941662ea380a05efef580568b98d41a/mris_register)。
- [FreeSurfer 皮层图谱分类](https://github.com/freesurfer/freesurfer/tree/d932c45b7941662ea380a05efef580568b98d41a/mris_ca_label)和 [FNIT GCS 解析](../../src/fnit/recon_all/gcsa_initial.py)。
- Rosenke 等，2017，[腹侧视觉通路的细胞构筑图谱](https://doi.org/10.1016/j.neuroimage.2017.02.040)。
