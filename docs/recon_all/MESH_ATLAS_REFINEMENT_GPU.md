# GPU 球面配准与皮层细分区

**2026-12-14** 最新[十人配对、原版耗时及逐脑区结果](MESH_DK68.md)。下文保留前版开发试验。

## 1. 功能

从 FNIT 生成的皮层表面、沟深、曲率和 Desikan–Killiany（DK）分区出发，得到双侧配准球、Desikan–Killiany–Tourville（DKT）与 Destrieux 分区、BA 和 VPNL 标签。v17 固定使用前一版的网格、DK 输入和体积图，在两例开发数据及一例参数冻结后的复测中，六侧 DKT 和 Destrieux 的表面 Dice 均有提升。胼胝体下回仍明显偏小。

```mermaid
flowchart TD
    A[沟深与两种表面曲率] --> C[多尺度球面配准]
    B[个体 DK 分区和固定折叠图谱] --> C
    C --> D[注册球与翻面检查]
    D --> E[双向投影 fsaverage 标签]
    D --> F[查找 GCS 空间先验和曲率模型]
    G[smoothwm 曲率] --> F
    F --> H[两环邻域投票和皮层限制]
    H --> I[DKT 和 Destrieux 表面及体积]
    E --> J[BA 和 VPNL 分区]
    I --> K[区域统计]
    J --> K
```

[球面配准](../../src/fnit/recon_all/mesh_sphere_gpu.py)从 ico2 到 ico6 逐级求解后插值至 ico7。每一级对折叠图谱的经纬网格做两轮平滑，第一轮半径为该级半径的一半向下取整且最少为 1，第二轮半径依次为 11、7、4、2、1。方位角按周期补齐。最后两级的白质面曲率项权重为 1.3，各级初始 DK 项权重为 0.25。新增膨胀面平均曲率项，在前两级权重为 1，随后每级减半。折叠图谱中膨胀面曲率、沟深、白质面曲率分别使用第 0、3、6 帧的均值和紧邻下一帧的方差。将各自的局部方差除以全图平均方差，得到相对方差 `v`。匹配损失乘以 `2/(1+v)`，限制在 0.3 到 2 之间，单次梯度更新时固定该权重。边长、面积比和偏离初始球面位置的惩罚权重依次为 6、2 和 0.5。保留三角面有向面积下限惩罚和翻面检查。

配准时从同序 `smoothwm` 构造各级坐标，边长和面面积分别除以同一级的均值。目标边长为模板边长乘 `0.60 + 0.40 × clamp(相对长度, 0.45, 1.85)`。目标面积比为 `0.65 + 0.35 × clamp(相对面积, 0.30, 2)`。此处 `clamp` 将数值截断至指定范围。形变约束对整体缩放不敏感。输入顶点数或面片顺序不符时停止。未配准球仍使用膨胀面。

[图谱分类](../../src/fnit/recon_all/mesh_atlas_gpu.py)在 ico7 查询 GCS 位置先验，在 ico4 查询各类别的曲率均值和方差。用平滑白质面平均曲率的 0.9 倍计算残差。DKT 的类别方差增加 0.01，匹配个体 DK 编号的候选得分增加 0.15。Destrieux 保留原方差。皮层掩膜可能排除一个小区的大部分潜在顶点，因此在计算每类得分时统计全部位置的先验总和 M 和皮层内的先验总和 C。二者下限设为 1，给原得分增加 `2 × min(log(M/C), 2)`。所有 Destrieux 类别使用同一规则，不增加图谱缺乏支持的候选。

图谱初始分类允许内侧壁参与投票。复用 [FNIT 的两环众数规则](../../src/fnit/recon_all/gcsa_finalize.py)，含中心点同步更新 10 轮，最高票并列时优先保留当前类。再清除非皮层编号，对皮层内剩余的内侧壁及未知点按有效候选得分重新分配，无候选时使用同侧注册球最近的已分类顶点。该方法未复现串行 Gibbs 采样。

## 2. Python 调用、资源与文件

先按[扩展模式](MESH_EXTENDED.md)安装 FNIT 及模板。该模块复用原折叠图谱和 GCS 模型，无需新增依赖。正式入口核验[固定资源清单](../../src/fnit/recon_all/mesh_extended_gpu.py)中的大小和 SHA-256。下列调用用于已完成前置步骤的新被试目录，运行前应确认目录中没有旧的图谱输出。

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

`root` 为被试根目录。`assets` 为外置网格模板目录，`weights` 为 FNIT 扩展资源目录，`device` 为带编号的 CUDA 设备。`register_spheres` 的可选关键字 `initial_labels` 和 `curvatures` 默认为 `None`，从磁盘读取 DK 表面注释和白质面曲率。主流程也可直接传入按左右半球排列的两组 CUDA 张量，每侧各 163,842 个顶点，标签为 int64 的 DK 颜色表索引，曲率为 float32。`register_spheres` 返回每侧翻转三角形数、局部面积比范围和图谱相关性。`run_atlases` 返回非零顶点数、区域统计行数和每侧耗时。`H` 表示 `lh` 或 `rh`。

| 文件 | 含义 |
| --- | --- |
| `surf/H.white`、`H.pial`、`H.smoothwm`、`H.inflated` | 输入，顶点顺序一致的 ico7 白质面、软脑膜面、平滑白质面和膨胀面，tkReg RAS 毫米 |
| `surf/H.curv`、`H.inflated.H`、`H.sulc`、`H.thickness` | 输入，每顶点白质面曲率、膨胀面平均曲率、沟深和厚度。若旧目录缺 `inflated.H`，复用 FNIT 膨胀面几何算子现场重算 |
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

[测试脚本](../../tests/recon_all/test_mesh_atlas_refinement_gpu.py)在临时目录链接 FNIT 自身的前置输入，独立执行配准、标签投影和分类，核对球面、注释、统计行数和体积几何。测试还覆盖方位角接缝、同步投票的平票处理和邻域补位，以及旧版输入缺少膨胀面曲率时的重算。缺少环境变量时只运行局部测试。

## 4. FreeSurfer 原软件调用

独立参考来自 FreeSurfer 8.2.0，涉及 `mris_register`、`mri_label2label` 和 `mris_ca_label`。以下命令生成完整参考。FNIT 生产入口无需参考被试。

```bash
export SUBJECTS_DIR=/data/fs
recon-all -s sub-06 -i /data/sub-06_ses-test_T1w.nii.gz -all -openmp 4 -seed 1234
```

## 5. 端到端与固定上游比较

### v18 三例端到端

正式入口用本次的体积网络初始种子和白质面曲率配准，再做[DK 细化](MESH_DK_GPU.md)。下方单步回放直接使用已写出的 DK 标注。按 sub-06、07、08 的顺序，端到端 DKT 表面宏 Dice 为 0.91575 / 0.92298 / 0.91636，Destrieux 为 0.82371 / 0.82693 / 0.83446。六侧配准球均无翻转。详见[整例分步对照](MESH_EXTENDED.md)。

### v17 固定上游

[OpenNeuro ds000114](https://openneuro.org/datasets/ds000114/versions/1.0.2) 三例均为 ses-test。使用 sub-06 和 sub-07 确定一组全局参数，随后在 sub-08 上复测。三例均已参与早期版本的验证，不能视作独立外部队列。回放只读取 FNIT v16 的表面、DK 注释、组织图及固定模板。根据 `white.preaparc`、`aseg.presurf` 和 `entowm` 重算解剖皮层掩膜并纳入环回（gyrus ambiens）修正。单独的评分进程在重建结束后读取 FreeSurfer 参考。下表比较 v16 与 v17 这一独立回放，完整重建还会更新 DK 注释和其他上游结果，端到端数据见[扩展模式](MESH_EXTENDED.md)。

| 宏 Dice，v16 → v17 回放 | sub-06 | sub-07 | sub-08 |
| --- | ---: | ---: | ---: |
| DKT 体积 | 0.91195 → 0.91257 | 0.91847 → 0.91954 | 0.91532 → 0.91566 |
| Destrieux 体积 | 0.80484 → 0.81622 | 0.80769 → 0.82024 | 0.81391 → 0.82658 |
| DKT 表面 | 0.90746 → 0.91662 | 0.91558 → 0.92368 | 0.91194 → 0.91670 |
| Destrieux 表面 | 0.80726 → 0.82373 | 0.80891 → 0.82759 | 0.81589 → 0.83428 |
| BA 表面 | 0.81671 → 0.82170 | 0.82944 → 0.83373 | 0.81703 → 0.82159 |
| 阈值 BA 表面 | 0.78972 → 0.79142 | 0.79863 → 0.80209 | 0.80052 → 0.80567 |
| VPNL 表面 | 0.71564 → 0.71704 | 0.76087 → 0.76953 | 0.74723 → 0.74483 |

体积 Dice 对双方出现的全部非背景编号取平均，包含皮层下结构。表面评分按[最近白质面顶点](../../tools/audit_mesh_extended.py)将参考分区映射到候选表面，排除背景和未知区，先平均各区 Dice，再平均两侧。六个半球的注册球均无翻转三角面，最小面积比为 0.160。每侧 DKT、Destrieux 和 BA 分别有 31、74 和 14 行统计。

**局部误差**仍需单独检查。胼胝体下回（G_subcallosal，11132 和 12132）六侧总体积由 1,020 增到 1,702 mm³，仍低于参考的 4,314 mm³。侧副沟后横支（S_collat_transv_post，11152 和 12152）有明显边界差异。sub-06 左侧表面 Dice 从 0.308 降至 0.243，sub-07 左侧从 0.255 升至 0.322。BA 与 VPNL [标签显示示例](MESH_LABELS_GPU.md)使用更早的固定 v11 上游。

### 5.1 开发阶段的对照

以下比较固定 sub-06、sub-07 的 v16 配准球和皮层掩膜。仅增加 10 轮两环众数更新，四侧平均 Destrieux 表面 Dice 从 0.80808 增到 0.81742，DKT 从 0.91152 增到 0.91247。仅保留位置先验并去除曲率证据后，Destrieux 下降至 0.79957。进一步固定新注册球和新解剖掩膜，对 Destrieux 加入先验截断补偿，平均 Dice 从 0.82241 增到 0.82567。该对照使用相同计分方式。

为排查方向错误，对 sub-06 的 v16 注册球和同侧图谱核对沟深相关性。左右两侧分别为 0.864 和 0.870，单独翻转第一轴后降到 −0.058 和 −0.123。因此保持原坐标方向。

### 5.2 耗时

| 耗时，秒 | sub-06 | sub-07 | sub-08 |
| --- | ---: | ---: | ---: |
| 球面配准 | 4.34 | 3.20 | 3.56 |
| 双向投影与解剖标签 | 2.16 | 2.10 | 3.44 |
| 图谱分区和区域统计 | 6.18 | 8.50 | 9.20 |
| **v17 回放三步合计** | **12.68** | **13.80** | **16.21** |
| v16 完整运行中对应三步合计 | 17.41 | 17.13 | 16.32 |
| 原版 mris_register 汇总 | 471.81 | 605.24 | 524.36 |
| 原版 mri_label2label 汇总 | 324.32 | 267.06 | 315.31 |
| 原版 mris_ca_label 汇总 | 66.60 | 57.97 | 68.14 |

v17 单卡共享 H200，各例一次，CUDA 同步计时，含文件读写，不含上游皮层掩膜准备和解释器启动。三步 PyTorch 已分配显存峰值低于 0.91 GB。v16 数据来自既有完整重建的计时，两次运行的共享卡负载与缓存不同。原版时间来自历史日志，同名命令可能服务于其他阶段，不能据此计算严格加速倍数。

## 6. 版本记录

- v14 使用一次图谱平滑、八轮邻域更新，BA 和 VPNL 沿用双向模板投影。
- v15 在周期图谱上追加一次平滑，调整曲率和 DK 权重，增加四轮局部边界修整。开发数据上减弱 DK 约束虽改善阈值 BA，却会降低 DKT 和 Destrieux 的平均表面 Dice，因此保留较强的 DK 约束。
- v16 沿用 v15 的球面和图谱分类步骤，六侧 DKT、Destrieux 表面宏 Dice 分别为 0.91166 和 0.81069。
- v17 引入膨胀面曲率、图谱方差加权、两环众数和基于先验截断比例的补偿。同一批上游回放对应为 0.91900 和 0.82854，第三例 VPNL 有小幅回落。

## 7. 参考

- Fischl 等，1999，High-resolution intersubject averaging and a coordinate system for the cortical surface。[球面配准源码](https://github.com/freesurfer/freesurfer/tree/d932c45b7941662ea380a05efef580568b98d41a/mris_register)。
- [FreeSurfer 皮层图谱分类](https://github.com/freesurfer/freesurfer/tree/d932c45b7941662ea380a05efef580568b98d41a/mris_ca_label)和 [FNIT GCS 解析](../../src/fnit/recon_all/gcsa_initial.py)。
- Rosenke 等，2017，[腹侧视觉通路的细胞构筑图谱](https://doi.org/10.1016/j.neuroimage.2017.02.040)。
