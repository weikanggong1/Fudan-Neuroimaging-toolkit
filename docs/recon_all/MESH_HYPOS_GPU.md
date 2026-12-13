# 根据白质面和皮层带修订低信号标签

## 1. 功能和流程

[网格重建](MESH_GPU.md)的扩展模式在生成 `aseg.mgz` 前，用白质面的几何位置检查初始皮层标签，随后用双侧皮层带修订低信号标签。两个函数只处理 CUDA 张量，无需额外模型、T1 强度图或参考分割。这里的 77 是分割标签，不能据此诊断白质病变。

```mermaid
flowchart TD
    A[SynthSeg 组织图] --> B[胼胝体分区和初始分割]
    B --> C[皮层体素到同侧白质面最近顶点]
    R0[本例白质填充与修复前缺陷图] --> A0[筛选被同侧白质包围的缺陷]
    A0 --> B0[同步局部修复两层表面并复查相交]
    B0 --> W[左、右白质面]
    W --> C
    C --> D[按法向和距离重标后做两轮邻域恢复]
    D --> E[保存 aseg.presurf.hypos.mgz]
    E --> F[融合组织标签和双侧皮层带]
    R[ribbon.mgz] --> F
    F --> G[修订低信号标签]
    G --> H[aseg 和后续皮层、白质分区]
```

1. 将已有的 78、79 合并为 77。对标签 3 和 42 分别寻找同侧白质面最近顶点。先选最近点，再计算从该点指向体素中心的向量与顶点外法向的点积。点积小于零且距离严格大于 1 mm 时，将体素暂记为 77。
2. 进行两轮六邻域检查。每轮以该轮开始时的图为准。77 与左侧皮层相邻时恢复为 3，否则与右侧皮层相邻时恢复为 42。左右同时相邻时取左侧。
3. 对 77、78、79、87、88、89，若双侧皮层带的值为 0、3 或 42，取皮层带的值。若位于白质 2 或 41 内，保留低信号标签。其余组织沿用常规融合的结果。

### 在计算低信号之前修复局部凹陷

v16 先由本次 FNIT 生成 `filled.mgz` 和 `surface.defects.mgz`。对左右半球分别处理。每个缺陷中至少有 27 个未填充体素时，对这些体素周围的 9 × 9 × 9 mm 邻域计算同侧白质体积分数。其均值超过三分之二才进入下一步。这样可以避开只有少量白质支持的表浅褶皱。条件根据三例开发数据选择，未在独立人群验证。

[局部修复](../../src/fnit/recon_all/mesh_defect_repair_gpu.py)在 LIA 网格中选取到该缺陷不超过 3 mm 的取整白质面顶点。白质面和软脑膜面的对应顶点同时向一环邻居的平均坐标移动，每轮更新系数 0.8，连续 64 轮。修复区域以外的顶点在平滑时保持固定。最后检查两层面自交和互穿，必要时由相交求解器修复或局部回退。完整算法不会为匹配体素数量而直接覆盖标签。

## 2. Python 调用、输入和输出

扩展入口先在表面精修内执行以下一步。单独复核时，输入必须来自当前被试的 FNIT 流程，后续皮层带和形态学统计需由返回的表面重新生成。

```python
from fnit.recon_all.mesh_defect_repair_gpu import repair_embedded

(repaired_white, repaired_pial), repair_report, collision_report = repair_embedded(
    white=white_vertices,     # 两侧精修后的 CUDA FP32 白质面，形状 2 × V × 3
    pial=pial_vertices,       # 与白质面顶点一一对应的 CUDA FP32 软脑膜面
    solver=surface_solver,    # 同次重建使用的 Solver，保留 ico7 面片和邻接表
    defects=defect_volume,    # FNIT 修复前缺陷图，CUDA int32，左右编号分别为 1000、2000 加区域号
    filled=filled_volume,     # FNIT 填充图，CUDA uint8 或 int32，左 255、右 127、其余 0
)
```

两幅体积均为同卡的 256³ LIA 数据，1 mm 等距。表面坐标是 tkReg RAS 毫米。返回两层同形表面，每侧的入选缺陷数、拟修改顶点数及实际位移记录，另返回相交复核结果。没有命中时返回原表面，相交复核结果为 None，入口保留精修阶段已有的质控结果。

以下两处调用分别位于[重建入口](../../src/fnit/recon_all/mesh_recon_gpu.py)和[组织融合](../../src/fnit/recon_all/mesh_fusion_gpu.py)中。自行组合时，第二处需要使用第一处生成的低信号图。

```python
from fnit.recon_all.mesh_hypos_gpu import correct_hypos, relabel_hypos

hypointensity_segmentation = relabel_hypos(
    presurf=presurface_segmentation,  # 加入胼胝体五区后的标签图
    white=white_surface_vertices,     # 依次为左、右白质面
    faces=shared_triangles,           # 两侧共用的三角面
)

# 先以 hypointensity_segmentation 完成常规组织融合，再修订其中的低信号区。
# 扩展流程调用 finish_labels(..., with_hypos=True) 时内部已执行这一步。
final_tissue_segmentation = correct_hypos(
    tissue=fused_tissue_segmentation,     # 尚未赋予皮层脑区编号的组织图
    presurf=hypointensity_segmentation,   # 上一步的输出
    ribbon=bilateral_ribbon,              # 双侧合并皮层带
)
```

| 参数或返回值 | 格式和意义 |
| --- | --- |
| `relabel_hypos.presurf` | CUDA int32，256 × 256 × 256、1 mm 各向同性、LIA 方向。对应 `mri/aseg.presurf.mgz`。 |
| `white` | CUDA float32，形状 [2, V, 3]，tkReg RAS 毫米坐标。网格入口的 V 为 163,842。 |
| `faces` | CUDA int64，形状 [F, 3]，从零起的顶点索引，三角面朝向外侧。两半球共享连接关系，网格入口的 F 为 327,680。 |
| `relabel_hypos` 返回值及 `correct_hypos.presurf` | 同网格 CUDA int32，对应 `mri/aseg.presurf.hypos.mgz`。 |
| `tissue` | 同网格 CUDA int32，在修订低信号之前完成常规组织融合的标签图。 |
| `ribbon` | 同网格的[双侧皮层带](MESH_RIBBON_GPU.md)，CUDA uint8 或 int16、int32、int64。0 为背景，2、41 为左右白质，3、42 为左右皮层。 |
| `correct_hypos` 返回值 | 同网格 CUDA int32，对应 `mri/aseg.mgz`，用于后续生成 `mri/aparc+aseg.mgz` 和 `mri/wmparc.mgz`。 |

各输入必须位于同一 CUDA 设备。两个函数均返回新张量，文件由调用方写入。体素索引 (i, j, k) 按固定构像映射到 (128 − i, k − 128, 128 − j) mm。原始 NIfTI 网格和任意扫描仪 RAS 坐标不能直接传入。

## 3. 命令行调用

按[网格重建说明](MESH_GPU.md)准备资源，在 Linux 上以三维 T1w、空的被试输出目录、模型目录、权重目录和进程可见的 CUDA 设备执行扩展模式。

```bash
time fnit-recon-all-mesh /data/sub-06_ses-test_T1w.nii.gz /data/fnit/sub-06 \
  --assets-dir /data/mesh --weights-dir /data/weights --device cuda:0 --extended
```

`--extended` 额外保留 `mri/aseg.auto_noCCseg.mgz`、`mri/aseg.auto.mgz` 和 `mri/aseg.presurf.hypos.mgz`。前两者分别取自[胼胝体分区](MESH_CC_GPU.md)前后的标签图。未做人工修订时 `aseg.auto.mgz` 与 `aseg.presurf.mgz` 逐体素相同。低信号修订只在最终白质面确定后进行。

## 4. FreeSurfer 对照

以下命令仅说明独立参考环境中相应步骤的输入和输出。须已生成白质面、软脑膜面、皮层掩模、皮层带和初始分割。FNIT 运行时不调用这些命令。

```bash
cd "$SUBJECTS_DIR/sub-06/mri"
mri_relabel_hypointensities aseg.presurf.mgz ../surf aseg.presurf.hypos.mgz
mri_surf2volseg --o aseg.mgz --i aseg.presurf.hypos.mgz \
  --fix-presurf-with-ribbon ribbon.mgz --threads 4 \
  --lh-cortex-mask ../label/lh.cortex.label --lh-white ../surf/lh.white --lh-pial ../surf/lh.pial \
  --rh-cortex-mask ../label/rh.cortex.label --rh-white ../surf/rh.white --rh-pial ../surf/rh.pial
```

FreeSurfer 8.2.0 在显式关闭白质低信号处理时直接复制初始分割。常规流程会执行上述重标。FNIT 沿用现有 Python 版本的全表面最近顶点搜索，FreeSurfer 的空间哈希搜索在找不到顶点时另有距离图分支。两者的表面、顶点法向与最近邻取舍也可能不同。

## 5. 真实数据和计时

固定 [OpenNeuro ds000114 1.0.2](https://openneuro.org/datasets/ds000114/versions/1.0.2) 两例 ses-test T1w 的 FNIT v6 网格及分割，独立回放这两个函数。先生成候选，再读取同一 T1w 的 FreeSurfer 8.2.0 结果。FNIT CPU 对照采用 `relabel_hypointensities` 和 `fix_presurf_with_ribbon`。新旧对照均使用候选自身的表面、皮层掩模和体积图。

| 固定输入的单步比较 | sub-06 | sub-07 |
| --- | ---: | ---: |
| FNIT CPU 重标，秒 | 1.405 | 1.372 |
| CUDA 重标，秒 | 0.1213 | 0.1153 |
| CUDA 低信号皮层带修订，秒 | 0.0028 | 0.0028 |
| CPU 与 GPU 的中间低信号图不同体素数 | 0 | 0 |
| CPU 与 GPU 的最终组织图不同体素数 | 0 | 0 |
| FNIT / FreeSurfer 中间低信号图中 77 的体素数 | 0 / 0 | 1 / 2 |
| FNIT / FreeSurfer 最终组织图中 77 的体素数 | 0 / 0 | 1 / 1 |
| 加入本步骤前后 `aseg` 与 FreeSurfer 不同的体素数 | 62,838 → 62,838 | 49,730 → 49,729 |

GPU 使用共享 H200、PyTorch 2.10 和 Triton 3.6，张量已在显存，计时两端同步，不计读写和传输。每例重复四次，中间低信号图均一致。表中列出后三次的中位数，首次启动时 sub-06 重标含编译共 1.508 秒。CPU 采用单次运行，最近点查询用四个线程。修订步骤在已有 v6 组织图上单独回放，计时不包含常规组织融合。两例结果均与 CPU 从中间图重新完成整套组织融合的结果一致。

每幅体积有 16,777,216 个体素。sub-07 新增的一个体素与参考中唯一的 77 完全重合，sub-06 未新增 77。等权平均每一类的 Dice 时，单体素标签也占完整一类的权重，因此应同时查看体素差异。两例不能评估更广泛的白质低信号表现。

### 当前扩展模式的端到端结果

三例均在重建进程退出后与原版比较。最终 `aseg` 的标签 77 分别为 0、1、125 个体素，原版为 0、1、86 个。sub-06 双方为空，sub-07 命中原版唯一的体素。sub-08 的 Dice 从 0.1075 变为 0.6161，另有 60 个额外体素和 21 个漏标体素。该例命中右侧 1 个深部缺陷，影响 339 对顶点。局部变化最大约 7.1 mm，仍需检查表面位置。三例的表面精修连同此次复核分别耗时 1.935 / 1.927 / 6.329 秒，标签写入计入后续皮层带与分割融合。详见[逐步用时和脑图](MESH_EXTENDED.md)。

### 历史诊断记录（v14）

旧版曾在重建结束后的单独误差分析中，用 FNIT 的 CPU 函数 `relabel_hypointensities` 交换初始分割和白质面再计算中间图。输入为 `aseg.presurf.mgz` 的体素数组、该图的体素到 tkReg RAS 仿射和左右白质面顶点与面片字典。只在内存中回放，不写入候选目录。见[四种组合与耗时](../../validation/recon_all/optimizations/20261213_h200_compat/hypos.json)。

| 标签 77 体素数或时间 | sub-06 | sub-07 | sub-08 |
| --- | ---: | ---: | ---: |
| FNIT 白质面，分别使用 FNIT / 原版初始分割 | 0 / 0 | 1 / 1 | 7 / 7 |
| 原版白质面，分别使用 FNIT / 原版初始分割 | 0 / 0 | 2 / 2 | 87 / 87 |
| 双方各自最终 aseg 中的数量，FNIT / 原版 | 0 / 0 | 1 / 1 | 7 / 86 |
| 原版 mri_relabel_hypointensities，秒 | 14.07 | 12.29 | 14.35 |

同一套 FNIT 输入下，CPU 回放的中间图与 CUDA 生成的中间图三例均逐体素一致。输入换成原版初始分割和原版白质面后，CPU 回放三例均逐体素复现原版中间图。sub-08 的位置差异在更换白质面时出现。完整运行中的 CUDA 耗时计入皮层带与分割融合，未单独拆分。

## 6. 更新记录

| 版本 | 变更和实测 |
| --- | --- |
| v6 | 用初始分割直接融合。两例最终组织图均无 77。 |
| 扩展模式 | 增加白质面重标、两轮邻域恢复和双侧皮层带修订。固定 v6 输入时，两例均复现 FNIT CPU 结果。 |
| v16 | 增加局部缺陷修复，独立核验同侧两层面相交与低信号重叠。 |

## 7. 代码与参考文献

- [FNIT CUDA 实现](../../src/fnit/recon_all/mesh_hypos_gpu.py)、[原有重标算法](../../src/fnit/recon_all/relabel_hypointensities_python.py)和[皮层带修订规则](../../src/fnit/recon_all/surf2volseg_fix_python.py)。
- [FreeSurfer 重建流程](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/scripts/recon-all#L5006-L5040)和[白质低信号重标原实现](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/mri_relabel_hypointensities/mri_relabel_hypointensities.cpp#L220-L296)。
- Fischl B. [FreeSurfer](https://doi.org/10.1016/j.neuroimage.2012.01.021). NeuroImage, 2012, 62(2), 774–781.
