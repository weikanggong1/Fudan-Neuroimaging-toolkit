# CUDA 体积拓扑、修复前孔洞和灰白质边界统计

## 1. 功能与范围

`run_topology` 从每侧填充后的白质体积提取修复前的三角网格，测量 Euler 示性数和孔洞数，并定位快速球面上有重叠或翻转的区域。它为[网格扩展流程](MESH_EXTENDED.md)生成 26 个 `surf/` 路径及 `mri/surface.defects.mgz`。其中 6 个路径按 FreeSurfer 的约定连接到本人的已有结果。

```mermaid
flowchart TD
    A[filled 和 norm] --> B[逐侧处理体素对角接触]
    B --> C[体素边界三角化和提取主连通分量]
    C --> D[orig.nofix 闭合性和 Euler 检查]
    D --> E[平滑 膨胀 快速球面]
    E --> F[球面翻转和覆盖检测]
    F --> G[连通区域 边界 外邻域]
    G --> H[皮层内质心与体积缺陷]
    D --> I[aseg.stats 的孔洞测量]
    E --> J[将本人的零亏格网格拟合到平滑边界]
    J --> K[orig.premesh]
    K --> L[灰白质边界强度统计]
```

**孔洞数和缺陷区域数是不同的测量。** 统计模块读取各侧 `orig.nofix`，检查连通性、每条无向边是否恰有两个反向半边、每个顶点的相邻面是否只构成一个环。通过后，按顶点数 V、不同无向边数 E、三角面数 F 计算 χ = V − E + F 和孔洞数 g = (2 − χ) / 2。输入开放、非流形或方向不一致时停止。缺少修复前表面时不填该侧数值，双侧齐全才报告总数。

体积边界先调用 [FNIT 白质预处理](MESH_WM_GPU.md)中的并行对角修复规则，再用项目的 CUDA 三角化前端生成四边形，按第一个顶点的奇偶顺序分割，保留顶点最多的连通分量。平滑使用三轮一环平均，膨胀使用 FNIT 的完整二环和弹簧积分。快速球面采用膨胀表面的径向映射，默认平均 1,100 轮，每五轮重新归一化。检测径向射线穿过非关联面及三角面翻转，按连通分量编号。皮层掩模来自本人的 `aseg.presurf`。体积投射使用面心沿法向两侧各 0.2 mm 的位置。

**近似范围**包括同方向体素修复的并行更新、快速球面、缺陷定位和 `orig.premesh`。网格流程以已通过检查的个体 `orig` 为零亏格初值，在 2 mm 内搜索本人的平滑白质体积边界，按距离加权位移并平滑。若出现自交或局部面反转，逐步减小或撤回相邻顶点的位移。该拟合保留 ico7 连接关系，未运行 FreeSurfer 的遗传算法与局部重剖分。此网格用于下述强度统计，已生成的白质面和软脑膜面保持不变。检测到的球面异常只提供定位线索，不能直接解释为逐个已修复的孔洞。

## 2. Python 调用、参数和文件

```python
from pathlib import Path
from fnit.recon_all.mesh_topology_gpu import run_topology, surface_holes

subject_directory = Path("/data/work/sub-06")  # 具备下表输入，尚无本步骤输出
topology_report = run_topology(
    root=subject_directory,    # 只用本次重建产生的上游数据
    device="cuda:0",           # 进程可见的 CUDA 设备
    defer_sphere_alias=False,  # 球面已配准，可立即建立链接
    sphere_passes=1100,        # 快速球面的一环平均轮数
)
print(topology_report["holes"], topology_report["total_seconds"])

# 已有完整结果时，只读复核一个半球的修复前网格。
left_holes = surface_holes(subject_directory / "surf/lh.orig.nofix", device="cuda:0")
print(left_holes)
```

`root` 是单个被试的根目录。`device` 是当前进程可见的 CUDA 设备，需显式编号。`surface_holes(path, device)` 的 `path` 是修复前的三角网格路径，返回该网格的整数孔洞数。所有体积输入均为 256³、1 mm LIA，网格坐标为 tkReg RAS 毫米。左右半球分别使用 lh 和 rh 作为文件名前缀，下表用 `?h` 代表其中之一。

| 需要的文件 | 含义 |
| --- | --- |
| `mri/orig.mgz` | 读取几何头，计算体素、表面 RAS 和扫描仪 RAS 的关系。 |
| `mri/filled.mgz`、`mri/norm.mgz` | 左侧标签 255、右侧 127、背景 0 的白质体积，以及选择对角连接路径的归一化信号。两者均为 uint8。 |
| `mri/aseg.presurf.mgz` | 初始组织标签，限定缺陷点集和体积投射的皮层范围。 |
| `mri/brain.finalsurfs.mgz`、`mri/wm.mgz` | 放置表面时使用的强度图与白质编码图，均为 uint8。 |
| `surf/?h.orig` | 受试者自己的零亏格初始表面，按有序 ico7 连接。 |
| `surf/?h.white.preaparc.H`、`surf/?h.white.preaparc.K`、`surf/?h.sphere.reg` | 已生成的平均曲率、高斯曲率和已配准球面。推迟球面链接时无需提供已配准球面。 |

| 输出文件 | 结构与含义 |
| --- | --- |
| `surf/?h.orig.nofix`、`surf/?h.smoothwm.nofix`、`surf/?h.inflated.nofix`、`surf/?h.qsphere.nofix` | 原始、平滑、膨胀和半径 100 mm 的球面。四者使用同一套个体三角面和顶点顺序。 |
| `surf/?h.defect_labels`、`surf/?h.defect_borders`、`surf/?h.defect_chull` | FreeSurfer morph 格式的逐顶点诊断图，依次为缺陷编号、含一环边界的编号和邻域图。邻域图内保留缺陷编号，边界为 −1，外一环为 2。 |
| `surf/?h.defects.pointset` | JSON，皮层掩模内每个非空缺陷的顶点质心，按扫描仪 RAS 毫米存储。 |
| `mri/surface.defects.mgz` | int32 体积，背景 0，左侧为 1000 加区域号，右侧为 2000 加区域号。编号只在本侧本次计算中有效。 |
| `surf/?h.orig.premesh` | 上述约束拟合后的个体零亏格网格，顶点数为 163,842。 |
| `surf/autodet.gw.stats.?h.dat` | 每侧 40 个有序字段。按白质掩模值 ≥ 5 分组，计算 3³ 邻域界面强度标准差，沿表面法向内外各采样 1 mm，取非零直方图众数，按现有 FNIT 公式导出边界阈值。 |
| `surf/?h.white.H`、`surf/?h.white.K`、`surf/?h.fsaverage.sphere.reg` | 分别指向本侧 `white.preaparc.H`、`white.preaparc.K`、`sphere.reg` 的相对符号链接。 |
| 后续 `stats/aseg.stats` | [统计模块](MESH_STATS_GPU.md)独立读取双侧修复前表面后补入 `lhSurfaceHoles`、`rhSurfaceHoles` 和 `SurfaceHoles`，单位为个数。 |

返回字典含 `outputs` 路径、`holes` 总孔洞数、`defect_voxels` 非零体素数、`total_seconds` 总耗时。每侧记录顶点、边、面、Euler 示性数、孔洞数、球面异常、缺陷区和皮层内区域数、拟合位移、边界统计摘要及各阶段用时。NiBabel 执行文件读写。现有四边形接口在 CPU 与 GPU 间中转数组，PyTorch CUDA 和 Triton 执行体积与网格计算。

需要支持相对符号链接的文件系统。源路径必须能解析到文件。已有的目标文件、有效链接或失效链接均会阻止本次写入。归档时应一并保留同侧的三个链接目标。每侧区域编号限制为 1 至 999，以免左右半球编号混淆。

`defer_sphere_alias` 默认为 False。配准前调用时设为 True，省去两个 `fsaverage.sphere.reg` 的创建与 `sphere.reg` 源文件检查。其余四个曲率链接照常生成，本次报告包含 24 个表面目录路径和 1 幅体积图。配准完成后由上层流程建立两个球面链接。`sphere_passes` 必须为正且是 5 的倍数，设为 900 可复现 v14 的快速球面计算。

## 3. 命令行

```bash
# 仅运行本步骤。已经存在任一目标文件时停止，避免覆盖已有结果。
python -m fnit.recon_all.mesh_topology_gpu /data/work/sub-06 --device cuda:0

# 配准前调用时使用独立的空输出目录。上游文件需预先就绪。
python -m fnit.recon_all.mesh_topology_gpu /data/early/sub-06 --device cuda:0 \
  --defer-sphere-alias --sphere-passes 1100

# 在源码目录执行同输入回归，使用现有的独立上游被试目录。
FNIT_TOPOLOGY_SUBJECT=/data/fnit/sub-06 python -m pytest -q tests/recon_all/test_mesh_topology_gpu.py
```

完整的 T1w 重建使用[扩展模式](MESH_EXTENDED.md)的 `--extended` 参数。回归测试只把指定被试的上游文件链接到临时目录，生成候选后再进行 CPU 对照。

## 4. FreeSurfer 对应命令

以下为独立参考环境中的左侧步骤。执行右侧时将 lh 换为 rh，255 换为 127。双侧完成后再进行体积投射和统计。FNIT 运行时不启动这些程序。

```bash
cd "$SUBJECTS_DIR/sub-06"
mri_pretess mri/filled.mgz 255 mri/norm.mgz mri/filled-pretess255.mgz
mri_tessellate mri/filled-pretess255.mgz 255 surf/lh.orig.nofix
mris_extract_main_component surf/lh.orig.nofix surf/lh.orig.nofix
mris_smooth -nw surf/lh.orig.nofix surf/lh.smoothwm.nofix
mris_inflate -no-save-sulc surf/lh.smoothwm.nofix surf/lh.inflated.nofix
mris_sphere -q -p 6 -a 128 surf/lh.inflated.nofix surf/lh.qsphere.nofix
mris_fix_topology -threads 1 -mgz -sphere qsphere.nofix -inflated inflated.nofix \
  -orig orig.nofix -out orig.premesh -ga sub-06 lh
mris_autodet_gwstats --o surf/autodet.gw.stats.lh.dat --i mri/brain.finalsurfs.mgz \
  --wm mri/wm.mgz --surf surf/lh.orig.premesh
mris_euler_number surf/lh.orig.nofix
defect2seg --s sub-06 --cortex
```

## 5. 真实数据和对照

### v18 三例端到端

同一被试的缺陷可能分隔原本相连的皮层。v17 直接沿用最终表面标签的最大连通区筛选，sub-07 右侧的原始缺陷顶点有 1,841 个，筛后仅余 52 个。v18 仍排除解剖非皮层区域、病灶并做四轮开运算。只在缺陷体积和点集投射时，保留筛选后分离的皮层区域。最终皮层掩膜和皮层标注的规则不变。

[三例投射记录](../../validation/recon_all/optimizations/20261213_h200_dice/projection.csv)中，sub-07 右侧保留 1683 个异常顶点，双侧体积 Dice 由 0.37452 变为 0.63824。sub-06、08 为 0.44346、0.70318。三例修复前孔洞为 22、10、8 个，原版为 45、25、9 个。拓扑步骤用时 5.376 / 4.651 / 5.217 秒。[整例比较和脑图](MESH_EXTENDED.md)。

### v17 同输入回放

固定三例 FNIT v16 上游数据，分别用原方案和新方案计算白质、填充图与拓扑。两组均使用 1,100 轮快速球面平均。变化来自[白质强度分类](MESH_WM_GPU.md)，Euler 计算和缺陷检测规则保持一致。每例独立生成候选后才读取 FreeSurfer 参考文件评分。

| 被试 | 非零缺陷体素数，当前 / 原版 | 缺陷 Dice，v16 → v17 | 修复前孔洞数，v16 → v17 / 原版 | v17 左右 Euler 示性数 |
| --- | ---: | ---: | ---: | ---: |
| sub-06 | 3,435 / 5,842 | 0.298742 → 0.444971 | 18 → 22 / 45 | −20 / −20 |
| sub-07 | 4,327 / 4,680 | 0.635347 → 0.639059 | 7 → 10 / 25 | −10 / −6 |
| sub-08 | 1,935 / 2,069 | 0.681818 → 0.702298 | 9 → 8 / 9 | −8 / −4 |

平均缺陷 Dice 从 0.5386 提高到 0.5954，孔洞总数的平均绝对误差从 15 降至 13。sub-06 和 sub-07 的计数仍明显偏低，sub-08 少一个孔洞。若不保护背景和脑脊液区域，新分类在 sub-08 上产生 5,232 个非零缺陷体素，Dice 仅为 0.3857。因此三例统一在初始标签 0 和 24 处使用旧版局部规则。这三例都参与了开发或方案核对。单步计时及输入条件见[白质模块](MESH_WM_GPU.md)，完整重建与可视化见[扩展流程](MESH_EXTENDED.md)。

### v16 的独立回放

使用 [OpenNeuro ds000114 1.0.2](https://openneuro.org/datasets/ds000114/versions/1.0.2) 的 ses-test T1w。先固定 v14 的 FNIT 上游结果，在 sub-06 和 sub-07 比较强度和连通性方案，再在三例上复核，包括 sub-08。开发过程中查看过三例指标，这些数据不能用于估计独立队列的泛化误差。生成候选的进程只读本人的 FNIT 上游文件。另一个进程将已生成的候选与 FreeSurfer 8.2.0 做同网格比较。

以下按缺陷体积图非零体素计算二值 Dice。v14 使用 900 轮快速球面平均。第二列实验只把轮数改为 1,100，第三列实验还启用[白质边界复核](MESH_WM_GPU.md)。每个被试使用相同的规则和参数。

| 被试 | v14 Dice | 只调整球面 Dice | 加入边界复核 Dice | 缺陷体素数，当前 / 原版 | 孔洞总数，v14 → 当前 / 原版 | 当前模块耗时，秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sub-06 | 0.297281 | 0.29885 | 0.298593 | 2,189 / 5,842 | 18 → 18 / 45 | 3.463 |
| sub-07 | 0.429155 | 0.43041 | 0.635347 | 4,260 / 4,680 | 6 → 7 / 25 | 2.743 |
| sub-08 | 0.708375 | 0.71082 | 0.681492 | 2,113 / 2,069 | 8 → 9 / 9 | 2.823 |

三例的缺陷 Dice 均值由 0.4783 提高到 0.5385，主要改善来自 sub-07。sub-08 的缺陷体素数较参考多 44 个，Dice 降低 0.0269。本步骤单次运行于共享 H200，包含读写和体积图生成，推迟球面链接，白质边界复核单独计时。完整链条还会重新计算各层输入，整例结果以[扩展流程对照](MESH_EXTENDED.md)为准。

当前修复前表面的左、右 Euler 示性数依次为 −14 / −18、−8 / −2 和 −10 / −4。三例对应孔洞数为 8 / 10、5 / 2 和 6 / 3。球面扩散只改变异常区域的定位，孔洞计数取决于更早生成的三角面连接。sub-06 和 sub-07 的孔洞仍明显偏少。对于 sub-07，若降低邻域支持要求，曾得到接近原版的 24 孔，但同一规则会使 sub-06 的定位 Dice 下降至 0.246。故保留较严格的邻域和半球连通性筛选。

### v12 的同输入核对及历史测量

对 [OpenNeuro ds000114 1.0.2](https://openneuro.org/datasets/ds000114/versions/1.0.2) 中两例 ses-test T1w，固定 v11 网格流程已经生成的上游文件。候选独立运行，完成后再读取同次采集的 FreeSurfer 8.2.0 输出。下表每对数字为 FNIT / FreeSurfer。

| 被试与半球 | 修复前顶点数 | 孔洞数 | 缺陷区域数 | 皮层内点集大小 | 白质众数 | 灰质众数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sub-06 左 | 132,044 / 126,144 | 13 / 28 | 15 / 24 | 14 / 21 | 97 / 99 | 49 / 52 |
| sub-06 右 | 132,970 / 126,798 | 10 / 17 | 14 / 19 | 13 / 19 | 98 / 100 | 54 / 54 |
| sub-07 左 | 114,728 / 110,518 | 3 / 13 | 8 / 9 | 6 / 8 | 99 / 101 | 55 / 56 |
| sub-07 右 | 115,440 / 111,558 | 2 / 12 | 5 / 5 | 5 / 5 | 99 / 101 | 57 / 59 |

sub-06 的缺陷体积为 2,422 / 5,842 个体素，sub-07 为 992 / 4,680。按非零体素二值化的 Dice 分别为 **0.3192 和 0.2447**。该结果显示缺陷覆盖仍有明显差别。两例不能支持体积拓扑与原软件等效的结论。

在相同的四侧候选网格上，CPU 与 GPU 计算的 Euler 示性数均为 −24、−18、−4、−2，边界和外邻域标签逐顶点相同。固定候选的 `brain.finalsurfs`、`wm`、`orig.premesh`，四份灰白质阈值文本与 FNIT CPU 输出逐字节相同。与原软件各自生成的 40 项比较，四侧最大绝对差依次为 3.000、2.948、2.016、2.016。独立用 GPU 读取原软件的四个 `orig.nofix` 核查公式，分别得到 28、17、13、12，均与原软件统计一致。该核查不参与候选计算。

还核对了两例 FreeSurfer 输出目录中每个半球的三个别名。`white.H` 与 `white.preaparc.H`、`white.K` 与 `white.preaparc.K`、`fsaverage.sphere.reg` 与 `sphere.reg` 的 SHA-256 在各自配对内均相同，共 12/12 对。该检查验证别名关系，未比较两套算法的跨被试曲面坐标或曲率数值。

| 共享 H200，秒 | sub-06 | sub-07 |
| --- | ---: | ---: |
| 双侧体素边界和网格检查 | 0.539 | 0.205 |
| 平滑、膨胀、快速球面及表面写入 | 1.973 | 1.900 |
| 缺陷检测、皮层掩模与投射 | 0.563 | 0.048 |
| 零亏格拟合、强度统计与链接 | 0.110 | 0.117 |
| 本模块总用时，含文件读写 | 4.293 | 2.895 |
| 本模块 PyTorch 分配峰值，十进制 GB | 1.82 | 1.63 |

两例在同一进程内依次执行。总用时还包括读入体积、强度界面统计、最终压缩和写盘。没有独立的原软件同机单步计时。原始 T1w 准入、整例运行时间及脑图见[完整扩展模式对照](MESH_EXTENDED.md)。

## 6. 更新记录

| 版本 | 实测和变化 |
| --- | --- |
| v11 | 自交检查图在两例上均为空，未生成修复前体积网格，未报告孔洞数。 |
| v12 | 增加 26 个表面目录输出，改由修复前体积生成缺陷图。固定 v11 上游时，双例孔洞总数为 23 和 5，原软件为 45 和 25。 |
| v14 | 900 轮快速球面平均，三例缺陷体积平均 Dice 为 0.4783。 |
| v16 | 使用 1,100 轮快速球面平均和白质连通性复核。允许配准前生成缺陷图并推迟球面链接，固定 v14 上游时平均 Dice 为 0.5385。 |
| v17 | 调整上游的灰白质边界分类，三例缺陷定位均有改善，固定 v16 上游时平均 Dice 为 0.5954。 |

## 7. 代码和参考文献

- FNIT 的 [CUDA 拓扑模块](../../src/fnit/recon_all/mesh_topology_gpu.py)、[统计模块](../../src/fnit/recon_all/mesh_stats_gpu.py)、[四边形提取](../../src/fnit/recon_all/tessellate_gpu.py)、[边界和邻域规则](../../src/fnit/recon_all/topology_preflight_python.py)、[灰白质强度算法](../../src/fnit/recon_all/autodet_gwstats_python.py)与[回归测试](../../tests/recon_all/test_mesh_topology_gpu.py)。
- FreeSurfer 8.2.0 的 [recon-all](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/scripts/recon-all#L3545-L3890)、[曲率路径](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/scripts/recon-all#L4086-L4104)、[defect2seg](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/scripts/defect2seg)和[点集转换](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/mris_defects_pointset/mris_defects_pointset.cpp#L55-L118)。
- Fischl B. [FreeSurfer](https://doi.org/10.1016/j.neuroimage.2012.01.021). NeuroImage, 2012, 62, 774–781.
