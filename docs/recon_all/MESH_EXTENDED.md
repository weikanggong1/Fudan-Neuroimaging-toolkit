# 单卡 T1w 网格重建的步骤与对照

**2026-12-21**　[网格修复与皮层厚度](MESH_THICKNESS.md)给出默认 T1w 入口的局部回退、边界校正、标准十人配对和跨扫描仪复测结果。

**2026-12-16**　[个体球面、图谱配准与 fMRI 网络分区](SPHERE_MSHBM.md)给出了新算法和配对验证。

**2026-12-15**　[`FNIT_recon_all`](README.md) 默认在单卡上完成 261 项重建。[同一人的 H200 复测](../../validation/standard/expanded/mesh_default/README.md)中，直接运行默认命令用时 81.707 秒，早先含系统调用跟踪的候选用时 99.055 秒。两次 DK 68 区体积宏 Dice 均为 0.868745。下文保留各次网格算法更新时的历史对照，复现当前版本时按第 2、3 节调用。

**2026-12-14** [新一轮十例配对及脑图](MESH_PRECISION_1214.md)。同一批 ds000030、ds000114 各 5 人，网格流程从 9 人通过质控提高到 10 人。新版命令行中位数 98.73 秒。旧版和新版都通过的 9 人中，低信号合并 Dice 从 0.4667 升至 0.6077，召回率下降。

**2026-12-14** [前版 DK 68 区、源码核对与十人对照](MESH_DK68.md)。单卡 H200 的网格重建有 10/10 人低于 300 秒，中位数 97.28 秒，配对加速比中位数 38.22×。68 区宏 Dice 中位数从 0.873744 升至 0.879689，0/10 人达到 0.99。[前版与第 9 人重试记录](MESH_SOURCE_VALIDATION.md)单独保留。有序拓扑路线的旧记录见[版本存档](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/blob/a1e66d96f56bfe487965e641d14c519974f30aba/docs/recon_all/README.md)。

2026-12-14 更新了软脑膜面定位和初始表面的局部修复。[查看两例同机独立对照](#pial-retest)。

## 1. 功能与范围

`FNIT_recon_all` 把一幅 T1w 转换为结构像、分割、空间变换、双侧表面、分区和形态学统计，核对[单 T1w 科研清单](../../src/fnit/recon_all/mesh_outputs.py)的 261 项。精细分区、拓扑缺陷和低信号小区域仍有误差。下文 v18 在单张 H200 上完成三例分别用时 108.161、105.498 和 114.196 秒。

早期 v18 以三例 FreeSurfer 8.2.0 结果中的科研文件为对照。原版目录共 350 项，其中 64 个 touch 标记、19 个 scripts 文件和 6 个 MRI 日志属于运行记录。FNIT 保留自己的日志，不生成原版完成凭据。v11 在[原有 138 项](../../src/fnit/recon_all/expected_outputs.py)之外已写出另外 8 个同名科研文件，v14 补齐其余 115 项。路径齐全和算法一致性分别评估。

```mermaid
flowchart TD
    A[单次 T1w] --> B[1 mm LIA 构像]
    B --> C[SynthSeg]
    C --> U[去颅骨 偏场校正 GCA 拟合与归一化]
    U --> V[胼胝体五分区]
    V --> D[白质脊线与去噪]
    D --> E[MNI 仿射与非线性配准 正逆位移场]
    D --> F[辅助组织分割和表面定位掩膜]
    B --> G[体积分区与双侧 ico7 网格变形]
    G --> H[预备皮层带]
    V --> H
    H --> I[白质编辑 边界连通性复核与半球填充]
    F --> I
    I --> P[修复前网格 缺陷和孔洞测量]
    P --> O
    I --> J[沿法向精修白质面和软脑膜面]
    G --> J
    P --> R[复核深部缺陷 同时平滑两层表面]
    J --> R
    R --> W[体积网络 DK 初始分区]
    R --> L[厚度 面积 曲率 沟深和膨胀面]
    W --> M[多尺度球面配准]
    L --> M
    M --> X[皮层范围与 DK 图谱分类]
    X --> K[皮层带 低信号修订 DK 与白质分区]
    K --> Q[双向标签投影]
    Q --> N[DKT Destrieux BA 和 VPNL]
    N --> O[标签 体积和分区统计]
    K --> O
```

运行时只给定原始 T1w、固定图谱模板、权重和空的输出目录。所有被试中间文件均由本次 FNIT 计算生成。重建不启动 FreeSurfer、FSL 等外部影像程序，也不读取任何被试的 FreeSurfer 分析文件。固定资源含 fsaverage 公共球面和标签、GCA 与 GCS 群体图谱、MNI 模板和预训练网络。nibabel 的 freesurfer 子模块只负责文件格式读写。原版结果由独立进程在该例重建完成后读取。运行记录与检查范围见[文件及进程审计](MESH_NATIVE_AUDIT.md)。

网络、滤波、形变、逆场散射、网格优化和标签计算在 CUDA 上执行。CPU 负责 Python 调度、文件压缩与读写、图谱记录解码、有限值与几何检查、小型矩阵及部分统计汇总。离线评估另行执行。默认使用 FP32 和 TF32，数值敏感的网络沿用 FNIT 的 FP32 设置，部分几何与有序归约使用 FP64。未启用 FP16 或 BF16。

## 2. 资源、Python 调用和输出

沿用[主页的 Conda 环境](../../README.md)，使用 Linux、CUDA PyTorch 和兼容的 Triton。下载前核对[原作者模型条款](MESH_GPU.md)及 [FreeSurfer 许可](../../licenses/FreeSurfer.txt)。网格及体积网络限非商业学术研究。项目代码不包含这些模型或原始扫描。

```bash
# 优先从 FNIT 固定 Release 获取 SynthSeg、辅助网络、图谱与模板
fnit-setup-weights --model synthseg --dest /data/weights
python -m fnit.recon_all.mesh_extended_gpu /data/weights --download
# 从原作者的固定版本获取两套网络和网格资源
python -m fnit.recon_all.mesh_assets /data/mesh --download
# 去掉 --download 仅核对本地资源
python -m fnit.recon_all.mesh_extended_gpu /data/weights
python -m fnit.recon_all.mesh_assets /data/mesh
```

两条安装命令的目录参数分别是 FNIT 资源根目录和外置网格资源目录。`--download` 允许下载。重建本身离线核验 116 个文件的字节数和 SHA-256，含 4 个外置文件、4 个 SynthSeg 文件和 108 个扩展文件。v17 起增加两侧 [DK 群体图谱](MESH_DK_GPU.md)，共 37,452,879 字节。见 [FNIT assets-v1](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/releases/tag/assets-v1)、[扩展清单](../../src/fnit/recon_all/mesh_extended_gpu.py)和[本次校验值](../../validation/recon_all/optimizations/20261213_h200_dice/asset-sha256.json)。

```python
from pathlib import Path
from fnit import FNIT_recon_all

reconstruction_report = FNIT_recon_all(
    t1=Path("/data/sub-06_ses-test_T1w.nii.gz"),  # 单例、单帧、带空间信息的三维结构像
    subject_dir=Path("/data/fnit/sub-06"),        # 新建或空目录，每次运行单独保存
    assets_dir=Path("/data/mesh"),               # 原作者发布的网络和网格资源
    weights_dir=Path("/data/weights"),           # FNIT 权重及模板，须显式提供根目录
    device="cuda:0",                             # CUDA 可见设备中的逻辑编号，必须显式带编号
    threads=4,                                   # 每例 CPU 线程预算
)
print(reconstruction_report["total_seconds"], reconstruction_report["extended_output_validation"]["missing"])
print(reconstruction_report["mesh_validation"]["status"], reconstruction_report["limitations"])
```

以三维 NIfTI-1 T1w（.nii 或 .nii.gz，float32，斜率 1、截距 0，有效 sform，空间单位 mm，时间单位 sec、msec 或 usec）为输入，需能构像为 256 × 256 × 256 的 1 mm LIA 网格。大视野构像结果超出该尺寸时停止。未验证多时间点、额外 T2w、人工修订或病变样本。

| 子目录 | 主要结果及解释 |
| --- | --- |
| `mri/` | `orig/001.mgz`、`rawavg.mgz` 和 `orig.mgz` 保存输入与构像。[结构预处理](MESH_ANATOMY_GPU.md)生成去颅骨、校正、归一化、六帧控制点、脑掩膜和去噪影像。[辅助分割](MESH_AUX_GPU.md)生成内嗅区白质、硬脑膜、静脉窦及定位掩膜。 |
| `mri/transforms/` | [原始网格、胼胝体、Talairach、GCA 和 MNI 变换](MESH_TRANSFORMS_GPU.md)，包括 LTA 和 XFM。另写 `mri/rawavg2orig.lta` 和白质分割阈值 `mri/segment.dat`。子目录 `synthmorph.1.0mm.1.0mm` 包含检查图、目标网格正场与个体网格[逆场](MESH_INVERSE_GPU.md)。NIfTI 位移为 `X × Y × Z × 1 × 3`，最后三分量为 scanner RAS 毫米。 |
| `mri/` 中的组织与脑区 | [白质与半球填充](MESH_WM_GPU.md)、[定位图](MESH_PLACEMENT_GPU.md)、[皮层带](MESH_RIBBON_GPU.md)、[低信号修订](MESH_HYPOS_GPU.md)、`aseg`、三种 `aparc*+aseg` 和 `wmparc`。白质步骤使用初始网格生成的临时皮层带，最终 `ribbon.mgz` 由精修后网格重新生成。 |
| `surf/` | 最终面左右各 163,842 顶点、327,680 三角形。白质面和软脑膜面使用 tkReg RAS 毫米。另存膨胀面、半径 100 的两种球面、逐顶点厚度、面积、体积、沟深、曲率和 Jacobian。[修复前白质面](MESH_TOPOLOGY_GPU.md)使用单独的体素网格，顶点数随解剖结构变化。另有缺陷标签、边界、凸包、点集和灰白质强度阈值。 |
| `label/` | 每侧 DK、Destrieux、DKT、BA、阈值 BA 和 VPNL 共六组 `.annot`。[表面标签与色表](MESH_LABELS_GPU.md)包括 72 个图谱标签、左右各 3 个个体掩膜和 5 份色表。 |
| `stats/` | 每侧八个表，另有七个全局文件。包括 DK 34 区、DKT 31 区、Destrieux 74 区及 BA 14 区、[灰白质对比和曲率统计](MESH_MORE_METRICS_GPU.md)、[体积统计](MESH_STATS_GPU.md)等。面积以 mm²、体积以 mm³、厚度以 mm 计。 |
| `mesh_report.json` | 记录资源哈希、分步用时、显存峰值、网格质控、近似步骤和缺失文件。 |
| `fnit-native-free-run.json` | 记录公开入口状态、计时、线程、程序调用和路径清单，解释见[运行报告](README.md#outputs)。 |

科研清单按目录计为 mri 53、surf 90、label 95、stats 23 项。诊断报告、工作文件及 FNIT 日志另计。左右侧各自的 `white.H`、`white.K`、`fsaverage.sphere.reg` 为同目录相对链接，指向 `white.preaparc.H`、`white.preaparc.K`、`sphere.reg`。

`mesh_report.json` 的 `expected_count` 为 261。`all_paths_present` 检查文件存在且非空，`screen_pass` 只反映同侧相交筛查。CLI 在缺少输出或筛查失败时以非零状态退出。即便两项通过，`complete_recon_all` 仍为 `false`，避免下游误认为已验证原算法等效。

### 表面与图谱子步骤

先准备初始面，再调用 [run_topology](MESH_TOPOLOGY_GPU.md) 生成修复前网格和缺陷图。传入 `defer_sphere_alias=True` 时两条配准球面链接推迟到配准完成后创建。随后精修两层表面，结合缺陷位置修复深陷区，执行[分区与球面配准](MESH_ATLAS_REFINEMENT_GPU.md)。

推荐通过上面的 `FNIT_recon_all` 使用。下表列出开发者单步复核时的输入。各步的 `root` 均为同一被试的临时工作目录，步骤会写入相应的 `surf`、`label`、`mri` 或 `stats` 文件。复核时请单独复制候选目录，保留原始结果与参考目录。

| 子函数 | 其余参数 | 返回内容 |
| --- | --- | --- |
| `prepare_surfaces(root, image, solver, orig, white)` | 参数同下一行。 | 写出初始面、预备白质面及两张曲率图，返回初始面自交计数。 |
| `refine_subject(root, image, solver, orig, white, pial, volume, *, pial_volumes, prepared=None)` | `image` 为构像的 nibabel 图像。`solver` 使用本例的 ico7 拓扑和相交求解器。`orig` 是初始变形面，`white` 和 `pial` 为精修前表面，均为形状 2 × 163842 × 3 的 CUDA FP32 张量，左右依次排列，单位为 tkReg RAS 毫米。`volume` 为 LIA 顺序的 256³ 白质面定位强度张量。`pial_volumes` 为按左、右排列的 2 × 256³ 软脑膜面定位强度张量。`prepared` 默认为 None 时单独做强度精修。扩展模式传入本轮预备面报告并读入本轮填充和缺陷图，启用[局部修复](MESH_HYPOS_GPU.md)。 | 精修后的白质面和软脑膜面、法向步长与初始缺陷报告、同侧相交检查。 |
| `register_spheres(root, assets, weights, device, *, initial_labels=None, curvatures=None)` | `assets` 为网格资源目录，`weights` 为 FNIT 模板根目录，均为 Path。`device` 为当前 CUDA 设备。要求保留原始 ico7 面片顺序、膨胀面、沟深。扩展入口传入左右半球的 DK 体积分区种子 `initial_labels` 和白质面曲率 `curvatures`，每侧 163,842 个 CUDA 值。单独调用时省略两者会从本例标注及曲率文件读取。 | 每侧的三角形翻转计数、局部面积比例、折叠特征相关和用时。写出 `sphere`、`sphere.reg`、`jacobian_white`、`avg_curv`。 |
| [`classify_subject(root, weights, initial, geometry, names)`](MESH_DK_GPU.md) | `initial` 为体积分区种子，`geometry` 为两侧表面测量结果，`names` 为 DK 色表名称。 | 返回两侧分区张量和皮层范围、顶点变化数与耗时。调用方统一导出 DK 标注、皮层标签和统计。 |
| `run_atlases(root, weights, device)` | 目录与设备同上。需要配准球面、白质面、软脑膜面、皮层掩膜、厚度、`smoothwm`、`H.aparc.annot`、72 份投影标签和 `aseg.mgz`。 | 每个图谱的非零顶点数、统计行数和每侧时间。写出五种标注、四类分区表和两种多图谱体积。 |

## 3. 命令行调用

```bash
# 与 Python 示例二选一。同一目录不能重复使用
time FNIT_recon_all /data/sub-06_ses-test_T1w.nii.gz /data/fnit/sub-06 \
  --assets-dir /data/mesh --weights-dir /data/weights --device cuda:0 --threads 4

# 下列评估命令在仓库根目录执行，不参与重建
candidate_directory=/data/fnit/sub-06
reference_directory=/data/fs/sub-06
python tools/audit_mesh_compat.py "$candidate_directory" "$reference_directory" /data/06-compat.json
python tools/evaluate_recon_gpu.py --candidate "$candidate_directory" --reference "$reference_directory" \
  --output /data/06.json --figure /data/06.png
python tools/compare_mesh_anatomy.py "$candidate_directory" "$reference_directory" /data/06-anatomy.json --verify-native --device cpu
python tools/compare_mesh_stats.py "$candidate_directory" "$reference_directory" /data/06-stats.json \
  --weights-dir /data/weights
python tools/compare_mesh_more_metrics.py --candidate "$candidate_directory" --reference "$reference_directory" \
  --output /data/06-more.json
```

重建命令的两个位置参数依次是 T1w 和输出目录，其他选项与 Python 参数一一对应。评估程序接收同次扫描的候选目录、独立参考目录和 JSON 输出文件。`--figure` 可选，用于生成脑图。`--weights-dir` 为统计复核提供原始查找表。逐文件审计检查文件归属、格式、几何、有限值、统计行、色表和变换类型。两侧原始采集体素必须相同，构像差异单列。解剖对照默认要求构像完全一致，`--verify-native` 校验两份原始输入并允许同网格构像最多相差 1 个灰度级，`--device cpu` 选择离线评估设备。用未占用的输出文件名。

## 4. 对应原软件

```bash
# 独立的 FreeSurfer 参考环境
export SUBJECTS_DIR=/data/fs
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1
recon-all -s sub-06 -i /data/sub-06_ses-test_T1w.nii.gz -all -openmp 4 -seed 1234
```

本次复用相同输入的 FreeSurfer 8.2.0 历史结果。三份 T1w 与对应参考记录的 SHA-256 一致，783 份科研文件均按来源清单校验。重建只读取原始扫描与固定模型资源，参考目录用于事后比较。

## 5. 速度和精度

<a id="pial-retest"></a>

### 软脑膜面精修的强度图

扩展网格模式原先在两轮法线采样中都使用白质面定位图。这会将软脑膜面附近的非白质亮区清零，改变局部灰质与脑脊液的强度差。修复后，两种表面共用白质限幅图和亮区掩膜。白质面保留原处理。软脑膜面按完整流程的 `prepare_placement_volume(surface="pial")` 规则，把亮区核心设为 255，边界设为各半球自产的 `autodet.gw.stats.{lh,rh}.dat` 中的 `MID_GRAY`，按加 0.5 后取整。两轮采样均使用各自的定位图，碰撞检查保持原规则。

用公开 ds000114 1.0.2 的两例 ses-test 数据，在 CPU 上复核 v18 已保存的 `brain.finalsurfs`、`wm` 和最终软脑膜面。双侧各 163842 个顶点，沿每个顶点的法线按 −1、−0.5、0、0.5、1 mm 做三线性采样。表中受影响的顶点指至少一处采样的绝对强度变化超过 0.0001。

| 被试 | 每侧定位图改变的体素 | 左侧受影响顶点 | 右侧受影响顶点 | 修复后与完整流程软脑膜定位图不一致的体素 |
| --- | ---: | ---: | ---: | ---: |
| sub-04 | 26213 | 65 | 211 | 0 |
| sub-05 | 13370 | 125 | 303 | 0 |

两例原白质面定位图均与完整流程的同输入结果逐体素一致。这次复核固定了表面坐标，仅验证定位图处理和局部采样影响。以下另列从原始 T1w 开始的测量。

### 2026-12-14 独立原版对照与右半球局部修复

使用 ds000114 1.0.2 的 ses-test 单帧 T1w。命令行见上文。两例对照均为同机 FreeSurfer 8.2.0 的 `recon-all -i "$T1" -s "$subject" -sd "$SUBJECTS_DIR" -all -openmp 4 -gpu`。原版两项 Synth 步骤经 H200 进程采样验证，整条原版包含 CPU 计算。FNIT 使用独立 PyTorch 进程，核对输入摘要和 116 项资源，运行时只从原始 T1w 和模型资源重建。墙钟从启动至退出，含质控，不含等卡、事后评分或系统调用跟踪。主机共享且分时运行，使用的卡与缓存条件不同。耗时比只说明两套不同算法在这两次测量中的用时差异。

| 被试及处理 | 原版秒 | FNIT 秒 | 比值 | aseg 宏 Dice | aparc+aseg 宏 Dice | wmparc 宏 Dice | 68 区厚度 MAE (mm) | 软脑膜面均距 (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 01 原采样 | 3700.31 | 103.67 | 35.69× | 0.9950002 | 0.9118312 | 0.8950647 | 0.084838 | 0.448311 |
| 01 分面采样 | 3700.31 | 70.42 | 52.54× | 0.9950001 | 0.9118723 | 0.8951081 | 0.084868 | 0.448342 |
| 02 分面采样和局部修复 | 3456.25 | 108.37 | 31.89× | 0.9924363 | 0.9166802 | 0.9039724 | 0.088206 | 0.435549 |

两例都生成了 261 项。第 1 例不需要初始网格修复，分面采样后两项分区宏 Dice 略升，aseg 略降，厚度及软脑膜面双向最近邻误差略增。第 1 例的两次执行不能用于单独估算采样修改的速度收益。

第 2 例原实现 95.754 秒、只改采样 135.800 秒，均因右侧交叉退出。四项残留顶点计数依次为 78、104、113、148，表示白质面和软脑膜面互相穿过时各自标记的顶点，以及两张表面各自的自交顶点。原来的初始分离在处理两层穿越时造成折叠，后续将右半球整体还原到同一个不合格网格。现在只在初始分离失败时回到分离前的坐标，同时平滑两层的局部邻域，沿中间面的法线小步校正有向间距。在相交检查覆盖两张完整表面且四项均为零后才接受。第 2 例迭代 17 次，涉及 7745 个顶点位置，最大位移 0.663 mm。最终左右两侧四项均为 0。原始失败保留，不计入成功配对。该筛查未覆盖所有共面接触。

两例属于方法调试。分割按两端非背景标签并集等权，表面取双向最近邻距离。该模式仍标记 `complete_recon_all=false`，不替代完整有序搜索的 138 项验收。首例采样验证、第二例修复验证分别使用对应补丁，之后修正了重试次数的报告，未改变几何计算。

[原始计时和逐项数值汇总](../../validation/recon_all/optimizations/20261214_h200_recon/summary.json) · [碰撞检查](../../src/fnit/recon_all/mesh_collisions_gpu.py)

### 早期三例公开 T1w 的端到端实测

使用 [OpenNeuro ds000114 1.0.2](https://openneuro.org/datasets/ds000114/versions/1.0.2) 的 sub-06、07、08，均为 ses-test。三例都参与开发或误差诊断，不能据此推断外部泛化效果。外部模型的预训练样本是否重叠未知。

[汇总与计时](../../validation/recon_all/optimizations/20261213_h200_dice/summary.json) · [v16 对比](../../validation/recon_all/optimizations/20261213_h200_dice/v16-v18.csv) · [逐项读回](../../validation/recon_all/optimizations/20261213_h200_dice/files.csv) · [运行时审计](../../validation/recon_all/optimizations/20261213_h200_dice/native-audit.json) · [低信号与缺陷计数](../../validation/recon_all/optimizations/20261213_h200_dice/changes.json) · [分步用时](../../validation/recon_all/optimizations/20261213_h200_dice/stages.csv) · [原版 53 个命令](../../validation/recon_all/optimizations/20261213_h200_dice/freesurfer_commands.csv)

- sub-06　[逐文件](../../validation/recon_all/optimizations/20261213_h200_dice/06-compat.json) · [分割和表面](../../validation/recon_all/optimizations/20261213_h200_dice/06.json) · [体积统计](../../validation/recon_all/optimizations/20261213_h200_dice/06-stats.json) · [曲率与灰白质对比](../../validation/recon_all/optimizations/20261213_h200_dice/06-more.json) · [解剖](../../validation/recon_all/optimizations/20261213_h200_dice/06-anatomy.json)
- sub-07　[逐文件](../../validation/recon_all/optimizations/20261213_h200_dice/07-compat.json) · [分割和表面](../../validation/recon_all/optimizations/20261213_h200_dice/07.json) · [体积统计](../../validation/recon_all/optimizations/20261213_h200_dice/07-stats.json) · [曲率与灰白质对比](../../validation/recon_all/optimizations/20261213_h200_dice/07-more.json) · [解剖](../../validation/recon_all/optimizations/20261213_h200_dice/07-anatomy.json)
- sub-08　[逐文件](../../validation/recon_all/optimizations/20261213_h200_dice/08-compat.json) · [分割和表面](../../validation/recon_all/optimizations/20261213_h200_dice/08.json) · [体积统计](../../validation/recon_all/optimizations/20261213_h200_dice/08-stats.json) · [曲率与灰白质对比](../../validation/recon_all/optimizations/20261213_h200_dice/08-more.json) · [解剖](../../validation/recon_all/optimizations/20261213_h200_dice/08-anatomy.json)

### 速度和显存

单张共享 H200，PyTorch 2.10.0a0、CUDA 13.0、Triton 3.6。按 08、06、07 顺序，每例独立进程，从 T1w 开始，使用已有编译缓存。v18 命令行墙钟包含系统调用跟踪、进程启动、116 个资源校验、计算、写盘和内部质控。下载、事后日志解析及原版对照不计入。三例跟踪均未发现读取被试参考结果或运行外部影像软件。历史 FreeSurfer 与 FNIT 环境不同，v16 与 v18 都附加跟踪。限时目标按单例墙钟检查，共享卡、存储和首次编译会影响耗时。

| 计时与显存 | sub-06 | sub-07 | sub-08 |
| --- | ---: | ---: | ---: |
| 原版历史墙钟，秒 | 5735.36 | 6138.30 | 5839.09 |
| v16 命令行墙钟，秒 | 98.606 | 92.748 | 103.713 |
| v18 命令行墙钟，秒 | 108.161 | 105.498 | 114.196 |
| v18 函数内，秒 | 103.553 | 100.835 | 109.636 |
| PyTorch 峰值分配，GB | 15.303 | 15.303 | 15.303 |
| PyTorch 峰值保留，GB | 18.151 | 18.149 | 18.151 |

显存按十进制计，不含其他进程及 CUDA 上下文。另建空 Triton 缓存复跑 sub-06，保留已下载权重，不附加系统调用跟踪，墙钟 119.449 秒。260/261 项结果逐字节一致。唯一不同的 `orig.mgz` 在文件尾记录了另一个输出路径，除变换路径和长度字段外解压内容一致。回归测试 159 项通过，2 项双卡测试在单卡环境跳过。

### 分步用时

FNIT 列为端到端运行中的同步秒数。箭头标出已包含在合计中的子项。原版列来自同名命令历史 FSTIME 记录。原版可多轮调用、嵌套和并行，不能加总得到总墙钟。各步起止点也不完全相同。原版的 mris_ca_label 与 mris_anatomical_stats 为各图谱调用的合计，各列一次。FNIT 结构预处理合计扣除了单列的胼胝体步骤。横线表示无独立可比命令。

| FNIT 阶段（秒） | 06 | 07 | 08 | 原版相关命令（秒） | 06 | 07 | 08 |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 资源与预检查 | 4.950 | 4.508 | 5.007 | — | — | — | — |
| 导入与构像 | 3.174 | 3.215 | 3.624 | mri_convert | 17.42 | 15.62 | 15.81 |
| SynthSeg | 3.459 | 3.054 | 3.205 | mri_synthseg | 147.06 | 154.25 | 153.90 |
| 胼胝体 | 1.326 | 1.216 | 1.166 | mri_cc | 67.68 | 27.75 | 56.00 |
| 结构预处理合计 | 17.567 | 16.761 | 16.190 | — | — | — | — |
| ↳ 去颅骨 | 1.253 | 1.284 | 1.194 | mri_synthstrip | 47.66 | 50.00 | 53.79 |
| ↳ Talairach | 0.808 | 0.819 | 0.819 | rca-talairach | 106.87 | 52.40 | 69.80 |
| ↳ 偏场校正 | 5.996 | 4.499 | 4.237 | mri_nu_correct.mni | 231.14 | 228.06 | 228.27 |
| ↳ T1 与脑掩膜 | 1.899 | 1.959 | 1.777 | mri_normalize | 204.11 | 201.43 | 206.05 |
| ↳ GCA 仿射拟合 | 2.186 | 2.256 | 2.270 | mri_em_register | 157.35 | 176.84 | 155.30 |
| ↳ 强度与控制点 | 3.219 | 3.877 | 3.766 | mri_ca_normalize | 64.15 | 64.38 | 65.75 |
| ↳ 白质脊线 | 1.337 | 1.190 | 1.221 | — | — | — | — |
| ↳ 去噪 | 0.179 | 0.187 | 0.204 | AntsDenoiseImageFs | 40.00 | 31.96 | 36.69 |
| 辅助分割与 MNI 合计 | 22.460 | 22.426 | 24.214 | — | — | — | — |
| ↳ MNI 非线性配准与读写 | 17.297 | 17.678 | 19.257 | fs-synthmorph-reg | 440.34 | 486.97 | 533.99 |
| ↳ 位移场转换 | 3.314 | 3.910 | 3.288 | mri_warp_convert | 18.60 | 18.30 | 14.59 |
| ↳ 逆场及写盘 | 3.719 | 3.833 | 5.334 | mri_ca_register | 87.87 | 95.89 | 91.63 |
| 体积网络 | 0.966 | 0.850 | 0.875 | — | — | — | — |
| 预备面变形与相交检查 | 2.655 | 3.375 | 3.321 | mris_remove_intersection | 8.52 | 25.34 | 8.67 |
| 白质编辑与填充 | 4.185 | 2.678 | 4.000 | mri_fill | 61.95 | 60.81 | 58.56 |
| 变换与阈值导出 | 0.442 | 0.358 | 0.383 | lta_convert | 0.48 | 0.48 | 0.36 |
| 预备表面 | 0.984 | 0.601 | 0.973 | — | — | — | — |
| 修复前网格及缺陷 | 5.376 | 4.651 | 5.217 | mris_fix_topology | 237.67 | 642.04 | 119.99 |
| 表面精修与缺陷修复 | 1.781 | 1.885 | 7.218 | mris_place_surface | 1073.31 | 1059.86 | 1047.46 |
| 双侧 DK 种子和写面 | 0.059 | 0.062 | 0.056 | — | — | — | — |
| 双侧形态学 | 4.255 | 4.139 | 4.229 | — | — | — | — |
| 双侧膨胀与曲率 | 2.541 | 2.521 | 2.761 | mris_inflate | 47.36 | 38.85 | 46.34 |
| 球面配准 | 4.140 | 4.461 | 4.139 | mris_register | 471.81 | 605.24 | 524.36 |
| DK 图谱与解剖掩膜 | 3.716 | 3.864 | 3.808 | mris_ca_label | 66.60 | 57.97 | 68.14 |
| DK 统计与导出 | 0.825 | 0.849 | 0.877 | mris_anatomical_stats | 29.71 | 25.41 | 31.84 |
| 皮层带与分割融合 | 1.778 | 1.848 | 1.706 | mris_volmask | 148.09 | 75.47 | 163.32 |
| 白质分区 | 0.364 | 0.373 | 0.421 | mri_surf2volseg | 167.02 | 141.41 | 188.01 |
| 个体标签投影 | 3.310 | 3.325 | 3.632 | mri_label2label | 324.32 | 267.06 | 315.31 |
| 图谱融合与统计 | 10.171 | 10.477 | 9.269 | — | — | — | — |
| 曲率和灰白质对比 | 2.045 | 2.367 | 2.296 | mris_curvature_stats | 4.44 | 3.88 | 4.71 |
| 体积统计 | 0.996 | 0.940 | 1.016 | mri_segstats | 92.17 | 84.92 | 86.96 |

### 三例平均精度变化

每例先单独计算，再对三例等权平均。体积分割的宏 Dice 把候选和参考出现的非零标签并集作为分母，单边存在的标签计 0。表面分区把候选顶点映射到参考白质面的最近顶点，计算左右半球的宏 Dice 再平均。缺陷图按非零掩膜计算，孔洞数取自修复前网格的 Euler 示性数。

| 三例等权平均 | v16 | v18 | 变化 |
| --- | ---: | ---: | ---: |
| aseg.presurf 体积宏 Dice | 0.99772 | 0.99998 | +0.00226 |
| 胼胝体 5 区宏 Dice | 0.983192 | 0.999863 | +0.016670 |
| aseg 体积宏 Dice | 0.99028 | 0.99302 | +0.00274 |
| aparc+aseg 体积宏 Dice | 0.90181 | 0.91239 | +0.01058 |
| aparc.DKTatlas+aseg 体积宏 Dice | 0.91525 | 0.91667 | +0.00142 |
| aparc.a2009s+aseg 体积宏 Dice | 0.80881 | 0.82155 | +0.01273 |
| wmparc 体积宏 Dice | 0.88053 | 0.89987 | +0.01933 |
| ribbon 体积宏 Dice | 0.95489 | 0.95491 | +0.00002 |
| filled 体积宏 Dice | 0.97767 | 0.98497 | +0.00730 |
| aparc 表面宏 Dice | 0.89551 | 0.91796 | +0.02245 |
| aparc.DKTatlas 表面宏 Dice | 0.91166 | 0.91836 | +0.00671 |
| aparc.a2009s 表面宏 Dice | 0.81069 | 0.82837 | +0.01768 |
| BA_exvivo 表面宏 Dice | 0.82106 | 0.82569 | +0.00463 |
| BA_exvivo.thresh 表面宏 Dice | 0.79629 | 0.79972 | +0.00343 |
| mpm.vpnl 表面宏 Dice | 0.74125 | 0.74409 | +0.00284 |
| wm 掩膜 Dice | 0.97343 | 0.98093 | +0.00750 |
| surface.defects 掩膜 Dice | 0.53864 | 0.59496 | +0.05633 |
| 孔洞数绝对误差 | 15.00 | 13.00 | -2.00 |
| DK 68 区厚度 MAE，mm | 0.09090 | 0.09918 | +0.00828 |
| DK 68 区面积 MAPE，% | 6.731 | 5.772 | -0.959 |

### 哪些标签已接近原版

以下以 0.99 为描述性阈值，只统计候选和参考至少一方出现的标签。每个扫描和标签的组合计一次。多个分区体积共享同一组皮层下标签，不能把各行相加。详细的参考体积、预测体积、交集与两版 Dice 见[逐标签对比](../../validation/recon_all/optimizations/20261213_h200_dice/labels.csv)。某个版本与参考均为空的标签在 CSV 该版本列留空。

| Dice ≥ 0.99 的标签数 / 纳入标签数 | sub-06 | sub-07 | sub-08 | 总计 |
| --- | ---: | ---: | ---: | ---: |
| aseg.presurf | 37 / 37 | 37 / 37 | 37 / 37 | 111 / 111 |
| aseg | 33 / 37 | 34 / 38 | 33 / 38 | 100 / 113 |
| aparc+aseg | 33 / 103 | 34 / 104 | 33 / 104 | 100 / 311 |
| aparc.DKTatlas+aseg | 33 / 97 | 34 / 98 | 33 / 98 | 100 / 293 |
| aparc.a2009s+aseg | 33 / 183 | 34 / 184 | 33 / 184 | 100 / 551 |
| wmparc | 33 / 171 | 33 / 171 | 33 / 171 | 99 / 513 |

### 单独看皮层分区

`aparc*+aseg` 的宏 Dice 包含多个重叠度很高的皮层下结构。为单独评估皮层，以下从三套体积分区中取标签编号 ≥ 1000 的区域，每个脑区等权。体积指标同时受皮层带边界和分区边界影响，表面指标另见上表。

| 仅皮层体积宏 Dice | sub-06 | sub-07 | sub-08 | 三例平均 |
| --- | ---: | ---: | ---: | ---: |
| DK 68 区，v16 | 0.84341 | 0.86332 | 0.85586 | 0.85420 |
| DK 68 区，v18 | 0.86226 | 0.87082 | 0.87330 | 0.86879 |
| DKT 62 区，v16 | 0.86547 | 0.87310 | 0.87361 | 0.87073 |
| DKT 62 区，v18 | 0.86557 | 0.87439 | 0.87398 | 0.87131 |
| Destrieux 148 区，v16 | 0.76004 | 0.76174 | 0.77178 | 0.76452 |
| Destrieux 148 区，v18 | 0.77419 | 0.77694 | 0.78774 | 0.77962 |

### 白质低信号、拓扑及细分区

标签 77 以最终 `aseg.mgz` 统计。sub-06 双方都没有该标签，Dice 无定义。sub-07 原版只有 1 个体素。sub-08 是三例中唯一有较大低信号区域的样本，仍有误标和漏标。该标签不用于诊断。

| 核验项 | sub-06 | sub-07 | sub-08 |
| --- | ---: | ---: | ---: |
| v16 标签 77 预测 / 参考 / 交集 | 0 / 0 / 0 | 1 / 1 / 1 | 125 / 86 / 65 |
| v16 标签 77 Dice | — | 1.0000 | 0.6161 |
| v16 缺陷图 Dice | 0.2987 | 0.6353 | 0.6818 |
| v16 修复前孔洞数 / 原版 | 18 / 45 | 7 / 25 | 9 / 9 |
| v18 标签 77 预测 / 参考 / 交集 | 0 / 0 / 0 | 1 / 1 / 1 | 107 / 86 / 65 |
| v18 标签 77 Dice | — | 1.0000 | 0.6736 |
| v18 缺陷图 Dice | 0.4435 | 0.6382 | 0.7032 |
| v18 修复前孔洞数 / 原版 | 22 / 45 | 10 / 25 | 8 / 9 |
| aparc+aseg，v16 → v18 | 0.89467 → 0.90852 | 0.90946 → 0.91509 | 0.90130 → 0.91356 |
| aparc.DKTatlas+aseg，v16 → v18 | 0.91195 → 0.91349 | 0.91847 → 0.92006 | 0.91532 → 0.91645 |
| aparc.a2009s+aseg，v16 → v18 | 0.80484 → 0.81707 | 0.80769 → 0.82033 | 0.81391 → 0.82724 |

三例使用同一套参数。[胼胝体五区](MESH_CC_GPU.md)改用本次归一化后的强度图，五区宏 Dice 分别为 0.999691 / 1.000000 / 0.999897。原来 `wmparc` 会直接保留标签 77，现按同侧白质面内最近点分区，最终 `aseg` 中仍单独保留白质低信号。

sub-08 右侧有一处深部缺陷，局部修复涉及 361 对顶点，白质面最大位移为 7.14 mm。该例标签 77 的交集保持 65 个体素，误标由 60 降到 42，漏标仍为 21。样本中只有这一例能评价成片低信号的空间重叠。

在中间版本 v17 中，sub-07 的右侧缺陷已在球面上检出。只保留最大皮层连通区时，诊断体积遗漏一片分离区域，Dice 降到 0.37452。v18 只对修复前缺陷投射保留经过解剖排除和形态学筛选的分离区域，见[投射前后比较](../../validation/recon_all/optimizations/20261213_h200_dice/projection.csv)。不修改最终皮层掩膜规则。孔洞个数与缺陷图重叠仍与原版有较大差异。DK 面积 MAPE 下降，但平均厚度误差增大，不能用分区 Dice 推断厚度精度。

![同次 T1w 的原版、v16 和 v18 对照](../../validation/recon_all/optimizations/20261213_h200_dice/changes.png)

三列依次为原版、v16、v18。橙色为标签 77，青色为缺陷图，第三行按 Destrieux 脑区编号着色。前两行选取参考掩膜面积最大的冠状切片，第三行显示中间冠状切片。每行视野相同。[绘图程序](../../tools/plot_mesh_native_comparison.py)在三例重建结束后另行运行。

### 体积、分区和厚度

强度 MAE 以参考非零体素为分母，白质强度图用非零掩膜 Dice。厚度与面积在左右合计 68 个 DK 脑区的统计行配对。MAPE 为各脑区绝对百分比误差的均值。

| 指标 | sub-06 | sub-07 | sub-08 |
| --- | ---: | ---: | ---: |
| 构像差异体素数（共 16,777,216） | 0 | 0 | 2 |
| `synthseg.rca` 宏 Dice | 0.9999998 | 1.0000000 | 1.0000000 |
| `aseg.presurf` 宏 Dice | 1.0000 | 1.0000 | 1.0000 |
| `aseg` 宏 Dice | 0.9954 | 0.9960 | 0.9876 |
| `ribbon` 宏 Dice | 0.9509 | 0.9555 | 0.9583 |
| `filled` 宏 Dice | 0.9827 | 0.9849 | 0.9874 |
| `aparc+aseg` 宏 Dice | 0.9085 | 0.9151 | 0.9136 |
| `aparc.DKTatlas+aseg` 宏 Dice | 0.9135 | 0.9201 | 0.9165 |
| `aparc.a2009s+aseg` 宏 Dice | 0.8171 | 0.8203 | 0.8272 |
| `wmparc` 宏 Dice | 0.8935 | 0.9035 | 0.9026 |
| `wm` 非零掩膜 Dice | 0.9733 | 0.9838 | 0.9857 |
| `ctrl_pts` 非零掩膜 Dice | 0.1730 | 0.1336 | 0.1092 |
| `surface.defects` 非零掩膜 Dice | 0.4435 | 0.6382 | 0.7032 |
| `T1.mgz` 强度 MAE | 0.1948 | 0.0127 | 0.2627 |
| `norm.mgz` 强度 MAE | 0.9442 | 0.5263 | 0.7860 |
| `brain.mgz` 强度 MAE | 0.8513 | 0.6431 | 0.6976 |
| DK 68/68 区厚度 MAE，mm | 0.1183 | 0.1064 | 0.0729 |
| 厚度偏差，FNIT 减原版，mm | 0.0405 | -0.0097 | 0.0151 |
| 单区最大绝对厚度误差，mm | 0.7200 | 0.5650 | 0.3430 |
| DK 68 区面积 MAPE，% | 6.31 | 5.78 | 5.22 |
| BrainSegVol 绝对相对误差，% | 0.142 | 0.149 | 0.130 |
| 原始网格孔洞总数，FNIT / 原版 | 22 / 45 | 10 / 25 | 8 / 9 |
| 双侧皮层带合并前重叠体素数 | 118 | 191 | 232 |

三例 `aseg.presurf.mgz` 中分别有 3、0、1 个体素与原版不同。三例的 `orig/001.mgz`、`rawavg.mgz` 与对应参考逐体素一致，构像网格也一致。sub-08 有 2 个构像体素各相差 1 级。

### 几何与图谱

白质面和软脑膜面报告双向顶点到连续三角面的距离，合并两个方向的顶点。球面与标注使用白质面空间中的最近顶点建立对应。逆场在原版 SynthStrip 非零区另行统计。原版 sub-08 的两份 MNI152 LTA 齐次矩阵右下角偏离 1 约 1.19 × 10⁻⁷。读入参考时容差为两倍 FP32 机器精度，FNIT 导出的容差维持 10⁻⁷。两端原始末行均写入逐文件报告。

| 几何或投影指标 | sub-06 | sub-07 | sub-08 |
| --- | ---: | ---: | ---: |
| lh.white 平均 / P95 / 最大，mm | 0.156 / 0.517 / 5.390 | 0.144 / 0.475 / 6.355 | 0.155 / 0.520 / 8.812 |
| rh.white 平均 / P95 / 最大，mm | 0.175 / 0.603 / 7.846 | 0.155 / 0.528 / 6.284 | 0.145 / 0.494 / 8.032 |
| lh.pial 平均 / P95 / 最大，mm | 0.218 / 0.722 / 3.998 | 0.202 / 0.690 / 5.311 | 0.198 / 0.647 / 7.398 |
| rh.pial 平均 / P95 / 最大，mm | 0.220 / 0.816 / 4.747 | 0.214 / 0.665 / 4.849 | 0.199 / 0.633 / 5.975 |
| 配准球面角误差，左 / 右，度 | 2.751 / 2.565 | 2.495 / 2.756 | 2.496 / 2.484 |
| aparc 投影宏 Dice，左 / 右 | 0.9176 / 0.9114 | 0.9222 / 0.9230 | 0.9188 / 0.9147 |
| aparc.DKTatlas 投影宏 Dice，左 / 右 | 0.9125 / 0.9190 | 0.9231 / 0.9228 | 0.9140 / 0.9187 |
| aparc.a2009s 投影宏 Dice，左 / 右 | 0.8115 / 0.8360 | 0.8347 / 0.8192 | 0.8318 / 0.8371 |
| BA_exvivo 投影宏 Dice，左 / 右 | 0.8026 / 0.8405 | 0.8396 / 0.8284 | 0.8453 / 0.7978 |
| BA_exvivo.thresh 投影宏 Dice，左 / 右 | 0.7903 / 0.7927 | 0.8091 / 0.7947 | 0.8307 / 0.7808 |
| mpm.vpnl 投影宏 Dice，左 / 右 | 0.6785 / 0.7550 | 0.7868 / 0.7526 | 0.7828 / 0.7089 |
| MNI 逆场脑内平均 / P95 / 最大，mm | 0.095 / 0.252 / 2.274 | 0.080 / 0.273 / 1.985 | 0.140 / 0.390 / 3.877 |
| MNI 逆场全网格平均 / P95 / 最大，mm | 1.382 / 5.409 / 69.242 | 0.909 / 3.887 / 90.069 | 0.632 / 2.128 / 20.603 |

### 结果解读

- [表面精修](../../src/fnit/recon_all/mesh_refinement_gpu.py)第一轮在法向 ±0.5 mm 内按梯度和强度移动顶点。第二轮增加 ±1 mm 采样，按灰白质过渡的不对称性及软脑膜面强度残差修正。两轮均复查相交。局部平滑后若仍有相交，两层表面同时恢复上一轮的局部顶点，逐步扩大范围并重查整面。极端情况下回退整侧并再检查。两轮结束后在[深部缺陷](MESH_HYPOS_GPU.md)周围执行局部修复并复查整面。
- 三例 12 张最终白质面与软脑膜面的独立几何复核均无正长度自交，6 对同侧表面均无互穿，个体球面和配准球面均未发现翻转。检查不能排除共面接触、左右半球相交或解剖偏差。修复前网格从体积分割独立提取，缺陷区域采用近似算法。三个孔洞字段已写入 `aseg.stats`，对同一张修复前网格复算 Euler 示性数一致。候选与原版使用不同网格，孔洞数差距仍大。
- [球面配准](../../src/fnit/recon_all/mesh_sphere_gpu.py)联合沟深、膨胀面和白质面的两组曲率、初始 DK 分区和局部应变，从 ico2 至 ico6 优化，再插值至 ico7。法向和球面梯度使用有序归约。配准完成后在解剖掩膜内细化 [DK 分区](MESH_DK_GPU.md)。[其他图谱](MESH_ATLAS_REFINEMENT_GPU.md)读取 GCS 先验和曲率模型，根据个体 DK 分区校正 DKT 先验并以同步邻域投票近似串行更新。标签投影已修复模板与个体顶点数不同的问题。两边的顶点序号不能直接对应。
- [归一化](MESH_ANATOMY_GPU.md)使用 GCA 先验、局部均匀性和区域峰值，控制点位置与原版重叠有限。图像平均误差不代表控制点等效。单 T1w 无手工编辑时，同一被试的 `pial.T1` 和 `pial` 相同，自动填充和最终填充相同。

![sub-06 同次 T1w 的 FNIT 与原版表面和分割比较](../../validation/recon_all/optimizations/20261213_h200_dice/06.png)

![sub-07 同次 T1w 的 FNIT 与原版表面和分割比较](../../validation/recon_all/optimizations/20261213_h200_dice/07.png)

![sub-08 同次 T1w 的 FNIT 与原版表面和分割比较](../../validation/recon_all/optimizations/20261213_h200_dice/08.png)

## 6. 更新与比较记录

| 版本 | 本次改动 | 06 / 07 CLI 秒 | 06 / 07 DK 厚度 MAE，mm |
| --- | --- | ---: | ---: |
| [v6](MESH_GPU.md) | 早期 61 项 | 21.290 / 22.054 | 0.1399 / 0.1124 |
| v7 | 增加 77 项，原有 CPU 有序散射 | 91.645 / 98.013 | 0.1030 / 0.1178 |
| v8 | GPU 有序散射、辅助分割、稠密 RAS 转换及强度精修 | 88.082 / 82.050 | 0.0980 / 0.1189 |
| v9 | 调整两层边界的强度响应，记录逆场子步骤 | 78.482 / 83.263 | 0.1000 / 0.1073 |
| [v11](../../validation/recon_all/optimizations/20261213_h200_mesh/summary.json) | 固定表面累加顺序，显式双线性球面插值 | 95.950 / 85.853 | 0.1000 / 0.1073 |
| v12 | 补齐网格、标签、统计与变换，引入 GCA | 96.347 / 94.602 | 0.0936 / 0.1046 |
| v13 | 白质脊线、强度保护和二轮精修。08 相交检查失败 | 98.319 / 84.827 | 0.0936 / 0.1043 |
| [v14](../../validation/recon_all/optimizations/20261213_h200_compat/summary.json) | 相交局部回退和全表面复查，三例均通过 | 68.573 / 67.405 | 0.0936 / 0.1043 |
| v15 | 深部缺陷修复、分区修整与逆场并行压缩 | 70.732 / 65.771 | 0.0936 / 0.1043 |
| [v16](../../validation/recon_all/optimizations/20261213_h200_native/summary.json) | 加入连续白质边界复核 | 98.606 / 92.748 | 0.0936 / 0.1043 |
| v17 | 归一化后胼胝体分区、白质分类、DK 再分区及低信号边界复核 | 110.650 / 103.001 | 0.1183 / 0.1064 |
| v18 | 局部缺陷投射保留分离区域，降低逆场编译开销 | 108.161 / 105.498 | 0.1183 / 0.1064 |

sub-08 在 v17、v18 分别用时 98.955、114.196 秒。空 Triton 缓存复跑 sub-06 时，v17 用时 124.003 秒，v18 用时 119.449 秒。逆场填充和平滑从 15.922 秒变为 2.585 秒。三例逆场与 v16 解压后的 SHA-256 相同。不同次运行受集群负载影响。

sub-08 从 v14 至 v16 的端到端用时分别为 68.714、79.821 和 103.713 秒，v15 和 v16 均启用外部跟踪。v16 在三例的原始 T1w 上完整复跑，各例均使用同一套参数。

同样的两例从 v11 至 v14，Destrieux 体积分区宏 Dice 从 0.7845 / 0.7913 提高到 0.8039 / 0.8085，脑组织强度 MAE 从 1.089 / 1.046 降至 0.851 / 0.643。sub-06 的填充图 Dice 从 0.9779 降至 0.9766，白质非零掩膜 Dice 从 0.9681 降至 0.9669。v13 至 v14 两例未触发回退，不能将计时差全部归因于算法修改。v13 的 sub-08 用时 99.593 秒后带错误退出，未计入成功时间。v14 全部从 T1w 重新运行。

前两例用于开发。v9 用同一套参数处理两例，未使用针对单例的标签校正。v8 到 v9 的第二例厚度误差下降，第一例小幅上升。更早的[完整 FNIT 路线](../../validation/recon_all/optimizations/20261016_accelerator-a-1_cbaffa_two_case/README.md)在相同扫描上分别为 0.0182 和 0.0326 mm。快速模式尚未达到这一精度。

## 7. 数据、方法与原实现

- [公开数据与许可](https://raw.githubusercontent.com/OpenNeuroDatasets/ds000114/1.0.2/dataset_description.json)，[模型、网格与原始出处](MESH_GPU.md)。
- Fischl B. FreeSurfer. *NeuroImage*, 2012. [论文](https://doi.org/10.1016/j.neuroimage.2012.01.021)，[固定版本 recon-all](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/scripts/recon-all)。
- Fischl B 等. High-resolution intersubject averaging and a coordinate system for the cortical surface. *Human Brain Mapping*, 1999. [球面配准实现](https://github.com/freesurfer/freesurfer/tree/d932c45b7941662ea380a05efef580568b98d41a/mris_register)，[分区实现](https://github.com/freesurfer/freesurfer/tree/d932c45b7941662ea380a05efef580568b98d41a/mris_ca_label)。
- Fischl B, Dale AM. Measuring the thickness of the human cerebral cortex from magnetic resonance images. *PNAS*, 2000. [厚度测量](https://doi.org/10.1073/pnas.200033797)，[表面定位实现](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/mris_make_surfaces/mris_place_surface.cpp)。
- [FNIT 重建入口](../../src/fnit/recon_all/native_free.py)、[网格计算](../../src/fnit/recon_all/mesh_recon_gpu.py)，[逐文件核验](../../tools/audit_mesh_compat.py)，[独立表面与体积评估](../../tools/evaluate_recon_gpu.py)。
