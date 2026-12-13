# 单卡 T1w 重建扩展模式

## 1. 功能与范围

`fnit-recon-all-mesh --extended` 把一幅 T1w 转换为结构像、分割、空间变换、双侧表面、分区和形态学统计。单张 H200 完成三例分别用时 98.606、92.748 和 103.713 秒。每例读回[单 T1w 科研清单](../../src/fnit/recon_all/mesh_outputs.py)的 261 项。精细分区、拓扑缺陷和低信号小区域仍有误差。原有[完整流程](README.md)与[默认 61 项模式](MESH_GPU.md)均可单独使用。

以三例 FreeSurfer 8.2.0 结果中的科研文件为对照。原版目录共 350 项，其中 64 个 touch 标记、19 个 scripts 文件和 6 个 MRI 日志属于运行记录。FNIT 保留自己的日志，不生成原版完成凭据。v11 在[原有 138 项](../../src/fnit/recon_all/expected_outputs.py)之外已写出另外 8 个同名科研文件，v14 补齐其余 115 项。路径齐全和算法一致性分别评估。

```mermaid
flowchart TD
    A[单次 T1w] --> B[1 mm LIA 构像]
    B --> C[SynthSeg 与胼胝体分区]
    C --> D[去颅骨 偏场校正 GCA 拟合与归一化 白质脊线 去噪]
    D --> E[MNI 仿射与非线性配准 正逆位移场]
    D --> F[辅助组织分割和表面定位掩膜]
    B --> G[体积分区与双侧 ico7 网格变形]
    G --> H[预备皮层带]
    C --> H
    H --> I[白质编辑 边界连通性复核与半球填充]
    F --> I
    I --> P[修复前网格 缺陷和孔洞测量]
    P --> O
    I --> J[沿法向精修白质面和软脑膜面]
    G --> J
    P --> R[复核深部缺陷 同时平滑两层表面]
    J --> R
    R --> K[皮层带 低信号修订 DK 与白质分区]
    R --> L[厚度 面积 曲率 沟深和膨胀面]
    K --> M[多尺度球面配准]
    L --> M
    M --> Q[双向标签投影]
    Q --> N[DKT Destrieux BA 和 VPNL]
    N --> O[标签 体积和分区统计]
    K --> O
```

运行时只给定原始 T1w、固定图谱模板、权重和空的输出目录。所有被试中间文件均由本次 FNIT 计算生成。重建不启动 FreeSurfer、FSL 等外部影像程序，也不读取任何被试的 FreeSurfer 分析文件。固定资源含 fsaverage 公共球面和标签、GCA 与 GCS 群体图谱、MNI 模板和预训练网络。nibabel 的 freesurfer 子模块只负责文件格式读写。原版结果由独立进程在该例重建完成后读取。运行记录与检查范围见[文件及进程审计](MESH_NATIVE_AUDIT.md)。

网络、滤波、形变、逆场散射、网格优化和标签计算在 CUDA 上执行。CPU 负责 Python 调度、文件压缩与读写、图谱记录解码、有限值与几何检查、小型矩阵及部分统计汇总。离线评估另行执行。默认使用 FP32 和 TF32，数值敏感的网络沿用 FNIT 的 FP32 设置，部分几何与有序归约使用 FP64。未启用 FP16 或 BF16。

## 2. 资源、Python 调用和输出

沿用[主页的 Conda 环境](../../README.md)，使用 Linux、CUDA PyTorch 和兼容的 Triton。下载前核对[原作者模型条款](MESH_GPU.md)及 [FreeSurfer 许可](../../licenses/FreeSurfer.txt)。网格及体积网络限非商业学术研究。项目代码不包含这些模型或原始扫描。

```bash
# 从 FNIT 固定 Release 获取 SynthSeg、辅助网络、图谱与模板
fnit-setup-weights --model synthseg --dest /data/weights
python -m fnit.recon_all.mesh_extended_gpu /data/weights --download
# 从原作者的固定版本获取两套网络和网格资源
python -m fnit.recon_all.mesh_assets /data/mesh --download
# 去掉 --download 仅核对本地资源
python -m fnit.recon_all.mesh_extended_gpu /data/weights
python -m fnit.recon_all.mesh_assets /data/mesh
```

两条安装命令的目录参数分别是 FNIT 资源根目录和外置网格资源目录。`--download` 允许下载。重建本身离线核验 114 个文件的字节数和 SHA-256，含 4 个外置文件、4 个 SynthSeg 文件和 106 个扩展文件。新增的 `average/RB_all_2020-01-02.gca` 大小为 71,651,552 字节。见 [FNIT assets-v1](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/releases/tag/assets-v1)、[扩展清单](../../src/fnit/recon_all/mesh_extended_gpu.py)和[本次校验值](../../validation/recon_all/optimizations/20261213_h200_native/asset-sha256.json)。

```python
from pathlib import Path
from fnit.recon_all.mesh_recon_gpu import run_mesh_recon

reconstruction_report = run_mesh_recon(
    t1=Path("/data/sub-06_ses-test_T1w.nii.gz"),  # 单例、单帧、带空间信息的三维结构像
    subject_dir=Path("/data/fnit/sub-06"),        # 新建或空目录，每次运行单独保存
    assets_dir=Path("/data/mesh"),               # 原作者发布的网络和网格资源
    weights_dir=Path("/data/weights"),           # FNIT 权重及模板，省略时沿用 assets_dir
    device="cuda:0",                             # CUDA 可见设备中的逻辑编号，必须显式带编号
    extended=True,                               # 默认 False 生成 61 项，True 增加 200 项
)
print(reconstruction_report["total_seconds"], reconstruction_report["missing"])
print(reconstruction_report["screen_pass"], reconstruction_report["limitations"])
```

以三维 NIfTI-1 T1w（.nii 或 .nii.gz，float32，斜率 1、截距 0，有效 sform）为输入，需能构像为 256 × 256 × 256 的 1 mm LIA 网格。大视野构像结果超出该尺寸时停止。未验证多时间点、额外 T2w、人工修订或病变样本。

| 子目录 | 主要结果及解释 |
| --- | --- |
| `mri/` | `orig/001.mgz`、`rawavg.mgz` 和 `orig.mgz` 保存输入与构像。[结构预处理](MESH_ANATOMY_GPU.md)生成去颅骨、校正、归一化、六帧控制点、脑掩膜和去噪影像。[辅助分割](MESH_AUX_GPU.md)生成内嗅区白质、硬脑膜、静脉窦及定位掩膜。 |
| `mri/transforms/` | [原始网格、胼胝体、Talairach、GCA 和 MNI 变换](MESH_TRANSFORMS_GPU.md)，包括 LTA 和 XFM。另写 `mri/rawavg2orig.lta` 和白质分割阈值 `mri/segment.dat`。子目录 `synthmorph.1.0mm.1.0mm` 包含检查图、目标网格正场与个体网格[逆场](MESH_INVERSE_GPU.md)。NIfTI 位移为 `X × Y × Z × 1 × 3`，最后三分量为 scanner RAS 毫米。 |
| `mri/` 中的组织与脑区 | [白质与半球填充](MESH_WM_GPU.md)、[定位图](MESH_PLACEMENT_GPU.md)、[皮层带](MESH_RIBBON_GPU.md)、[低信号修订](MESH_HYPOS_GPU.md)、`aseg`、三种 `aparc*+aseg` 和 `wmparc`。白质步骤使用初始网格生成的临时皮层带，最终 `ribbon.mgz` 由精修后网格重新生成。 |
| `surf/` | 最终面左右各 163,842 顶点、327,680 三角形。白质面、软脑膜面及中间面使用 tkReg RAS 毫米。另存膨胀面、半径 100 的两种球面、逐顶点厚度、面积、体积、沟深、曲率和 Jacobian。[修复前白质面](MESH_TOPOLOGY_GPU.md)使用单独的体素网格，顶点数随解剖结构变化。另有缺陷标签、边界、凸包、点集和灰白质强度阈值。 |
| `label/` | 每侧 DK、Destrieux、DKT、BA、阈值 BA 和 VPNL 共六组 `.annot`。[表面标签与色表](MESH_LABELS_GPU.md)包括 72 个图谱标签、左右各 3 个个体掩膜和 5 份色表。 |
| `stats/` | 每侧八个表，另有七个全局文件。包括 DK 34 区、DKT 31 区、Destrieux 74 区及 BA 14 区、[灰白质对比和曲率统计](MESH_MORE_METRICS_GPU.md)、[体积统计](MESH_STATS_GPU.md)等。面积以 mm²、体积以 mm³、厚度以 mm 计。 |
| `mesh_report.json` | 额外的运行报告，含资源哈希、分步用时、显存峰值、网格质控、近似步骤和缺失文件。另有 4 个配准工作文件和 `scripts/recon-all.log`、`scripts/recon-all-status.log` 两份 FNIT 日志。上述 7 项都在科研清单之外。 |

科研清单按目录计为 mri 53、surf 90、label 95、stats 23 项。每例有 268 个文件路径。左右侧各自的 `white.H`、`white.K`、`fsaverage.sphere.reg` 为同目录相对链接，指向 `white.preaparc.H`、`white.preaparc.K`、`sphere.reg`。

`expected_count` 为 261。`all_paths_present` 检查文件存在且非空，`screen_pass` 只反映同侧相交筛查。CLI 在缺少输出或筛查失败时以非零状态退出。即便两项通过，`complete_recon_all` 仍为 `false`，避免下游误认为已验证原算法等效。

### 表面与图谱子步骤

先准备初始面，再调用 [run_topology](MESH_TOPOLOGY_GPU.md) 生成修复前网格和缺陷图。传入 `defer_sphere_alias=True` 时两条配准球面链接推迟到配准完成后创建。随后精修两层表面，结合缺陷位置修复深陷区，执行[分区与球面配准](MESH_ATLAS_REFINEMENT_GPU.md)。

推荐通过上面的 `run_mesh_recon` 使用。下表列出开发者单步复核时的输入。各步的 `root` 均为同一被试的临时工作目录，步骤会写入相应的 `surf`、`label`、`mri` 或 `stats` 文件。复核时请单独复制候选目录，保留原始结果与参考目录。

| 子函数 | 其余参数 | 返回内容 |
| --- | --- | --- |
| `prepare_surfaces(root, image, solver, orig, white)` | 参数同下一行。 | 写出初始面、预备白质面及两张曲率图，返回初始面自交计数。 |
| `refine_subject(root, image, solver, orig, white, pial, volume, *, prepared=None)` | `image` 为构像的 nibabel 图像。`solver` 使用本例的 ico7 拓扑和相交求解器。`orig` 是初始变形面，`white` 和 `pial` 为精修前表面，均为形状 2 × 163842 × 3 的 CUDA FP32 张量，左右依次排列，单位为 tkReg RAS 毫米。`volume` 为 LIA 顺序的 256³ 定位强度张量。`prepared` 默认为 None 时单独做强度精修。扩展模式传入本轮预备面报告并读入本轮填充和缺陷图，启用[局部修复](MESH_HYPOS_GPU.md)。 | 精修后的白质面和软脑膜面、法向步长与初始缺陷报告、同侧相交检查。 |
| `register_spheres(root, assets, weights, device)` | `assets` 为网格资源目录，`weights` 为 FNIT 模板根目录，均为 Path。`device` 为当前 CUDA 设备。要求保留原始 ico7 面片顺序、膨胀面、沟深、曲率和 DK 标注。 | 每侧的三角形翻转计数、局部面积比例、折叠特征相关和用时。写出 `sphere`、`sphere.reg`、`jacobian_white`、`avg_curv`。 |
| `run_atlases(root, weights, device)` | 目录与设备同上。需要配准球面、白质面、软脑膜面、皮层掩膜、厚度、`smoothwm`、`H.aparc.annot`、72 份投影标签和 `aseg.mgz`。 | 每个图谱的非零顶点数、统计行数和每侧时间。写出五种标注、四类分区表和两种多图谱体积。 |

## 3. 命令行调用

```bash
# 与 Python 示例二选一。同一目录不能重复使用
time fnit-recon-all-mesh /data/sub-06_ses-test_T1w.nii.gz /data/fnit/sub-06 \
  --assets-dir /data/mesh --weights-dir /data/weights --device cuda:0 --extended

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

## 5. 三例公开 T1w 的端到端实测

使用 [OpenNeuro ds000114 1.0.2](https://openneuro.org/datasets/ds000114/versions/1.0.2) 的 sub-06、07、08，均为 ses-test。三例都参与开发或误差诊断，不能据此推断外部泛化效果。外部模型的预训练样本是否重叠未知。

[汇总与计时](../../validation/recon_all/optimizations/20261213_h200_native/summary.json) · [v14 对比](../../validation/recon_all/optimizations/20261213_h200_native/v14-v16.csv) · [逐项读回](../../validation/recon_all/optimizations/20261213_h200_native/files.csv) · [运行时审计](../../validation/recon_all/optimizations/20261213_h200_native/native-audit.json) · [低信号与缺陷计数](../../validation/recon_all/optimizations/20261213_h200_native/changes.json) · [分步用时](../../validation/recon_all/optimizations/20261213_h200_native/stages.csv) · [原版 53 个命令](../../validation/recon_all/optimizations/20261213_h200_native/freesurfer_commands.csv)

- sub-06　[逐文件](../../validation/recon_all/optimizations/20261213_h200_native/06-compat.json) · [分割和表面](../../validation/recon_all/optimizations/20261213_h200_native/06.json) · [体积统计](../../validation/recon_all/optimizations/20261213_h200_native/06-stats.json) · [曲率与灰白质对比](../../validation/recon_all/optimizations/20261213_h200_native/06-more.json) · [解剖](../../validation/recon_all/optimizations/20261213_h200_native/06-anatomy.json)
- sub-07　[逐文件](../../validation/recon_all/optimizations/20261213_h200_native/07-compat.json) · [分割和表面](../../validation/recon_all/optimizations/20261213_h200_native/07.json) · [体积统计](../../validation/recon_all/optimizations/20261213_h200_native/07-stats.json) · [曲率与灰白质对比](../../validation/recon_all/optimizations/20261213_h200_native/07-more.json) · [解剖](../../validation/recon_all/optimizations/20261213_h200_native/07-anatomy.json)
- sub-08　[逐文件](../../validation/recon_all/optimizations/20261213_h200_native/08-compat.json) · [分割和表面](../../validation/recon_all/optimizations/20261213_h200_native/08.json) · [体积统计](../../validation/recon_all/optimizations/20261213_h200_native/08-stats.json) · [曲率与灰白质对比](../../validation/recon_all/optimizations/20261213_h200_native/08-more.json) · [解剖](../../validation/recon_all/optimizations/20261213_h200_native/08-anatomy.json)

### 速度和显存

单张共享 H200，PyTorch 2.10.0a0、CUDA 13.0、Triton 3.6。按 08、06、07 顺序，每例独立进程，从 T1w 开始，使用已有编译缓存。v16 命令行墙钟包含系统调用跟踪、进程启动、114 个资源校验、计算、写盘和内部质控。下载、事后日志解析及原版对照不计入。三例跟踪均未发现读取被试参考结果或运行外部影像软件。历史 FreeSurfer 与 FNIT 环境不同，v14 也未附加跟踪。限时目标按单例墙钟检查，共享卡、存储和首次编译会影响耗时。

| 计时与显存 | sub-06 | sub-07 | sub-08 |
| --- | ---: | ---: | ---: |
| 原版历史墙钟，秒 | 5735.36 | 6138.30 | 5839.09 |
| v14 命令行墙钟，秒 | 68.573 | 67.405 | 68.714 |
| v16 命令行墙钟，秒 | 98.606 | 92.748 | 103.713 |
| v16 函数内，秒 | 94.572 | 88.787 | 99.455 |
| PyTorch 峰值分配，GB | 15.303 | 15.303 | 15.303 |
| PyTorch 峰值保留，GB | 18.151 | 18.149 | 18.151 |

显存按十进制计，不含其他进程及 CUDA 上下文。另建空 Triton 缓存复跑 sub-06，保留已下载权重，不附加系统调用跟踪，墙钟 106.984 秒。260/261 项结果逐字节一致。唯一不同的 `orig.mgz` 在文件尾记录了另一个输出路径，除变换路径和长度字段外解压内容一致。回归测试 143 项通过，2 项双卡测试在单卡环境跳过。

### 分步用时

FNIT 列为端到端运行中的同步秒数。箭头标出已包含在合计中的子项。原版列来自同名命令历史 FSTIME 记录。原版可多轮调用、嵌套和并行，不能加总得到总墙钟。各步起止点也不完全相同。横线表示无独立可比命令。

| FNIT 阶段（秒） | 06 | 07 | 08 | 原版相关命令（秒） | 06 | 07 | 08 |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 资源与预检查 | 4.443 | 4.063 | 3.933 | — | — | — | — |
| 导入与构像 | 3.125 | 3.086 | 3.236 | mri_convert | 17.42 | 15.62 | 15.81 |
| SynthSeg | 3.054 | 2.920 | 4.111 | mri_synthseg | 147.06 | 154.25 | 153.90 |
| 胼胝体 | 1.892 | 1.810 | 1.930 | mri_cc | 67.68 | 27.75 | 56.00 |
| 结构预处理合计 | 15.276 | 12.883 | 15.224 | — | — | — | — |
| ↳ 去颅骨 | 1.204 | 1.091 | 1.261 | mri_synthstrip | 47.66 | 50.00 | 53.79 |
| ↳ Talairach | 0.703 | 0.693 | 0.679 | rca-talairach | 106.87 | 52.40 | 69.80 |
| ↳ 偏场校正 | 4.719 | 2.618 | 4.504 | mri_nu_correct.mni | 231.14 | 228.06 | 228.27 |
| ↳ T1 与脑掩膜 | 2.371 | 1.914 | 1.839 | mri_normalize | 204.11 | 201.43 | 206.05 |
| ↳ GCA 仿射拟合 | 2.167 | 2.124 | 2.099 | mri_em_register | 157.35 | 176.84 | 155.30 |
| ↳ 强度与控制点 | 2.893 | 3.083 | 2.877 | mri_ca_normalize | 64.15 | 64.38 | 65.75 |
| ↳ 白质脊线 | 0.546 | 0.744 | 1.295 | — | — | — | — |
| ↳ 去噪 | 0.152 | 0.109 | 0.181 | AntsDenoiseImageFs | 40.00 | 31.96 | 36.69 |
| 辅助分割与 MNI 合计 | 21.279 | 20.354 | 21.558 | — | — | — | — |
| ↳ MNI 非线性配准与读写 | 16.942 | 16.091 | 16.730 | fs-synthmorph-reg | 440.34 | 486.97 | 533.99 |
| ↳ 位移场转换 | 3.289 | 3.148 | 3.174 | mri_warp_convert | 18.60 | 18.30 | 14.59 |
| ↳ 逆场及写盘 | 3.682 | 3.692 | 3.909 | mri_ca_register | 87.87 | 95.89 | 91.63 |
| 体积网络 | 0.899 | 0.889 | 0.676 | — | — | — | — |
| 预备面变形与相交检查 | 2.686 | 3.022 | 2.901 | mris_remove_intersection | 8.52 | 25.34 | 8.67 |
| 白质编辑与填充 | 3.615 | 2.942 | 4.146 | mri_fill | 61.95 | 60.81 | 58.56 |
| 变换与阈值导出 | 0.404 | 0.377 | 0.373 | lta_convert | 0.48 | 0.48 | 0.36 |
| 预备表面 | 0.981 | 0.969 | 1.018 | — | — | — | — |
| 修复前网格及缺陷 | 4.994 | 5.360 | 4.778 | mris_fix_topology | 237.67 | 642.04 | 119.99 |
| 表面精修与缺陷修复 | 1.935 | 1.927 | 6.329 | mris_place_surface | 1073.31 | 1059.86 | 1047.46 |
| 双侧 DK 标注和写面 | 0.744 | 0.750 | 0.784 | — | — | — | — |
| 双侧形态学 | 4.324 | 4.333 | 4.294 | mris_anatomical_stats | 29.71 | 25.41 | 31.84 |
| 双侧膨胀与曲率 | 2.452 | 2.490 | 2.490 | mris_inflate | 47.36 | 38.85 | 46.34 |
| 皮层带与分割融合 | 1.668 | 1.662 | 1.807 | mris_volmask | 148.09 | 75.47 | 163.32 |
| 白质分区 | 0.364 | 0.358 | 0.357 | mri_surf2volseg | 167.02 | 141.41 | 188.01 |
| 球面配准 | 3.667 | 3.671 | 3.780 | mris_register | 471.81 | 605.24 | 524.36 |
| 个体标签投影 | 3.268 | 3.205 | 3.358 | mri_label2label | 324.32 | 267.06 | 315.31 |
| 图谱融合与统计 | 10.480 | 10.258 | 9.182 | mris_ca_label | 66.60 | 57.97 | 68.14 |
| 曲率和灰白质对比 | 2.126 | 0.880 | 2.089 | mris_curvature_stats | 4.44 | 3.88 | 4.71 |
| 体积统计 | 0.863 | 0.551 | 1.074 | mri_segstats | 92.17 | 84.92 | 86.96 |

### 三例平均精度变化

每例先单独计算，再对三例等权平均。体积分割的宏 Dice 把两侧出现的非零标签并集作为分母，单边存在的标签计 0。表面分区把候选顶点映射到参考白质面的最近顶点，计算左右半球的宏 Dice 再平均。缺陷图按非零掩膜计算，孔洞数取自修复前网格的 Euler 示性数。

| 三例等权平均 | v14 | v16 | 变化 |
| --- | ---: | ---: | ---: |
| aseg 体积宏 Dice | 0.98581 | 0.99028 | +0.00446 |
| aparc+aseg 体积宏 Dice | 0.90012 | 0.90181 | +0.00169 |
| aparc.DKTatlas+aseg 体积宏 Dice | 0.91262 | 0.91525 | +0.00262 |
| aparc.a2009s+aseg 体积宏 Dice | 0.80752 | 0.80881 | +0.00129 |
| wmparc 体积宏 Dice | 0.88041 | 0.88053 | +0.00012 |
| ribbon 体积宏 Dice | 0.95486 | 0.95489 | +0.00003 |
| filled 体积宏 Dice | 0.97770 | 0.97767 | -0.00003 |
| aparc 表面宏 Dice | 0.89558 | 0.89551 | -0.00007 |
| aparc.DKTatlas 表面宏 Dice | 0.90976 | 0.91166 | +0.00190 |
| aparc.a2009s 表面宏 Dice | 0.80919 | 0.81069 | +0.00150 |
| BA_exvivo 表面宏 Dice | 0.82051 | 0.82106 | +0.00055 |
| BA_exvivo.thresh 表面宏 Dice | 0.79660 | 0.79629 | -0.00031 |
| mpm.vpnl 表面宏 Dice | 0.74170 | 0.74125 | -0.00046 |
| wm 掩膜 Dice | 0.97337 | 0.97343 | +0.00006 |
| surface.defects 掩膜 Dice | 0.47827 | 0.53864 | +0.06037 |
| 孔洞数绝对误差 | 15.67 | 15.00 | -0.67 |
| DK 68 区厚度 MAE，mm | 0.09112 | 0.09090 | -0.00023 |
| DK 68 区面积 MAPE，% | 6.666 | 6.731 | +0.066 |

### 白质低信号、拓扑及细分区

标签 77 以最终 `aseg.mgz` 统计。sub-06 双方都没有该标签，Dice 无定义。sub-07 原版只有 1 个体素。sub-08 是三例中唯一有较大低信号区域的样本，仍有误标和漏标。该标签不用于诊断。

| 核验项 | sub-06 | sub-07 | sub-08 |
| --- | ---: | ---: | ---: |
| v14 标签 77 预测 / 参考 / 交集 | 0 / 0 / 0 | 1 / 1 / 1 | 7 / 86 / 5 |
| v14 标签 77 Dice | — | 1.0000 | 0.1075 |
| v14 缺陷图 Dice | 0.2973 | 0.4292 | 0.7084 |
| v14 修复前孔洞数 / 原版 | 18 / 45 | 6 / 25 | 8 / 9 |
| v16 标签 77 预测 / 参考 / 交集 | 0 / 0 / 0 | 1 / 1 / 1 | 125 / 86 / 65 |
| v16 标签 77 Dice | — | 1.0000 | 0.6161 |
| v16 缺陷图 Dice | 0.2987 | 0.6353 | 0.6818 |
| v16 修复前孔洞数 / 原版 | 18 / 45 | 7 / 25 | 9 / 9 |
| aparc.DKTatlas+aseg，v14 → v16 | 0.91118 → 0.91195 | 0.91759 → 0.91847 | 0.90911 → 0.91532 |
| aparc.a2009s+aseg，v14 → v16 | 0.80393 → 0.80484 | 0.80853 → 0.80769 | 0.81011 → 0.81391 |

v16 仅在 sub-08 的右半球检出符合深部缺陷条件的区域，对 339 个白质面顶点及其对应的软脑膜面顶点做局部修复。最终 125 个标签 77 体素中 65 个与原版重合，额外 60 个、漏掉 21 个。局部修复最大位移约 7.1 mm，需结合原始像查看。sub-07 缺陷图重叠提升最大，sub-08 的缺陷重叠回落，尽管孔洞总数与原版相同。DKT、Destrieux 的改善幅度有限，个别半球或分区仍可回落。

![原版和两个版本的同位置低信号、拓扑和细分区](../../validation/recon_all/optimizations/20261213_h200_native/changes.png)

图中三列依次为原版、v14、v16。第一行橙色为标签 77，第二行青色为缺陷图，第三行颜色按 Destrieux 脑区编号显示。前两行选择参考掩膜面积最大的冠状切片并局部放大，第三行显示中间冠状切片。每行视野固定。图片由[事后绘图工具](../../tools/plot_mesh_native_comparison.py)在三例均结束后生成。

### 体积、分区和厚度

强度 MAE 以参考非零体素为分母，白质强度图用非零掩膜 Dice。厚度与面积在左右合计 68 个 DK 脑区的统计行配对。MAPE 为各脑区绝对百分比误差的均值。

| 指标 | sub-06 | sub-07 | sub-08 |
| --- | ---: | ---: | ---: |
| 构像差异体素数（共 16,777,216） | 0 | 0 | 2 |
| `synthseg.rca` 宏 Dice | 0.9999998 | 1.0000000 | 1.0000000 |
| `aseg.presurf` 宏 Dice | 0.9961 | 0.9980 | 0.9991 |
| `aseg` 宏 Dice | 0.9915 | 0.9940 | 0.9853 |
| `ribbon` 宏 Dice | 0.9509 | 0.9555 | 0.9583 |
| `filled` 宏 Dice | 0.9766 | 0.9755 | 0.9809 |
| `aparc+aseg` 宏 Dice | 0.8947 | 0.9095 | 0.9013 |
| `aparc.DKTatlas+aseg` 宏 Dice | 0.9119 | 0.9185 | 0.9153 |
| `aparc.a2009s+aseg` 宏 Dice | 0.8048 | 0.8077 | 0.8139 |
| `wmparc` 宏 Dice | 0.8724 | 0.8886 | 0.8805 |
| `wm` 非零掩膜 Dice | 0.9669 | 0.9741 | 0.9793 |
| `ctrl_pts` 非零掩膜 Dice | 0.1730 | 0.1336 | 0.1092 |
| `surface.defects` 非零掩膜 Dice | 0.2987 | 0.6353 | 0.6818 |
| `T1.mgz` 强度 MAE | 0.1948 | 0.0127 | 0.2627 |
| `norm.mgz` 强度 MAE | 0.9442 | 0.5263 | 0.7860 |
| `brain.mgz` 强度 MAE | 0.8505 | 0.6429 | 0.6974 |
| DK 68/68 区厚度 MAE，mm | 0.0936 | 0.1043 | 0.0747 |
| 厚度偏差，FNIT 减原版，mm | 0.0229 | -0.0113 | 0.0117 |
| 单区最大绝对厚度误差，mm | 0.3530 | 0.3640 | 0.4370 |
| DK 68 区面积 MAPE，% | 7.19 | 7.25 | 5.75 |
| BrainSegVol 绝对相对误差，% | 0.143 | 0.150 | 0.129 |
| 原始网格孔洞总数，FNIT / 原版 | 18 / 45 | 7 / 25 | 9 / 9 |
| 双侧皮层带合并前重叠体素数 | 117 | 190 | 233 |

三例的 `orig/001.mgz`、`rawavg.mgz` 与对应参考逐体素一致，构像网格也一致。sub-08 有 2 个构像体素各相差 1 级。

### 几何与图谱

白质面和软脑膜面报告双向顶点到连续三角面的距离，合并两个方向的顶点。球面与标注使用白质面空间中的最近顶点建立对应。逆场在原版 SynthStrip 非零区另行统计。原版 sub-08 的两份 MNI152 LTA 齐次矩阵右下角偏离 1 约 1.19 × 10⁻⁷。读入参考时容差为两倍 FP32 机器精度，FNIT 导出的容差维持 10⁻⁷。两端原始末行均写入逐文件报告。

| 几何或投影指标 | sub-06 | sub-07 | sub-08 |
| --- | ---: | ---: | ---: |
| lh.white 平均 / P95 / 最大，mm | 0.156 / 0.517 / 5.390 | 0.144 / 0.475 / 6.363 | 0.155 / 0.520 / 8.812 |
| rh.white 平均 / P95 / 最大，mm | 0.175 / 0.603 / 7.845 | 0.155 / 0.528 / 6.284 | 0.145 / 0.497 / 8.032 |
| lh.pial 平均 / P95 / 最大，mm | 0.218 / 0.722 / 3.998 | 0.202 / 0.690 / 5.312 | 0.198 / 0.647 / 7.398 |
| rh.pial 平均 / P95 / 最大，mm | 0.220 / 0.816 / 4.749 | 0.214 / 0.665 / 4.850 | 0.199 / 0.633 / 5.975 |
| 配准球面角误差，左 / 右，度 | 2.760 / 2.771 | 2.632 / 2.900 | 2.588 / 2.521 |
| aparc 投影宏 Dice，左 / 右 | 0.8938 / 0.8798 | 0.9067 / 0.9042 | 0.8953 / 0.8933 |
| aparc.DKTatlas 投影宏 Dice，左 / 右 | 0.9090 / 0.9060 | 0.9183 / 0.9129 | 0.9099 / 0.9140 |
| aparc.a2009s 投影宏 Dice，左 / 右 | 0.8009 / 0.8136 | 0.8168 / 0.8011 | 0.8135 / 0.8183 |
| BA_exvivo 投影宏 Dice，左 / 右 | 0.8062 / 0.8272 | 0.8355 / 0.8234 | 0.8408 / 0.7932 |
| BA_exvivo.thresh 投影宏 Dice，左 / 右 | 0.7960 / 0.7834 | 0.8078 / 0.7894 | 0.8225 / 0.7785 |
| mpm.vpnl 投影宏 Dice，左 / 右 | 0.6762 / 0.7551 | 0.7859 / 0.7359 | 0.7861 / 0.7084 |
| MNI 逆场脑内平均 / P95 / 最大，mm | 0.095 / 0.252 / 2.274 | 0.080 / 0.273 / 1.985 | 0.140 / 0.390 / 3.877 |
| MNI 逆场全网格平均 / P95 / 最大，mm | 1.382 / 5.409 / 69.242 | 0.909 / 3.887 / 90.069 | 0.632 / 2.128 / 20.603 |

### 结果解读

- [表面精修](../../src/fnit/recon_all/mesh_refinement_gpu.py)第一轮在法向 ±0.5 mm 内按梯度和强度移动顶点。第二轮增加 ±1 mm 采样，按灰白质过渡的不对称性及软脑膜面强度残差修正。两轮均复查相交。局部平滑后若仍有相交，两层表面同时恢复上一轮的局部顶点，逐步扩大范围并重查整面。极端情况下回退整侧并再检查。两轮结束后在[深部缺陷](MESH_HYPOS_GPU.md)周围执行局部修复并复查整面。
- 三例 12 张最终白质面与软脑膜面的独立几何复核均无正长度自交，6 对同侧表面均无互穿，个体球面和配准球面均未发现翻转。检查不能排除共面接触、左右半球相交或解剖偏差。修复前网格从体积分割独立提取，缺陷区域采用近似算法。三个孔洞字段已写入 `aseg.stats`，对同一张修复前网格复算 Euler 示性数一致。候选与原版使用不同网格，孔洞数差距仍大。
- [球面配准](../../src/fnit/recon_all/mesh_sphere_gpu.py)联合沟深、曲率、DK 分区和局部应变，从 ico2 至 ico6 优化，再插值至 ico7。法向和球面梯度使用有序归约。[分区](MESH_ATLAS_REFINEMENT_GPU.md)读取 GCS 先验和曲率模型，根据个体 DK 分区校正 DKT 先验并以同步邻域投票近似串行更新。标签投影已修复模板与个体顶点数不同的问题。两边的顶点序号不能直接对应。
- [归一化](MESH_ANATOMY_GPU.md)使用 GCA 先验、局部均匀性和区域峰值，控制点位置与原版重叠有限。图像平均误差不代表控制点等效。单 T1w 无手工编辑时，同一被试的 `pial.T1` 和 `pial` 相同，自动填充和最终填充相同。

![sub-06 同次 T1w 的 FNIT 与原版表面和分割比较](../../validation/recon_all/optimizations/20261213_h200_native/06.png)

![sub-07 同次 T1w 的 FNIT 与原版表面和分割比较](../../validation/recon_all/optimizations/20261213_h200_native/07.png)

![sub-08 同次 T1w 的 FNIT 与原版表面和分割比较](../../validation/recon_all/optimizations/20261213_h200_native/08.png)

## 6. 更新与比较记录

| 版本 | 本次改动 | 06 / 07 CLI 秒 | 06 / 07 DK 厚度 MAE，mm |
| --- | --- | ---: | ---: |
| [v6](MESH_GPU.md) | 默认 61 项 | 21.290 / 22.054 | 0.1399 / 0.1124 |
| v7 | 增加 77 项，原有 CPU 有序散射 | 91.645 / 98.013 | 0.1030 / 0.1178 |
| v8 | GPU 有序散射、辅助分割、稠密 RAS 转换及强度精修 | 88.082 / 82.050 | 0.0980 / 0.1189 |
| v9 | 调整两层边界的强度响应，记录逆场子步骤 | 78.482 / 83.263 | 0.1000 / 0.1073 |
| [v11](../../validation/recon_all/optimizations/20261213_h200_mesh/summary.json) | 固定表面累加顺序，显式双线性球面插值 | 95.950 / 85.853 | 0.1000 / 0.1073 |
| v12 | 补齐网格、标签、统计与变换，引入 GCA | 96.347 / 94.602 | 0.0936 / 0.1046 |
| v13 | 白质脊线、强度保护和二轮精修。08 相交检查失败 | 98.319 / 84.827 | 0.0936 / 0.1043 |
| [v14](../../validation/recon_all/optimizations/20261213_h200_compat/summary.json) | 相交局部回退和全表面复查，三例均通过 | 68.573 / 67.405 | 0.0936 / 0.1043 |
| v15 | 深部缺陷修复、分区修整与逆场并行压缩 | 70.732 / 65.771 | 0.0936 / 0.1043 |
| v16 | 加入连续白质边界复核 | 98.606 / 92.748 | 0.0936 / 0.1043 |

sub-08 从 v14 至 v16 的端到端用时分别为 68.714、79.821 和 103.713 秒，v15 和 v16 均启用外部跟踪。v16 在三例的原始 T1w 上完整复跑，各例均使用同一套参数。

同样的两例从 v11 至 v14，Destrieux 体积分区宏 Dice 从 0.7845 / 0.7913 提高到 0.8039 / 0.8085，脑组织强度 MAE 从 1.089 / 1.046 降至 0.851 / 0.643。sub-06 的填充图 Dice 从 0.9779 降至 0.9766，白质非零掩膜 Dice 从 0.9681 降至 0.9669。v13 至 v14 两例未触发回退，不能将计时差全部归因于算法修改。v13 的 sub-08 用时 99.593 秒后带错误退出，未计入成功时间。v14 全部从 T1w 重新运行。

前两例用于开发。v9 用同一套参数处理两例，未使用针对单例的标签校正。v8 到 v9 的第二例厚度误差下降，第一例小幅上升。更早的[完整 FNIT 路线](../../validation/recon_all/optimizations/20261016_accelerator-a-1_cbaffa_two_case/README.md)在相同扫描上分别为 0.0182 和 0.0326 mm。快速模式尚未达到这一精度。

## 7. 数据、方法与原实现

- [公开数据与许可](https://raw.githubusercontent.com/OpenNeuroDatasets/ds000114/1.0.2/dataset_description.json)，[模型、网格与原始出处](MESH_GPU.md)。
- Fischl B. FreeSurfer. *NeuroImage*, 2012. [论文](https://doi.org/10.1016/j.neuroimage.2012.01.021)，[固定版本 recon-all](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/scripts/recon-all)。
- Fischl B 等. High-resolution intersubject averaging and a coordinate system for the cortical surface. *Human Brain Mapping*, 1999. [球面配准实现](https://github.com/freesurfer/freesurfer/tree/d932c45b7941662ea380a05efef580568b98d41a/mris_register)，[分区实现](https://github.com/freesurfer/freesurfer/tree/d932c45b7941662ea380a05efef580568b98d41a/mris_ca_label)。
- Fischl B, Dale AM. Measuring the thickness of the human cerebral cortex from magnetic resonance images. *PNAS*, 2000. [厚度测量](https://doi.org/10.1073/pnas.200033797)，[表面定位实现](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/mris_make_surfaces/mris_place_surface.cpp)。
- [FNIT 重建入口](../../src/fnit/recon_all/mesh_recon_gpu.py)，[逐文件核验](../../tools/audit_mesh_compat.py)，[独立表面与体积评估](../../tools/evaluate_recon_gpu.py)。
