# 单卡 T1w 重建扩展模式

## 1. 功能与范围

`fnit-recon-all-mesh --extended` 从一幅 T1w 生成[标准清单](../../src/fnit/recon_all/expected_outputs.py)的 138 项输出。两例公开扫描分别用时 95.950 和 85.853 秒。经逐项读回，两个目录均有 138/138 个可解析文件。这个数字衡量文件覆盖率。多图谱分区、局部皮层厚度、归一化控制点和拓扑缺陷仍与 FreeSurfer 有差异。需要原方法的项目请使用[已有完整流程](README.md)。不加 `--extended` 继续运行[61 项快速入口](MESH_GPU.md)。

```mermaid
flowchart TD
    A[单次 T1w] --> B[1 mm LIA 构像]
    B --> C[SynthSeg 与胼胝体分区]
    C --> D[去颅骨 偏场校正 组织归一化 去噪]
    D --> E[MNI 仿射与非线性配准 正逆位移场]
    D --> F[辅助组织分割和表面定位掩膜]
    B --> G[体积分区与双侧 ico7 网格变形]
    G --> H[预备皮层带]
    C --> H
    H --> I[白质编辑与半球填充]
    F --> I
    I --> J[沿法向精修白质面和软脑膜面]
    G --> J
    J --> K[皮层带 低信号修订 DK 与白质分区]
    J --> L[厚度 面积 曲率 沟深和膨胀面]
    K --> M[多尺度球面配准]
    L --> M
    M --> N[DKT Destrieux BA 和 VPNL]
    N --> O[标签 体积和分区统计]
    K --> O
```

运行时不启动 FreeSurfer、FSL 或其他影像程序，也不经第三方流水线封装。网络、滤波、形变、逆场散射、网格优化和标签计算在 CUDA 上执行。CPU 负责 Python 调度、文件压缩与读写、图谱记录解码、有限值与几何检查、小型矩阵及部分统计汇总。离线评估另行执行。默认使用 FP32 和 TF32，数值敏感的网络沿用 FNIT 的 FP32 设置，部分几何与有序归约使用 FP64。未启用 FP16 或 BF16。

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

两条安装命令的目录参数分别是 FNIT 资源根目录和外置网格资源目录。`--download` 允许下载。重建本身离线核验 113 个文件的字节数和 SHA-256，含 4 个外置文件、4 个 SynthSeg 文件和 105 个扩展文件。见 [FNIT assets-v1](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/releases/tag/assets-v1)、[扩展清单](../../src/fnit/recon_all/mesh_extended_gpu.py)和[本次校验值](../../validation/recon_all/optimizations/20261213_h200_mesh/asset-sha256.json)。

```python
from pathlib import Path
from fnit.recon_all.mesh_recon_gpu import run_mesh_recon

reconstruction_report = run_mesh_recon(
    t1=Path("/data/sub-06_ses-test_T1w.nii.gz"),  # 单例、单帧、带空间信息的三维结构像
    subject_dir=Path("/data/fnit/sub-06"),        # 新建或空目录，每次运行单独保存
    assets_dir=Path("/data/mesh"),               # 原作者发布的网络和网格资源
    weights_dir=Path("/data/weights"),           # FNIT 权重及模板，省略时沿用 assets_dir
    device="cuda:0",                             # CUDA 可见设备中的逻辑编号，必须显式带编号
    extended=True,                               # 默认 False 生成 61 项，True 增加 77 项
)
print(reconstruction_report["total_seconds"], reconstruction_report["missing"])
print(reconstruction_report["screen_pass"], reconstruction_report["limitations"])
```

以单帧 NIfTI T1w 为输入，需能构像为 256 × 256 × 256 的 1 mm LIA 网格。大视野构像结果超出该尺寸时停止。未验证多时间点、额外 T2w、人工修订或病变样本。

| 子目录 | 主要结果及解释 |
| --- | --- |
| `mri/` | `orig/001.mgz`、`rawavg.mgz` 和 `orig.mgz` 保存输入与构像。[结构预处理](MESH_ANATOMY_GPU.md)生成去颅骨、校正、归一化、六帧控制点、脑掩膜和去噪影像。[辅助分割](MESH_AUX_GPU.md)生成内嗅区白质、硬脑膜、静脉窦及定位掩膜。 |
| `mri/transforms/` | Talairach 和 MNI 初始变换。子目录 `synthmorph.1.0mm.1.0mm` 包含检查图、目标网格正场与个体网格[逆场](MESH_INVERSE_GPU.md)。NIfTI 位移为 `X × Y × Z × 1 × 3`，最后三分量为 scanner RAS 毫米。 |
| `mri/` 中的组织与脑区 | [白质与半球填充](MESH_WM_GPU.md)、[定位图](MESH_PLACEMENT_GPU.md)、[皮层带](MESH_RIBBON_GPU.md)、[低信号修订](MESH_HYPOS_GPU.md)、`aseg`、三种 `aparc*+aseg` 和 `wmparc`。白质步骤使用初始网格生成的临时皮层带，最终 `ribbon.mgz` 由精修后网格重新生成。 |
| `surf/` | 左右各 163,842 顶点、327,680 三角形。白质面、软脑膜面及中间面使用 tkReg RAS 毫米。另存膨胀面、半径 100 的两种球面、逐顶点厚度、面积、体积、沟深、曲率和 Jacobian。 |
| `label/` | 每侧 DK、Destrieux、DKT、BA、阈值 BA 和 VPNL 共六组 `.annot`。额外的 `cortex.label` 记录皮层顶点集合。 |
| `stats/` | 每侧八个表，另有七个全局文件。包括 DK 34 区、DKT 31 区、Destrieux 74 区及 BA 14 区、[灰白质对比和曲率统计](MESH_MORE_METRICS_GPU.md)、[体积统计](MESH_STATS_GPU.md)等。面积以 mm²、体积以 mm³、厚度以 mm 计。 |
| `mesh_report.json` | 额外的运行报告，含资源哈希、分步用时、显存峰值、网格质控、近似步骤和缺失文件。标准清单不计此文件。 |

`all_paths_present` 检查路径，`screen_pass` 只反映同侧相交筛查。CLI 在缺少输出或筛查失败时以非零状态退出。即便两项通过，`complete_recon_all` 仍为 `false`，避免下游误认为已验证原算法等效。

### 表面与图谱子步骤

推荐通过上面的 `run_mesh_recon` 使用。下表列出开发者单步复核时的输入。各步的 `root` 均为同一被试的临时工作目录，步骤会写入相应的 `surf`、`label`、`mri` 或 `stats` 文件。复核时请单独复制候选目录，保留原始结果与参考目录。

| 子函数 | 其余参数 | 返回内容 |
| --- | --- | --- |
| `refine_subject(root, image, solver, orig, white, pial, volume)` | `image` 为构像的 nibabel 图像。`solver` 使用本例的 ico7 拓扑和相交求解器。`orig` 是初始变形面，`white` 和 `pial` 为精修前表面，均为形状 2 × 163842 × 3 的 CUDA FP32 张量，左右依次排列，单位为 tkReg RAS 毫米。`volume` 为 LIA 顺序的 256³ 定位强度张量。 | 精修后的白质面和软脑膜面、法向步长与初始缺陷报告、同侧相交检查。 |
| `register_spheres(root, assets, weights, device)` | `assets` 为网格资源目录，`weights` 为 FNIT 模板根目录，均为 Path。`device` 为当前 CUDA 设备。要求保留原始 ico7 面片顺序、膨胀面、沟深、曲率和 DK 标注。 | 每侧的三角形翻转计数、局部面积比例、折叠特征相关和用时。写出 `sphere`、`sphere.reg`、`jacobian_white`、`avg_curv`。 |
| `run_atlases(root, weights, device)` | 目录与设备同上。需要配准球面、白质面、软脑膜面、皮层掩膜、厚度和 `aseg.mgz`。 | 每个图谱的非零顶点数、统计行数和每侧时间。写出五种标注、四类分区表和两种多图谱体积。 |

## 3. 命令行调用

```bash
# 与 Python 示例二选一。同一目录不能重复使用
time fnit-recon-all-mesh /data/sub-06_ses-test_T1w.nii.gz /data/fnit/sub-06 \
  --assets-dir /data/mesh --weights-dir /data/weights --device cuda:0 --extended

# 下列评估命令在仓库根目录执行，不参与重建
candidate_directory=/data/fnit/sub-06
reference_directory=/data/fs/sub-06
python tools/audit_mesh_extended.py "$candidate_directory" "$reference_directory" /data/06-paths.json
python tools/evaluate_recon_gpu.py --candidate "$candidate_directory" --reference "$reference_directory" \
  --output /data/06.json --figure /data/06.png
python tools/compare_mesh_anatomy.py "$candidate_directory" "$reference_directory" /data/06-anatomy.json
python tools/compare_mesh_stats.py "$candidate_directory" "$reference_directory" /data/06-stats.json \
  --weights-dir /data/weights
python tools/compare_mesh_more_metrics.py --candidate "$candidate_directory" --reference "$reference_directory" \
  --output /data/06-more.json
```

重建命令的两个位置参数依次是 T1w 和输出目录，其他选项与 Python 参数一一对应。评估程序接收同次扫描的候选目录、独立参考目录和 JSON 输出文件。`--figure` 可选，用于生成脑图。`--weights-dir` 为统计复核提供原始查找表。逐文件审计检查几何、有限值、可读性和对应指标，曲率文本只检查非空行，具体数值见 `-more.json`。评估工具可在 CPU 上运行。

## 4. 对应原软件

```bash
# 独立的 FreeSurfer 参考环境
export SUBJECTS_DIR=/data/fs
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1
recon-all -s sub-06 -i /data/sub-06_ses-test_T1w.nii.gz -all -openmp 4 -seed 1234
```

本次复用两例相同输入的 FreeSurfer 8.2.0 历史结果。核对输入 SHA-256、280 个参考文件的大小及哈希，并对照原始清单核验两份日志。参考目录只用于事后比较与单步回放。原版和 FNIT 来自不同环境，处理边界也不完全相同。

## 5. 两例公开 T1w 实测

[OpenNeuro ds000114 1.0.2](https://openneuro.org/datasets/ds000114/versions/1.0.2) 的 sub-06 与 sub-07，均为 ses-test。两例参与了参数选择，外部模型预训练样本是否重叠未知。这些是开发数据，不能推断新样本表现。共享单张 NVIDIA H200，PyTorch 2.10.0a0、CUDA 13.0、Triton 3.6，每例独立启动进程，使用已有磁盘缓存。墙钟包含进程启动、资源核验、全部计算和写盘，不含下载及离线评估。

[全部分步计时和输入哈希](../../validation/recon_all/optimizations/20261213_h200_mesh/summary.json) · [06 逐文件](../../validation/recon_all/optimizations/20261213_h200_mesh/06-paths.json) · [07 逐文件](../../validation/recon_all/optimizations/20261213_h200_mesh/07-paths.json) · [06 逐脑区](../../validation/recon_all/optimizations/20261213_h200_mesh/06.json) · [07 逐脑区](../../validation/recon_all/optimizations/20261213_h200_mesh/07.json) · [06 统计](../../validation/recon_all/optimizations/20261213_h200_mesh/06-stats.json) · [07 统计](../../validation/recon_all/optimizations/20261213_h200_mesh/07-stats.json)

| 时间或显存 | sub-06 | sub-07 |
| --- | ---: | ---: |
| FreeSurfer 8.2.0 历史墙钟，秒 | 5735.36 | 6138.30 |
| FNIT 命令行墙钟，秒 | 95.950 | 85.853 |
| FNIT 函数内计时，秒 | 92.010 | 82.393 |
| PyTorch 峰值分配，GB | 15.303 | 15.303 |
| PyTorch 峰值保留，GB | 18.151 | 18.149 |

显存按十进制计，未包含其他进程、CUDA 上下文等开销。用空 Triton 缓存再跑 sub-06 需 105.923 秒。两次运行的 138 项文件中，137 项字节完全一致。只有 orig.mgz 文件尾记录的 talairach.xfm 路径因输出目录而异，全部 16,777,216 个体素强度和空间仿射矩阵一致。白质面、软脑膜面、厚度、配准球面及多图谱分割均逐文件一致。本次另建空的 Triton 缓存目录，权重和模板已在磁盘上。

v9 的初次重复试验中，DKT 与 Destrieux 分别有 275 和 1,251 个体素改变。FP32 顶点法向和球面梯度的无序累加会改变标注边界。当前扩展模式在表面计算期间使用 PyTorch 的确定性实现，随后恢复调用者设置。球面插值显式计算经纬网格的双线性权重，避免使用无确定性保证的 CUDA 反向算子。该复测仅覆盖同一台机器和软件环境。

### 分步计时

下表使用秒。FNIT 的两列为本次端到端运行中的同步计时。原版两列为历史日志中同名命令所有调用的 FSTIME 实耗之和，可能含多轮、左右并行与嵌套调用。两端阶段边界不同，不能把原版分步相加或据此计算单算子加速比。

| FNIT 阶段 | 06 | 07 | 原版相关命令 | 06 | 07 |
| --- | ---: | ---: | --- | ---: | ---: |
| 构像与导入 | 3.507 | 3.111 | `mri_convert` | 17.42 | 15.62 |
| SynthSeg | 3.418 | 2.435 | `mri_synthseg` | 147.06 | 154.25 |
| 胼胝体 | 2.079 | 1.590 | `mri_cc` | 67.68 | 27.75 |
| 去颅骨 | 1.318 | 1.095 | `mri_synthstrip` | 47.66 | 50.00 |
| 偏场校正与 nu | 4.731 | 4.533 | `mri_nu_correct.mni` | 231.14 | 228.06 |
| 组织归一化 | 4.291 | 2.836 | `mri_ca_normalize` | 64.15 | 64.38 |
| 去噪 | 0.153 | 0.126 | `AntsDenoiseImageFs` | 40.00 | 31.96 |
| MNI 位移场转换 | 3.631 | 3.320 | `mri_warp_convert` | 18.60 | 18.30 |
| MNI 逆场及写盘 | 11.831 | 10.868 | `mri_ca_register` | 87.87 | 95.89 |
| 白质与半球填充 | 3.583 | 3.469 | `mri_fill` | 61.95 | 60.81 |
| 双侧网格变形与相交筛查 | 2.756 | 2.335 | `mris_fix_topology` | 237.67 | 642.04 |
| 表面精修 | 1.898 | 2.104 | `mris_place_surface` | 1073.31 | 1059.86 |
| 双侧形态测量与 DK 表 | 4.187 | 4.370 | `mris_anatomical_stats` | 29.71 | 25.41 |
| 皮层带与组织融合 | 1.821 | 1.638 | `mris_volmask` | 148.09 | 75.47 |
| 球面展开与配准 | 3.053 | 2.499 | `mris_register` | 471.81 | 605.24 |
| 多图谱与分区统计 | 7.974 | 7.273 | `mris_ca_label` | 66.60 | 57.97 |
| 体积统计 | 0.759 | 0.745 | `mri_segstats` | 92.17 | 84.92 |

### 从原始 T1w 到分割和表面

两例构像和参考均逐体素一致。分割宏 Dice 对两端非零标签并集等权平均，单侧缺失类别计 0。白质强度图用非零掩膜 Dice，旧评估脚本对每个强度编码计算的分数不代表白质二值重叠。

| 指标 | sub-06 | sub-07 |
| --- | ---: | ---: |
| `synthseg.rca` 宏 Dice | 0.9999998 | 1.0000000 |
| `aseg.presurf` 宏 Dice | 0.9961 | 0.9980 |
| `aseg` 宏 Dice | 0.9912 | 0.9937 |
| `ribbon` 宏 Dice | 0.9480 | 0.9525 |
| `filled` 宏 Dice | 0.9779 | 0.9741 |
| `aparc+aseg` 宏 Dice | 0.8922 | 0.9072 |
| `aparc.DKTatlas+aseg` 宏 Dice | 0.9069 | 0.9133 |
| `aparc.a2009s+aseg` 宏 Dice | 0.7845 | 0.7913 |
| `wmparc` 宏 Dice | 0.8697 | 0.8859 |
| wm 非零掩膜 Dice | 0.9681 | 0.9717 |
| DK 68/68 区厚度 MAE，mm | 0.1000 | 0.1073 |
| 厚度偏差，FNIT 减参考，mm | 0.0288 | -0.0310 |
| 单区最大绝对厚度误差，mm | 0.435 | 0.415 |
| DK 区域面积 MAPE，% | 7.30 | 7.41 |
| BrainSegVol 相对误差，% | 0.155 | 0.121 |

白质面与软脑膜面使用双向顶点到连续三角面距离，合并两个方向的全部顶点。表面网格不同，球面与标注比较用候选白质面每个顶点在参考白质面上的最近顶点建立对应。脑内逆场统计用原版 SynthStrip 非零区，误差为 RAS 位移差的欧氏范数。脑外也保留在全网格指标内。

| 几何或投影指标 | sub-06 | sub-07 |
| --- | ---: | ---: |
| lh.white 平均 / P95 / 最大，mm | 0.168 / 0.531 / 5.393 | 0.156 / 0.496 / 6.482 |
| rh.white 平均 / P95 / 最大，mm | 0.184 / 0.618 / 7.880 | 0.163 / 0.533 / 6.312 |
| lh.pial 平均 / P95 / 最大，mm | 0.222 / 0.729 / 4.026 | 0.211 / 0.713 / 5.467 |
| rh.pial 平均 / P95 / 最大，mm | 0.229 / 0.827 / 4.883 | 0.214 / 0.683 / 4.958 |
| 配准球面平均角误差，左 / 右，度 | 2.904 / 3.010 | 2.771 / 3.029 |
| aparc 投影宏 Dice，左 / 右 | 0.8935 / 0.8805 | 0.9067 / 0.9039 |
| aparc.DKTatlas 投影宏 Dice，左 / 右 | 0.9061 / 0.8993 | 0.9097 / 0.9099 |
| aparc.a2009s 投影宏 Dice，左 / 右 | 0.7776 / 0.7895 | 0.7968 / 0.7794 |
| BA_exvivo 投影宏 Dice，左 / 右 | 0.8015 / 0.8083 | 0.8194 / 0.8119 |
| BA_exvivo.thresh 投影宏 Dice，左 / 右 | 0.7888 / 0.7736 | 0.7902 / 0.7860 |
| mpm.vpnl 投影宏 Dice，左 / 右 | 0.6599 / 0.7222 | 0.7499 / 0.7294 |
| MNI 正场全网格均值，mm | 0.070 | 0.054 |
| MNI 逆场脑内均值 / P95 / 最大，mm | 0.095 / 0.252 / 2.274 | 0.080 / 0.273 / 1.985 |
| MNI 逆场全网格均值 / P95 / 最大，mm | 1.382 / 5.409 / 69.242 | 0.909 / 3.887 / 90.069 |

两例原始 T1w 经 GPU 重建后，参考脑区内 `brain.mgz` 强度 MAE 为 1.089 和 1.046。SynthSeg 标签分别相差 2 和 0 个体素。全脑分割的高宏 Dice 不能代表细小脑区、球面位置或拓扑准确度。成对核对的详细数字见 [06 解剖](../../validation/recon_all/optimizations/20261213_h200_mesh/06-anatomy.json)、[07 解剖](../../validation/recon_all/optimizations/20261213_h200_mesh/07-anatomy.json)、[06 曲率和对比度](../../validation/recon_all/optimizations/20261213_h200_mesh/06-more.json)、[07 曲率和对比度](../../validation/recon_all/optimizations/20261213_h200_mesh/07-more.json)。

### 算法差异与质量边界

- [皮层边界](../../src/fnit/recon_all/mesh_refinement_gpu.py)以预备网格为起点，在法向 −0.5、0、+0.5 mm 处读取白质归一化 T1 强度。白质面用半球内表面强度中位数，软脑膜面采用归一化强度 32。梯度弱或皮层柱过短时降低权重，移动限制在 −0.18 至 +0.28 mm，平滑三轮并复查相交。单 T1 输入下 `pial.T1` 与最终 `pial` 相同。没有手工编辑时自动填充图和最终填充图也相同。
- [球面配准](../../src/fnit/recon_all/mesh_sphere_gpu.py)使用膨胀面生成个体球面。另以模板为起点，用沟深、曲率、DK 观测和局部应变从 ico2 优化到 ico6，再插值到 ico7 并检查三角形方向。半球间和被试间不能按 FreeSurfer 顶点序号直接配对。
- [多图谱](../../src/fnit/recon_all/mesh_atlas_gpu.py)读取 GCS 先验、曲率高斯分布和色表，使用同步邻域投票近似原来的串行标注过程。BA、阈值 BA 和 VPNL 经配准球面映射。小分区对空间对应较敏感。
- `ctrl_pts.mgz` 保存本方法实际使用的组织及目标强度。六帧非零掩膜与 GCA 控制点的重叠仅 0.026 和 0.062。不能据此复现 GCA 估计。
- 神经网格固定球面拓扑，`surface.defects.mgz` 记录初始网格的几何自交。两例均为空，FreeSurfer 的体积拓扑缺陷图分别有 5,842 和 4,680 个非零体素。统计表明确省略 `lhSurfaceHoles`、`rhSurfaceHoles` 和 `SurfaceHoles`，不以零值代替。
- 内置检查和独立检查均未发现同侧白质面、软脑膜面有正长度自交或互穿，四个配准球面都未发现翻转。左右皮层带合并前仍有 103 和 119 个重叠体素。检查不排除相切、共面、左右半球相交或解剖偏差。

![sub-06 同次扫描重建和原版比较](../../validation/recon_all/optimizations/20261213_h200_mesh/06.png)

![sub-07 同次扫描重建和原版比较](../../validation/recon_all/optimizations/20261213_h200_mesh/07.png)

## 6. 更新与比较记录

| 版本 | 本次改动 | 两例 CLI 秒 | 两例 DK 厚度 MAE，mm |
| --- | --- | ---: | ---: |
| [v6](MESH_GPU.md) | 默认 61 项 | 21.290 / 22.054 | 0.1399 / 0.1124 |
| v7 | 增加 77 项，原有 CPU 有序散射 | 91.645 / 98.013 | 0.1030 / 0.1178 |
| v8 | GPU 有序散射、辅助分割、稠密 RAS 转换及强度精修 | 88.082 / 82.050 | 0.0980 / 0.1189 |
| v9 | 调整两层边界的强度响应，记录逆场子步骤 | 78.482 / 83.263 | 0.1000 / 0.1073 |
| v11 | 固定表面累加顺序，显式双线性球面插值 | 95.950 / 85.853 | 0.1000 / 0.1073 |

以上为相同两例的开发迭代。v9 用同一套参数处理两例，未使用针对单例的标签校正。v8 到 v9 的第二例厚度误差下降，第一例小幅上升。更早的[完整 FNIT 路线](../../validation/recon_all/optimizations/20261016_accelerator-a-1_cbaffa_two_case/README.md)在相同扫描上分别为 0.0182 和 0.0326 mm。快速模式尚未达到这一精度。

## 7. 数据、方法与原实现

- [公开数据与许可](https://raw.githubusercontent.com/OpenNeuroDatasets/ds000114/1.0.2/dataset_description.json)，[模型、网格与原始出处](MESH_GPU.md)。
- Fischl B. FreeSurfer. *NeuroImage*, 2012. [论文](https://doi.org/10.1016/j.neuroimage.2012.01.021)，[固定版本 recon-all](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/scripts/recon-all)。
- Fischl B 等. High-resolution intersubject averaging and a coordinate system for the cortical surface. *Human Brain Mapping*, 1999. [球面配准实现](https://github.com/freesurfer/freesurfer/tree/d932c45b7941662ea380a05efef580568b98d41a/mris_register)，[分区实现](https://github.com/freesurfer/freesurfer/tree/d932c45b7941662ea380a05efef580568b98d41a/mris_ca_label)。
- Fischl B, Dale AM. Measuring the thickness of the human cerebral cortex from magnetic resonance images. *PNAS*, 2000. [厚度测量](https://doi.org/10.1073/pnas.200033797)，[表面定位实现](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/mris_make_surfaces/mris_place_surface.cpp)。
- [FNIT 重建入口](../../src/fnit/recon_all/mesh_recon_gpu.py)，[逐文件核验](../../tools/audit_mesh_extended.py)，[独立表面与体积评估](../../tools/evaluate_recon_gpu.py)。
