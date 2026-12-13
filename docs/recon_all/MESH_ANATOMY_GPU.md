# GPU 结构像预处理与白质强度归一化

[扩展重建](MESH_EXTENDED.md)使用 `use_gca=True`。v17 起扩展模式内部使用 `_run_anatomy(..., create_presurf=True)`。从构像 T1 和 SynthSeg 组织图生成 `norm` 后才计算[胼胝体](MESH_CC_GPU.md)，写出 `aseg.auto` 和 `aseg.presurf`，再提取白质脊线。扩展入口的 `seconds.anatomy` 已扣除单列的 `seconds.callosum`。独立调用默认保留原有的纯组织控制点路径，下文的双例早期对照对应这个默认值。

## 1. 功能

[run_anatomy](../../src/fnit/recon_all/mesh_anatomy_gpu.py) 从 1 mm T1w 和两幅 FNIT 组织标签图生成去颅骨影像、Talairach 仿射变换、偏场校正影像、白质强度归一化影像及去噪结果。两例公开数据中，去颅骨影像与 FreeSurfer 8.2 逐体素相同，最终 `brain.mgz` 的平均绝对强度误差为 1.09 和 1.05。**组织控制点与原版差异明显**，需要复现原顺序控制点选取时请使用[完整流程](README.md)。

```mermaid
flowchart TD
    A[orig] --> B[SynthStrip 去颅骨及填孔]
    B --> C[SynthMorph 对齐 MNI305]
    A --> D[N4 校正及强度缩放]
    C --> D
    D --> E[nu]
    E --> F[分层强度校正和三轮归一化]
    F --> G[T1]
    G --> H[brainmask]
    B --> H
    E --> I[三轮组织控制点校正]
    H --> I
    J[synthseg.rca] --> I
    I --> K[norm 和 ctrl_pts]
    K --> L[白质内部控制点及二次归一化]
    H --> L
    M[aseg.presurf] --> L
    L --> N[brain]
    N --> O[非局部均值去噪 antsdn.brain]
```

- SynthStrip 在非零包围盒外补零，边长至少 192 且为 64 的倍数。按第 99 百分位缩放强度，保留预测有符号距离小于 1 mm 的最大连通区域，填充内孔。SynthMorph 使用去颅骨影像估计仿射变换。
- N4 校正全头偏场，再用 Talairach 原点周围 50 mm 球内的强度直方图确定缩放范围。沿 LIA 网格第二轴以 5 mm 步长取 23 个厚 10 mm 的重叠窗口，拟合强度校正曲线。随后进行一轮温和校正和两轮自适应校正。并行剔除孤立控制点可能与逐点更新产生差异。
- `norm` 使用大脑白质、小脑白质和脑干内部的均匀体素，按 2 mm 间隔抽样并估计三轮平滑偏场。每轮将大脑白质第 90 百分位强度调整到 110。此实验算法省略 GCA 图谱和 EM 配准。`brain` 另在 `aseg.presurf` 白质内部选择局部高强度点，再次校正。
- 稠密体积运算使用 CUDA。CPU 负责文件、模型载入、头信息、少量参数与流程控制。沿用 FNIT 的 TF32 策略，SynthStrip 卷积与 SynthMorph 前向保留 FP32，部分统计和变换计算用 FP64。函数退出时恢复调用者的精度设置。去噪复用 [FNIT Triton 算子](ANTS_DENOISE_CUDA.md)。

### GCA 控制点和白质脊线

```mermaid
flowchart LR
    A[nu 和 brainmask] --> B[初始化并拟合 GCA 仿射]
    B --> C[筛选高先验组织及均匀邻域]
    C --> D[三轮区域强度校正]
    D --> E[norm 与六帧 ctrl_pts]
    E --> CC[扩展模式完成胼胝体五分区]
    CC --> F[沿白质距离梯度寻找局部极大值]
    F --> G[白质偏场修正和去噪]
```

- [控制点选取](../../src/fnit/recon_all/mesh_gca_gpu.py)在 2 mm 先验网格和 4 mm 节点网格上读取 GCA 的标签、均值及方差。使用标签 2、41、7、46 和 16。中心先验至少 0.6，周围 3³ 先验至少 0.5。把候选点通过 [nu 到图谱的仿射](MESH_TRANSFORMS_GPU.md)逆变换映回个体空间。
- 将每种组织的范围依次分成每轴 1、2 和 3 个区域，按局部强度极差和组织方差剔除离群点。每区至少 8 点。用图谱均值与观测强度的比值传播并平滑偏场。`ctrl_pts.mgz` 前三帧为保留点的组织编号，后三帧为图谱目标均值。局部均匀性使用并行最小极差筛查，和原程序的顺序搜索不同。区域直方图使用候选点中心位置的强度估计区域峰值。报告与六帧图保留筛选出的控制点，平滑偏场时另外剔除强度比超出四个标准差的点。
- `brain.mgz` 的初始校正使用 `aseg.presurf` 的白质掩膜，按三个轴计算平方欧氏距离变换，在局部梯度的正反两侧做线性插值和非极大值抑制，再筛除局部暗点。该距离近似替代快速行进法。模型、控制点、距离和偏场计算使用 CUDA，CPU 处理图谱解码、少量几何和文件读写。

## 2. Python 调用、资源和输入输出

按[项目主页](../../README.md)安装带 CUDA 和 Triton 的环境。阅读 [FreeSurfer 许可](../../licenses/FreeSurfer.txt)后，按 [FNIT 权重](../../src/fnit/weights.py)与[模板清单](../../src/fnit/recon_all/assets.py)从固定 Release 安装。可给两条命令追加 `--verify-only` 仅核验已有文件。

```bash
# 两个网络和一个去颅骨模板使用同一根目录
fnit-setup-weights --model synthstrip --model synthmorph-affine --dest /data/weights
fnit-setup-recon-all-assets --asset average/mni305.cor.stripped.mgz --dest /data/weights
```

```python
from pathlib import Path
from fnit.recon_all.mesh_anatomy_gpu import run_anatomy

anatomy_report = run_anatomy(
    root=Path("/data/fnit/sub-06"),       # 已生成下表中三个输入的被试目录
    weights_dir=Path("/data/weights"),    # 模型和模板的共同根目录
    device="cuda:0",                       # 当前进程可见的第一张 GPU
    use_gca=True,                          # 配准图谱并从白质内侧脊线估计偏场
)
print(anatomy_report["seconds"], anatomy_report["norm_controls"])
```

前三个参数必填。可选的 `use_gca` 默认 False，设为 True 时还需同一构像网格上的 `aseg.auto_noCCseg.mgz` 和经校验的 `average/RB_all_2020-01-02.gca`，另写 `mri/transforms/talairach.lta`，报告中的 `gca_fit` 记录仿射矩阵、拟合残差和耗时。`root` 是被试根目录，`weights_dir` 下需有 `synthstrip.1.pt`、`synthmorph.affine.2.h5` 和 `average/mni305.cor.stripped.mgz`。每次运行核验大小及 SHA-256。`device` 须明确指定 CUDA 编号。下列路径相对于 `root/mri`。所有影像均保留 `orig` 的 256³、1 mm LIA 网格。单帧强度图为 uint8。

| 文件 | 方向与内容 |
| --- | --- |
| `orig.mgz` | 输入，全头 T1w 强度图，由 FNIT 构像步骤生成 |
| `synthseg.rca.mgz` | 输入，SynthSeg 整数组织编号，使用 2、41、7、46、16 选取控制点 |
| `aseg.presurf.mgz` | 输入，表面重建前的整数组织编号，使用 2 和 41 提取左右大脑白质 |
| `synthstrip.mgz` | 输出，保留脑内原始强度的去颅骨图 |
| `transforms/talairach.xfm`、`transforms/synthmorph.mni305/aff.lta` | 输出，从被试到 MNI305 的扫描仪 RAS 仿射变换 |
| `transforms/talairach.xfm.lta` | 输出，同一变换的体素坐标表示 |
| `nu.mgz`、`T1.mgz` | 输出，偏场校正并缩放的全头图，以及进一步归一化的全头图 |
| `brainmask.mgz` | 输出，去颅骨后的 T1 强度图，含灰度值 |
| `norm.mgz` | 输出，按被试组织控制点校正后的强度图 |
| `ctrl_pts.mgz` | 输出，256³ × 6 的 float32。前 3 帧为逐轮控制点的组织编号，后 3 帧为对应目标强度，其余位置为 0 |
| `brain.mgz`、`antsdn.brain.mgz` | 输出，二次归一化的脑图及其非局部均值去噪结果 |

返回字典记录分步秒数、资源哈希、N4 迭代数、控制点数和精度策略。任何一个目标文件已存在都会停止，避免混入不同轮次的结果。

## 3. 命令行与独立核对

```bash
# 安装带 SHA-256 校验的图谱，使用已生成上游输入的新被试目录
fnit-setup-recon-all-assets --asset average/RB_all_2020-01-02.gca --dest /data/weights
python -m fnit.recon_all.mesh_anatomy_gpu /data/fnit/sub-06 --weights-dir /data/weights --device cuda:0 --use-gca
```

上一条与下列默认模式二选一。

```bash
# 与 Python 示例任选一种。位置参数为 root，--weights-dir 必填，--device 默认 cuda:0
python -m fnit.recon_all.mesh_anatomy_gpu /data/fnit/sub-06 \
  --weights-dir /data/weights --device cuda:0

# 在仓库根目录执行。依次传入 FNIT 目录、独立参考目录和新的 JSON 文件名
mkdir -p /data/check
python tools/compare_mesh_anatomy.py /data/fnit/sub-06 /data/fs/sub-06 \
  /data/check/anatomy-06.json --device cuda:0
```

[对照工具](../../tools/compare_mesh_anatomy.py)默认要求原始构像逐体素一致。可选 `--verify-native` 与 Python 的 `verify_native=True` 要求两边的 `rawavg.mgz`、`orig/001.mgz` 原始体素逐值相等且网格一致，另报告构像的差异体素数和最大灰度差。构像差异超过 1 级仍中止。两种模式都检查各幅影像网格，再计算误差、相关系数、非零区 Dice 和控制点数量。对两例分别核对后，可用 Matplotlib 离线生成下图。

```python
from pathlib import Path
from tools.compare_mesh_anatomy import render

# 每一对目录代表同一被试同一次扫描
subject_pairs = [(Path("/data/fnit") / subject, Path("/data/fs") / subject)
                 for subject in ("sub-06", "sub-07")]
render(subject_pairs, Path("/data/check/anatomy.png"))
```

## 4. 原软件对照

以下是生成独立参考结果的完整命令。FNIT 运行时不调用 FreeSurfer。参考结果仅用于事后核对。

```bash
export SUBJECTS_DIR=/data/fs
recon-all -s sub-06 -i /data/sub-06_ses-test_T1w.nii.gz -all -openmp 4 -seed 1234
```

## 5. 真实数据

### v18 三例端到端

sub-06、07、08 的结构预处理用时 17.567 / 16.761 / 16.190 秒。相对原版，参考非零区 `brain.mgz` 的强度 MAE 为 0.85131 / 0.64308 / 0.69758。原版相关命令、胼胝体与各子步骤分别列于[整例比较](MESH_EXTENDED.md)。

[三例扩展流程](MESH_EXTENDED.md)列出 GCA 配准和归一化的分步时间、脑组织与控制点误差、相关原版命令时间及图像。固定输入下的仿射检查见[变换对照](MESH_TRANSFORMS_GPU.md)。

### 早期两例独立组织控制点

使用 [OpenNeuro ds000114 v1.0.2](https://openneuro.org/datasets/ds000114/versions/1.0.2) 的 sub-06 和 sub-07，均为 ses-test。两例均参与开发。输入来自 FNIT 生成的 `orig`、`synthseg.rca` 和 `aseg.presurf`。参考为同一 T1w 的 FreeSurfer 8.2.0（d932c45）历史结果。各行按 sub-06 / sub-07 排列。平均绝对误差（MAE）统计参考影像大于 0 的体素，最大绝对误差覆盖全图，单位均为灰度级。

| 输出 | 参考非零体素数 | MAE | 最大绝对误差 |
| --- | ---: | ---: | ---: |
| synthstrip | 1,677,907 / 1,398,619 | 0 / 0 | 0 / 0 |
| nu | 5,561,021 / 6,772,417 | 0.00173 / 0.00192 | 3 / 3 |
| T1 | 5,561,021 / 6,772,417 | 0.19475 / 0.01270 | 23 / 12 |
| brainmask | 1,671,158 / 1,397,550 | 0.18277 / 0.02380 | 23 / 12 |
| norm | 1,672,689 / 1,397,693 | 2.74734 / 1.95498 | 44 / 16 |
| brain | 1,670,812 / 1,396,336 | 1.08903 / 1.04605 | 56 / 18 |
| antsdn.brain | 1,710,837 / 1,424,706 | 0.93099 / 0.92610 | 50 / 18 |

两例 `brainmask` 的非零区 Dice 分别为 0.99999970 和 1。`norm` 的平均有符号误差为 +2.02 / +1.77。`antsdn.brain` 的相关系数为 0.99898 / 0.99897，误差包含前面各步的累积差异。仿射矩阵本身未在这轮单独评分。

| 被试 | 三轮 FNIT 控制点数 | 三轮 FreeSurfer 控制点数 | 同位置且同标签的数量 |
| --- | --- | --- | --- |
| sub-06 | 11,561、26,156、26,235 | 1,298、1,828、1,801 | 186、342、322 |
| sub-07 | 10,552、24,161、24,184 | 7,535、7,971、7,913 | 638、934、925 |

图中固定 LIA 第二维索引 120。前两列是双方的 `brain`，后三列为各自对应影像的绝对强度误差，超过 10 的值以同一亮色表示。sub-06 的 `norm` 差异在皮层边缘尤其明显。

![两例脑图和归一化误差](../../validation/recon_all/optimizations/20261213_h200_mesh/anatomy.png)

单卡 NVIDIA H200，Python 3.12.3、PyTorch 2.10.0a0+b558c986e8.nv25.11、Triton 3.6.0、nibabel 5.4.2、4 个 CPU 线程。对各步同步 CUDA 后计时，包含文件读写，沿用已有编译缓存。独立计时从三个输入就绪开始，不含解释器启动、T1w 导入及组织分割。

| 环节 | sub-06 秒 | sub-07 秒 |
| --- | ---: | ---: |
| 核验与读入 | 0.755 | 0.766 |
| SynthStrip | 1.728 | 1.436 |
| Talairach 仿射 | 0.823 | 0.798 |
| N4 与 nu，均迭代 200 次 | 4.718 | 4.679 |
| T1 与 brainmask | 1.744 | 1.283 |
| norm 与 ctrl_pts | 2.571 | 2.611 |
| brain | 1.026 | 1.083 |
| 去噪 | 0.134 | 0.116 |
| **本模块全程** | **13.499** | **12.773** |

PyTorch 峰值已分配显存为 6.69 / 5.06 GB。FreeSurfer 完整 `recon-all` 历史耗时为 5,735.36 / 6,138.30 秒，环境不同且无对应子步骤独立计时，不能据此估算本模块的加速倍数。完整入口的覆盖范围和耗时见[网格重建报告](MESH_GPU.md)。

## 6. 开发记录

2026-12-13，v12 引入 GCA 控制点，v13 加入白质脊线和低强度正值保护。

以下版本均用上面两例调试，缓存与负载可能不同。保留记录以区分算法改动和运行时间波动。

| 版本 | 改动 | T1 MAE | norm MAE | 本模块秒数 |
| --- | --- | --- | --- | --- |
| A1 | 初版组织控制点 | 2.517 / 0.126 | 7.721 / 7.298 | 19.841 / 11.948 |
| A2 | 调整直方图峰值选择和初始白质强度 | 0.195 / 0.013 | 3.602 / 4.157 | 13.489 / 9.028 |
| A3 | 每轮重新固定白质第 90 百分位强度 | 0.195 / 0.013 | 2.747 / 1.955 | 13.499 / 12.773 |

## 7. 参考

- [FreeSurfer 固定版本 recon-all](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/scripts/recon-all)，[SynthMorph 实现及论文](https://surfer.nmr.mgh.harvard.edu/docs/synthmorph/)。
- Hoopes 等，2022，[SynthStrip](https://doi.org/10.1016/j.neuroimage.2022.119474)。
- Tustison 等，2010，[N4ITK](https://doi.org/10.1109/TMI.2010.2046908)。
- Manjón 等，2010，[自适应非局部均值去噪](https://doi.org/10.1002/jmri.22003)。
