# FNIT_recon_all

**一张 CUDA 显卡、一幅原始 T1w 即可重建双侧皮层。** 单人和批处理均使用同一套网格计算，输出 261 项体积、表面、配准、分区和统计文件。直接运行 `FNIT_recon_all` 即可。原来的 `backend="mesh"` 可以省略。[球面拟合、运行时间与个体网络验证](SPHERE_MSHBM.md)。

[安装与资源](#resources) · [Python](#python) · [命令行](#cli) · [输出和质控](#outputs) · [H200 单例对照](../../validation/standard/expanded/mesh_default/README.md) · [算法与各阶段说明](MESH_EXTENDED.md) · [TH3 分区灰质体积](TH3.md)

## 1. 功能和适用范围

```mermaid
flowchart TD
    A[单次三维 T1w] --> B[导入及 1 mm LIA 构像]
    B --> C[组织分割、去颅骨、偏场校正、归一化]
    B --> D[体积网络与双侧初始网格]
    C --> E[白质编辑、半球填充及辅助分割]
    C --> F[Talairach 和 MNI 变换]
    D --> E
    E --> G[精修白质面和软脑膜面、检查相交]
    D --> G
    G --> N[在平滑白质面上累加细网格路径长度]
    N --> O[拟合个体球面并恢复整体朝向]
    O --> J
    G --> K[双向表面距离、白质面采样密度与 T1w 边界校正]
    K --> I
    G --> H[皮层带、折叠图谱配准和图谱分类]
    H --> I[体积和表面分区、形态测量及统计]
    I --> J[检查 261 项结果、网格几何和运行报告]
    F --> J
```

FNIT 用自有 PyTorch 实现执行网络推理、网格变形和标签融合。CPU 负责文件读写、调度和部分数值计算。重建无需安装 FreeSurfer 或 Workbench。部分算法改写自 FreeSurfer，仍使用外置模型、图谱和几何模板。NiBabel 负责 FreeSurfer 格式读写。图谱与模型的使用须遵守各自条款。

**方法限制。** 每侧采用固定连接关系的 ico7 网格，保留个体形变和局部修复，省略原版逐个缺陷的有序遗传搜索。GCA 配准、控制点、缺陷图和球面拟合等环节采用近似方法。左右两侧分别检查网格相交。下游按原版拓扑、缺陷数或精细标签选择样本时，应先核对实际误差。文件齐全不能证明与 FreeSurfer 数值等价。

<a id="resources"></a>

## 2. 安装、输入与 Python 调用

按[项目主页](../../README.md)创建 Conda 环境。使用 Linux、支持 CUDA 的 PyTorch 和配套 Triton。请先核对[体积模型](https://huggingface.co/rphammonds/scalesurfer-v8)、[表面模型](https://huggingface.co/rphammonds/scalesurfer-surface)、[模板来源](MESH_GPU.md)、[FreeSurfer 许可](../../licenses/FreeSurfer.txt)及[第三方声明](../../THIRD_PARTY_NOTICES.md)。本流程的两套外部网络用于非商业学术研究。

```bash
conda activate fnit

# 权重和图谱放在同一根目录，网格模型和几何模板另放一个目录
weights_directory=/data/weights
mesh_directory=/data/mesh

# 准备 SynthSeg 及解剖网络、配准、分区和统计所需资源
fnit-setup-weights --model synthseg --dest "$weights_directory"
python -m fnit.recon_all.mesh_extended_gpu "$weights_directory" --download

# 从原作者固定版本获取两个网络及两个几何文件
python -m fnit.recon_all.mesh_assets "$mesh_directory" --download

# 仅校验本地内容，不下载
fnit-setup-weights --model synthseg --dest "$weights_directory" --verify-only
python -m fnit.recon_all.mesh_extended_gpu "$weights_directory"
python -m fnit.recon_all.mesh_assets "$mesh_directory"
```

安装器优先使用 [FNIT assets-v1](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/releases/tag/assets-v1) 里的授权资源。每例重建离线核对大小和 SHA-256，共 116 份，包括 [SynthSeg 的 4 份文件](../../src/fnit/weights.py)、[108 份附加权重和图谱](../../src/fnit/recon_all/mesh_extended_gpu.py)及[原作者的 4 份模型和模板](../../src/fnit/recon_all/mesh_assets.py)。不把参考被试目录放入资源目录。

<a id="python"></a>

### 单人调用

```python
from pathlib import Path
from fnit import FNIT_recon_all

reconstruction_report = FNIT_recon_all(
    t1=Path("/data/sub-06_ses-test_T1w.nii.gz"),  # 原始三维结构像
    subject_dir=Path("/data/fnit/sub-06"),       # 新目录或空目录
    weights_dir=Path("/data/weights"),           # 网络权重、图谱和查找表
    assets_dir=Path("/data/mesh"),               # 网格模型及几何模板
    device="cuda:0",                             # 当前进程可见的第一张 GPU
    threads=4,                                   # 每人的 CPU 线程预算
    profile_stages=False,                        # 需要同步剖析时设为 True
    cuda_allocator_cache="auto",                 # 保留已有 CUDA 分配器配置
)
print(reconstruction_report["total_seconds"])
print(reconstruction_report["extended_output_validation"]["present"])  # 261
print(reconstruction_report["extended_outputs"]["mri/aparc+aseg.mgz"])
```

| Python 参数 | 命令行 | 内容 |
| --- | --- | --- |
| `t1` | 位置 1 | 单帧三维 NIfTI-1 文件，.nii 或 .nii.gz，float32，斜率 1、截距 0，有效 sform。头文件空间单位为 mm，时间单位须是 sec、msec 或 usec。构像需适合 256³ 的 1 mm LIA 网格。不支持多 T1 合并、T2w、FLAIR 或纵向处理。 |
| `subject_dir` | 位置 2 | 这一例独占的新目录或空目录。失败后检查报告，另建目录重试。 |
| `weights_dir` | `--weights-dir` | 必填，前述权重及模板根目录，保留 average、subjects 等子目录。 |
| `assets_dir` | `--assets-dir` | 必填，包含两个 safetensors 文件和两个 NPZ 文件。 |
| `device` | `--device` | 默认 `cuda:0`。设备名必须带逻辑编号，调用者须关闭 CPU 和 CUDA 的 autocast。没有可用 CUDA 设备时停止。 |
| `threads` | `--threads` | 正整数，默认 4，限制 Torch 运算线程与当前调用的 Numba 线程数，退出时恢复。 |
| `profile_stages` | `--profile-stages` | 默认 False。打开后在测量阶段边界同步 CUDA，增加剖析信息和一定开销。常规分步用时已记录在 `mesh_stage_seconds`。 |
| `cuda_allocator_cache` | `--cuda-allocator-cache` | 默认 `auto`，新进程未指定策略时使用缓存，已有设置或已初始化的 CUDA 上下文保持原状。仅在初始化前显式传 `enabled` 或 `disabled`。 |
| `backend` | `--backend` | 默认且仅接受 `mesh`，用于兼容之前显式选择网格的调用。旧后端、原生程序目录和单步后端选择参数已移除。 |

### 多人调用

`run_recon_all_python_batch` 用独立进程调用同一单人入口。每张卡依次处理分给它的任务，不同卡可同时工作。返回报告列表的顺序与输入一致。任务出现错误时抛出汇总异常。

```python
from pathlib import Path
from fnit.recon_all import run_recon_all_python_batch

reconstruction_jobs = [
    {
        "t1": Path(f"/data/{subject}_ses-test_T1w.nii.gz"),
        "subject_dir": Path("/data/fnit/batch") / subject,
    }
    for subject in ("sub-06", "sub-07")
]

subject_reports = run_recon_all_python_batch(
    jobs=reconstruction_jobs,             # 每项只提供 t1 和 subject_dir，目录不能重叠
    weights_dir=Path("/data/weights"),     # 所有被试共用只读资源
    assets_dir=Path("/data/mesh"),
    devices=("cuda:0",),                  # 默认单卡，有两张卡时可写 ("cuda:0", "cuda:1")
    threads=4,                            # 每个子进程的预算
)
```

`devices` 是互不重复的逻辑设备名组成的非空序列，替代单人参数 `device`。其余关键字与单人入口相同。

<a id="outputs"></a>

### 输出与质量检查

| 位置 | 如何解读 |
| --- | --- |
| `mri/` | `orig/001.mgz` 为原始网格，`orig.mgz` 为构像。另有去颅骨及归一化影像、`aseg.mgz`、`ribbon.mgz`、`aparc+aseg.mgz`、`wmparc.mgz` 和多套图谱体积分区。`transforms/` 含线性变换、MNI 正逆场，位移按 scanner RAS 毫米计。 |
| `surf/` | 左侧 lh、右侧 rh。最终白质面、软脑膜面采用 tkReg RAS 毫米坐标，每侧 163,842 个顶点与 327,680 个三角面。`lh.sphere` 和 `rh.sphere` 记录个体皮层展开后的坐标，`lh.sphere.reg` 和 `rh.sphere.reg` 记录折叠图谱对应的坐标。两组球面半径均为 100 mm，沿用白质面的顶点及三角形顺序。 |
| `label/` | DK、DKT、Destrieux、BA、阈值 BA 和 VPNL 的逐顶点注释、个体掩膜与色表。 |
| `stats/` | 全脑和分区统计。厚度单位 mm、面积 mm²、体积 mm³。 |
| `fnit-native-free-run.json` | 公开入口返回的报告。检查 `status="complete"`、`profile="single-t1-mesh-261"`、`mesh_validation` 及两套清单的检查结果。`outputs` 的 138 项已包括在 `extended_outputs` 的 261 项中。 |
| `mesh_report.json` | 模型与输入摘要、各阶段秒数、显存和表面诊断。固定拓扑流程保留 `complete_recon_all=false`。独立参考评分另行运行。 |

Linux 主机若将透明大页设为 `always`，Python 和命令行会在重建期间尝试为本进程临时禁用透明大页，退出时恢复。`page_policy` 记录实际策略。

完整路径见[文件清单](../../src/fnit/recon_all/mesh_outputs.py)。数值检查含面片顺序、Euler 数、开边、白质面和软脑膜面自交以及配准球面翻转。若用于[表面 fMRI](../fmri/surface.md)，还需要与重建网格对应的左右中层面。面积文件 `area.mid` 不能充当中层面坐标。

<a id="cli"></a>

## 3. 命令行调用

```bash
# 和单人 Python 示例计算相同，另用空的输出目录
time FNIT_recon_all /data/sub-06_ses-test_T1w.nii.gz /data/fnit/cli/sub-06 \
  --weights-dir /data/weights --assets-dir /data/mesh --device cuda:0 --threads 4
```

迁移旧脚本时统一调用 `FNIT_recon_all`，保留输入、输出、两组资源路径和硬件参数，去掉早期的扩展模式开关。旧资源目录如果只包含原生流程的模板，先按[资源清单](#resources)补齐。

## 4. 原软件与独立评分

```bash
# 仅在有相应许可的独立 FreeSurfer 8.2.0 环境生成参考
export SUBJECTS_DIR=/data/fs
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1
recon-all -i /data/sub-06_ses-test_T1w.nii.gz -s sub-06 -all -openmp 4 -seed 1234

# 两边完成后，在 FNIT 仓库根目录用同一幅 T1w 的两套输出评分
python tools/audit_mesh_compat.py /data/fnit/sub-06 /data/fs/sub-06 /data/compat.json
python tools/evaluate_recon_gpu.py --candidate /data/fnit/sub-06 --reference /data/fs/sub-06 \
  --output /data/scores.json --figure /data/compare.png
python validation/recon_all/dk_error_decomposition.py \
  --candidate /data/fnit/sub-06 --reference /data/fs/sub-06 --surfaces --output /data/dk.json
```

这里的候选目录取自单人 Python 示例。命令行示例产生的目录为 `/data/fnit/cli/sub-06`。原版环境与 FNIT 分开，参考目录只在重建结束后用于评分。

## 5. 精度与速度

### 网格与厚度的十人配对验证

标准十人新旧版都通过完整重建，白质面、软脑膜面和球面文件逐一相同。相对 FreeSurfer 8.2.0，68 区厚度平均绝对误差从 0.09361 降至 0.09063 mm，区域灰质体积平均绝对误差从 314.79 升至 322.17 mm³。H200 上完整命令平均用时从 91.76 降至 90.69 秒，FreeSurfer 四线程为 3783.74 秒。另有 4 人的 9 次历史失败扫描均通过本次质控。

[查看十人脑图、逐区误差、计时与跨扫描仪复测](MESH_THICKNESS.md) · [组级数据](../../validation/recon_all/optimizations/20261221_thickness/summary.json)

[球面拟合、运行时间与个体网络验证](SPHERE_MSHBM.md) 记录同一 T1w 的配对结果。分别报告重建与两次 fMRI 表面投影的耗时、结构分区精度、MS-HBM 跨日重测和流程间一致性。用新版本重建后，请从新目录生成中层面及注册球面，以免读到旧的球面缓存。

### 历史基准 · e9091019 的单人 H200 对照

[本次测试](../../validation/standard/expanded/mesh_default/README.md)使用 [OpenNeuro ds000114 v1.0.2](https://openneuro.org/datasets/ds000114/versions/1.0.2) 的 sub-06、ses-test 原始 T1w。4 个 CPU 线程，采用 FP32、TF32，保留特定几何运算的 FP64。本次默认重建的 PyTorch 峰值分配 15.30 GB、峰值保留 18.15 GB。

| 命令 | 用时，秒 | aseg，37 区 | aparc+aseg，103 区 | DK 皮层，68 区 |
| --- | ---: | ---: | ---: | ---: |
| [此前显式指定 mesh](../../validation/standard/expanded/standalone/README.md) | 86.471 | 0.995436 | 0.912800 | 0.868745 |
| 单入口候选，含系统调用跟踪 | 99.055 | 0.995436 | 0.912800 | 0.868745 |
| **默认重建，不传后端选项** | **81.707** | **0.995436** | **0.912800** | **0.868745** |

精度为对 FreeSurfer 8.2.0 的体积宏 Dice，排除背景，单边出现的标签计零。DK 取左右各 34 区。原版同输入存档耗时 5,735.363 秒，运行环境及算法有差异。三次 FNIT 计算使用同一人，系统跟踪和共享节点负载均会影响耗时。此次公开接口内部用时 80.058 秒，完整命令低于两分钟，**DK68 宏 Dice 未达到 0.99**。

| 默认重建阶段 | 秒 | 默认重建阶段 | 秒 |
| --- | ---: | --- | ---: |
| 预检 | 4.420 | 读入与构像 | 3.018 |
| SynthSeg | 1.520 | 结构预处理 | 9.886 |
| 胼胝体 | 0.718 | 辅助分割和配准 | 19.152 |
| 白质处理 | 2.541 | 拓扑测量 | 3.015 |
| 表面精修 | 1.361 | 球面配准 | 4.325 |
| DK 分类 | 1.610 | **完整命令** | **81.707** |

表中节选内部计时。端到端还包括启动、其他计算、文件写入和校验。详见[逐阶段计时和分区指标](../../validation/standard/expanded/mesh_default/results.json)、[原软件阶段对照的历史三例](MESH_EXTENDED.md#分步用时)及 [68 区误差分解方法](MESH_DK68.md)。

![上排为 FreeSurfer，中排为 FNIT，下排为体素标签差异](../../validation/standard/expanded/mesh_default/sub06.png)

## 6. 版本和基准记录

- 2026-12-21　默认在局部相交时尝试修复，复核全半球。厚度加入白质面局部采样密度与 T1w 边界信号校正。详见[十人测试、跨扫描仪复测及脑图](MESH_THICKNESS.md)。

- 2026-12-16　原生球面拟合平滑白质面的路径长度。配准球面在同序参考网格上独立求解。详见[球面拟合、运行时间与个体网络验证](SPHERE_MSHBM.md)。

- 2026-12-15，单人和批处理统一使用网格流程，移除旧混合与有序重建入口。此次复测一人。旧算法、安装说明及比较记录保存在[切换前版本](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/tree/a1e66d96f56bfe487965e641d14c519974f30aba/docs/recon_all)。
- 2026-12-15，[同人重建计时核查](../../validation/standard/expanded/standalone/README.md)记录了 Linux 透明大页策略对命令用时的影响。
- 2026-12-14，[前版双队列十例](MESH_PRECISION_1214.md)全部通过网格检查，命令行中位数 98.73 秒。该组沿用当时的显式网格入口，此次切换未重跑十人。

## 7. 参考文献与原实现

- Fischl B. FreeSurfer. *NeuroImage*, 2012. [论文](https://doi.org/10.1016/j.neuroimage.2012.01.021) · [FreeSurfer 8.2.0 源码](https://github.com/freesurfer/freesurfer/tree/d932c45b7941662ea380a05efef580568b98d41a) · [recon-all 脚本](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/scripts/recon-all)。
- Fischl B, Dale AM. Measuring the thickness of the human cerebral cortex from magnetic resonance images. *PNAS*, 2000. [论文](https://doi.org/10.1073/pnas.200033797)。
- Desikan RS 等. An automated labeling system for subdividing the human cerebral cortex on MRI scans into gyral based regions of interest. *NeuroImage*, 2006. [论文](https://doi.org/10.1016/j.neuroimage.2006.01.021)。
- Billot B 等. SynthSeg. *Medical Image Analysis*, 2023. [论文](https://doi.org/10.1016/j.media.2023.102789) · [原作者源码](https://github.com/BBillot/SynthSeg)。
- Hammonds 等，[ScaleSurfer 架构与模板](https://github.com/voytekresearch/scalesurfer/tree/b102700ed680c2b051e9627b10b33bab5a3a663d) · [模型与许可说明](MESH_GPU.md)。
