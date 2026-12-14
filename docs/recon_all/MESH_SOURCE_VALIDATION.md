# 单人 T1 重建的 CUDA 实现与 FreeSurfer 8.2.0 源码核对

> 本页为 [ef461c5a](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/tree/ef461c5a45f782ef8025d4e6fbc42774cd1375c6) 发布时的十人记录，含第 9 人的失败与重试。更新后的同一队列见[68 区实测与分步归因](MESH_DK68.md)。

## 1. 功能、边界和实测结论

`FNIT_recon_all` 的 `backend="mesh"` 从单幅 T1w 开始，在一个进程内完成构像、去颅骨、分割、双侧表面、图谱配准、分区和统计。保留旧调用的默认值。指定网格配方后，不允许混用有序拓扑搜索选项或外部原生程序。缺模型、残留交叉或输出不全会报错。

**10 人均在 300 秒内完成重建，9 人首次通过，1 人修复后通过。成功运行的中位耗时为 121.42 秒，逐人加速比中位数为 29.80×。** 这一耗时覆盖 261 项科研文件，其中包含标准 138 项。学习网格跳过了原版逐缺陷遗传搜索，表面顶点和图谱输入存在区别，尚未达到原版全链数值等价。需要有序遗传搜索时使用同一函数的 `backend="python", topology_backend="python-ga"`。原版程序只在独立参考环境运行。

```mermaid
flowchart LR
  T[原始 T1w] --> A[构像与 SynthSeg]
  A --> W[组织归一化与白质处理]
  A --> V[体积网络与模板形变]
  W --> F[初始表面和边界定位]
  V --> F
  F --> P[软脑膜面修正与交叉检查]
  P --> R[球面配准和皮层分类]
  R --> M[组织与图谱投影]
  M --> S[形态统计和 261 项读回]
  S --> Q[138 项清单及闭合网格复核]
```

## 2. Python 调用

在[项目 Conda 环境](../../README.md)下准备[网格模型及扩展资源](MESH_EXTENDED.md)。网络只用于授权范围内的非商业学术研究，使用前核对模型原作者和图谱条款。主程序离线验证 116 个文件的大小与 SHA-256，不自动下载。沿用 FP32/TF32 与已有敏感计算的 FP32/FP64 规则。

```python
from pathlib import Path
from fnit.recon_all import FNIT_recon_all

# 每次重建都使用空目录，参考文件另放。
reconstruction = FNIT_recon_all(
    t1=Path("/data/subject_T1w.nii.gz"),
    subject_dir=Path("/data/fnit/subject"),
    weights_dir=Path("/data/weights"),
    assets_dir=Path("/data/mesh"),
    device="cuda:0",
    threads=4,
    backend="mesh",
)
print(reconstruction["total_seconds"], reconstruction["mesh_validation"])
```

| 参数 | 含义 |
|---|---|
| `t1` | 一幅三维、单帧、带有效空间几何的原始 T1w，例如 NIfTI。构像目标为 256³、1 mm、LIA。 |
| `subject_dir` | 空目录或尚未创建的输出路径，不覆盖已有重建。 |
| `weights_dir` | 含 SynthSeg、辅助网络、GCA/GCS 图谱及模板的扩展资源根目录。 |
| `assets_dir` | 此配方使用原作者的两个 safetensors 和两个 NPZ 文件，清单见 [mesh_assets.py](../../src/fnit/recon_all/mesh_assets.py)。 |
| `device` | 带序号的 CUDA 设备，默认 `cuda:0`。未启用半精度。 |
| `threads` | Torch 和 Numba 线程预算，默认 4，退出时恢复调用者设置。 |
| `backend` | 单例调用传 `mesh`。这项选择仅适用于此处的单例入口。 |
| `profile_stages` | 默认关闭。开启时在阶段边界同步 CUDA，并记录剖析信息。 |
| `cuda_allocator_cache` | `auto` 在新进程沿用 PyTorch 的缓存分配器。显式 `enabled` 或 `disabled` 须在 CUDA 初始化前指定。 |

其他有序配方特有的参数保持默认值，不能传入原生程序目录。输出按四个子目录组织。**mri** 保存组织、分区、皮层带和空间变换，**surf** 保存双侧顶点、三角面及厚度等形态图，**label** 保存皮层掩膜和注释，**stats** 保存脑区统计。详见[逐文件清单](../../src/fnit/recon_all/mesh_outputs.py)。表面坐标为 tkReg RAS 毫米，顶点编号仅在同一套网格内对应。

`fnit-native-free-run.json` 中的 `status` 记录本次配方执行状态，`output_validation` 和 `extended_output_validation` 分别核对 138 和 261 项。两者是包含关系。`mesh_validation` 记录共同面序、Euler 数、开边与交叉，`stage_program_boundary` 记录外部程序检查。网格原始报告 `mesh_report.json` 保留 `complete_recon_all=false`，主报告明确 `genetic_search=false`。独立参考评分在退出后进行，`numeric_validation` 不会因文件齐全自动通过。

## 3. 命令行

```bash
# 与上面的 Python 示例分开运行，另设输出目录
fnit-recon-all /data/subject_T1w.nii.gz /data/fnit/subject_cli \
    --weights-dir /data/weights --assets-dir /data/mesh \
    --backend mesh --device cuda:0 --threads 4
```

## 4. 官方独立参考与源码核对

```bash
# 仅用于独立的、具备有效许可的 FreeSurfer 8.2.0 评估环境
recon-all -i /data/subject_T1w.nii.gz -s subject -sd /data/reference -all -openmp 4 -gpu
```

以 H200 原版的构建号 [d932c45](https://github.com/freesurfer/freesurfer/commit/d932c45b7941662ea380a05efef580568b98d41a) 为准，并核对实测 `scripts/recon-all.log`。原版 SynthStrip、SynthSeg 均有 H200 进程采样。拓扑、配准和统计等仍包含 CPU 计算，整例属于混合流程。

| 阶段及原版源码 | 关键依赖 | 本次处理与等价性 |
|---|---|---|
| [白质填充、网格化与快速球面](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/scripts/recon-all#L3370-L3700) | 每个半球的填充标签决定初始连通性、顶点数与面序 | 学习网格以 ico7 连通性为起点，每侧 163842 个顶点。输出路径可以对齐，顶点序列不等价。 |
| [拓扑修复](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/scripts/recon-all#L3727-L3750)、[有序重连](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/utils/mrisurf_defect.cpp#L7038)、[遗传搜索](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/utils/mrisurf_defect.cpp#L12132-L13296) | 实测每侧单线程、`-ga -seed 1234`。接受边会改变后续阻挡关系，候选反馈改变选择、变异和终止。之后[重划分三轮](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/scripts/recon-all#L3832-L3846)。 | 保序路径只批量收集已确定的边，保留查询顺序、首个阻挡、随机调用和完整状态检查。学习网格走独立形变、缺陷图及交叉修复。 |
| [白质面和软脑膜面](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/mris_make_surfaces/mris_place_surface.cpp#L536-L869)、[边界搜索](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/utils/mrisurf_mri.cpp#L1576-L1611) | 目标搜索和几何定位使用不同亮区处理。沿法向在多个尺度搜索，平滑目标，再更新几何。官方还固定内侧壁。 | 快速路线对两侧分别估计受试者的信号和斜率，在末次修复后追加一次阻尼校正。每个顶点位移限于 0.18 mm，再做局部平滑和交叉检测。这不是完整的多轮官方定位过程。 |
| [球面匹配](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/utils/mrisurf_integrate.cpp#L861-L930)、[皮层分类](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/mris_ca_label/mris_ca_label.cpp#L209-L276)、[Gibbs](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/utils/gcsa.cpp#L1299-L1436) | 特征、曲率、图谱节点索引和更新顺序共同影响分区。有序 Gibbs 更新使用刚修订的邻域标签。 | 快速路线保留已有折叠和图谱模型，纠正球心与无支持顶点误投第一类的问题。完整分类路径复用按原顺序构建的邻接表。 |
| [厚度](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/utils/mrisurf_metricProperties.cpp#L7093)、[体素标签](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/mri_aparc2aseg/mri_surf2volseg.cpp#L481-L829) | 双向厚度使用 20 跳邻域、方向约束和 5 mm 上限。标签投影区分白质面与软脑膜面法向，按皮层掩膜选点，白质限距 5 mm。 | 支持双侧不同面序和实际皮层掩膜。只在下述同输入五步测试中证明标签值一致。 |
| [质控](../../src/fnit/recon_all/mesh_validation_grid.py) | 共享顶点排除，可能相交的三角形不能漏检 | CUDA 将浮点包围盒映射到覆盖的全部 1 mm 网格单元，只在首个共享单元生成一个面片对。FP64 保守排除可确定分离的三角形，保留原区间与共面判据。 |

### 保持算法语义的 GPU 路线

1. 先固定构像网格、白质标签、顶点和有序面表。将只读边表、MRI 与图谱常驻显存，按缺陷建立局部邻接和写入集合。双侧独立执行。单侧冲突的边按原序提交，GPU 并发判定候选阻挡，再对原始索引做最小值归约。提交后重新核对受影响行。
2. 固定搜索的随机序列与停机规则。批量处理独立的法线、曲率、距离场及 MRI 采样。保持原浮点归约顺序，临界比较采用原精度判据。用逐候选分数、每代决策、随机调用和最终状态摘要验收，不能缩减种群或提前停止来满足时间预算。
3. 用相同的每侧强度阈值、皮层范围和目标搜索图复验白质面与软脑膜面。批量算顶点目标与梯度，按原顺序处理有相交依赖的更新。内侧壁允许的白质面接触与真实穿透应分别检查。
4. 先把球面变形和先验节点对应关系核准，再评估原序 Gibbs。末端复用下文已经通过验证的投影。每个阶段先与同输入原版比对，再从原始 T1 独立重建，避免把上游参考泄漏进候选。

其中冲突调度、完整表面更新与有序分类的全 GPU 实现仍在设计阶段。首例仅左侧就评估 9241 次。即使把整例 300 秒都分给这一侧，每次平均上限也只有 32.46 毫秒，还未计其余步骤。不能从局部核的提速直接推算完整有序算法达到五分钟。


## 5. 真实数据、计时和精度

### 5.1 十人端到端测量

[OpenNeuro ds000114 1.0.2](https://openneuro.org/datasets/ds000114/versions/1.0.2) 的前十人，均使用 ses-test 原始 T1w。两端按输入 SHA-256 配对，单卡 H200、4 个 CPU 线程，分时运行。参考为同机已经完成的 FreeSurfer 8.2.0。每人取一次完整通过质控的运行，从进程启动到退出，含初始化、文件写出及内部质控，排除排队和独立评分。没有使用受试者的参考分割、模板变换或中间结果生成快速重建。第 1–3 人使用 v3，第 4–8、10 人使用 v5，第 9 人首次使用 v5，修复后使用 v6。三版均从同一基础提交开发。候选源文件的摘要见下方记录。该批用于开发和复验，未验证外部泛化。

| 人 | 原版秒 | FNIT 秒 | 原版 / FNIT | aseg | aparc+aseg | wmparc | 厚度 MAE | 白质面均距 | 软脑膜面均距 | 严格通过 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 01 | 3700.31 | 117.28 | 31.55× | 0.995062 | 0.912549 | 0.895517 | 0.08297 | 0.38434 | 0.44442 | 5/138 |
| 02 | 3456.25 | 103.73 | 33.32× | 0.992489 | 0.917434 | 0.904314 | 0.08841 | 0.37613 | 0.43103 | 3/138 |
| 03 | 3068.01 | 120.41 | 25.48× | 0.993613 | 0.920170 | 0.905641 | 0.10294 | 0.37574 | 0.42214 | 4/138 |
| 04 | 3789.19 | 129.17 | 29.34× | 0.987263 | 0.911899 | 0.897884 | 0.09284 | 0.39643 | 0.45600 | 3/138 |
| 05 | 3764.47 | 129.00 | 29.18× | 0.971792 | 0.917957 | 0.911257 | 0.09388 | 0.38388 | 0.43637 | 4/138 |
| 06 | 3704.33 | 122.43 | 30.26× | 0.995295 | 0.908466 | 0.893433 | 0.11312 | 0.40657 | 0.47397 | 4/138 |
| 07 | 4573.45 | 138.94 | 32.92× | 0.995834 | 0.913201 | 0.900878 | 0.11371 | 0.38015 | 0.43928 | 4/138 |
| 08 | 3667.34 | 134.10 | 27.35× | 0.980577 | 0.913534 | 0.905335 | 0.08222 | 0.39401 | 0.44902 | 3/138 |
| 09 | 5024.89 | 104.64 | 48.02× | 0.996008 | 0.923120 | 0.908443 | 0.09596 | 0.38209 | 0.44235 | 3/138 |
| 10 | 2860.96 | 120.38 | 23.77× | 0.995162 | 0.909175 | 0.894653 | 0.11165 | 0.37487 | 0.44661 | 3/138 |
| 中位数 | 3702.32 | 121.42 | 29.80× | 0.994337 | 0.913368 | 0.902596 | 0.09492 | 0.38298 | 0.44339 | — |

表中耗时为成功进程的墙钟时间，加速比按每人原版秒数除以 FNIT 秒数计算。成功运行范围为 103.73–138.94 秒，其中 3 人低于 120 秒。第 9 人首次运行失败，另耗时 120.14 秒。把失败和重试的进程时间相加，该例用时 224.78 秒，十人中位数为 125.72 秒，逐人加速比中位数为 29.26×。此项累计不含排队和修复代码所用的时间。

逐一读回十人两端的原始分割文件，按标签重新统计交集和体素数。三项宏 Dice 共 30 个结果均与原评分一致。

步骤完整和数值一致分别评分。每人 261 个科研文件齐全，左右网格闭合，Euler 数均为 2，白质面和软脑膜面检查通过。标准 138 项按[同一严格评分器](../../validation/recon_all/python_gpu_port/compare_complete_subject.py)累计通过 **36/1380**。顶点数量或面序不同即不能逐点相等。峰值为进程采样最大值 17934 MiB。三项分割按双方非零标签并集计算宏 Dice，单边缺失计零。厚度误差为 68 个皮层区平均厚度的绝对差均值。表面距离为双向最近顶点距离，单位均为 mm。

第 5 人的白质低信号小标签 77 在参考中有 5 个体素，候选中有 9 个，重叠 1 个，Dice 为 0.142857。该人的 aseg 微 Dice 为 0.982941。保留全部标签和失败检查，未使用排除小区后的分数。

![同一次 T1 的标签和与官方结果的差异](../../validation/recon_all/optimizations/20261214_mesh/coronal.png)

第 3 人冠状位，固定同一层面和显示窗口。上排从左至右是官方、有序拓扑、原快速网格和本次修正。下排橙色为与官方不同的标签。全脑指标按原始三维体积计算。

### 5.2 三人同输入前后对照

| 对官方的指标中位数 | 既有网格 → 本次网格 | 有序拓扑冻结版 575feaf4 |
|---|---:|---:|
| aseg 宏 Dice | 0.993562 → 0.993613 | 0.998108 |
| aparc+aseg 宏 Dice | 0.916680 → 0.917434 | 0.964510 |
| wmparc 宏 Dice | 0.903972 → 0.904314 | 0.958329 |
| 软脑膜面均距 mm | 0.435549 → 0.431029 | 0.318902 |
| 68 区厚度 MAE mm | 0.088206 → 0.088412 | 0.025147 |
| 进程时间 s | 80.93 → 117.28 | 9761.09 |

原网格时间不含新增的独立网格读回检查。新网格的三项宏 Dice 在前三人均小幅上升，软脑膜面均距均下降。第 1 人厚度误差下降，第 2、3 人上升，第 3 人由 0.09147 增至 0.10294 mm。原有序版本的定位和分区仍更接近参考。

单独改变第 1 人球面配准的末级曲率输入，改用 smoothwm 后，aparc+aseg Dice 从 0.912556 降至 0.911998，未采用。另在两人的原快速球面上复验 FNIT 有序 GCSA 分类，DK 平均宏 Dice 从 0.914276 降至 0.911532。单换分类器没有修复前级几何差异。

### 5.3 同输入的 GPU 投影验证

单独给定官方上游的 `aseg.presurf.hypos`、皮层带、白质面、软脑膜面、皮层掩膜和注释。第一步后只读取本次生成的各级分割。GPU 进程退出后离线读回原版目标文件和 FSTIME 日志。两端分别按步骤计时，FNIT 包含各步文件读写、计算、首次编译和同步，排除独立进程启动及摘要核对。

| 输出 | 官方秒 | FNIT 秒 | 比值中位数 | 3 人差异体素合计 |
|---|---:|---:|---:|---:|
| `aseg.mgz` | 3.070 | 2.964 | 1.019× | 0 |
| `aparc+aseg.mgz` | 26.140 | 2.143 | 11.890× | 0 |
| `aparc.a2009s+aseg.mgz` | 27.680 | 2.141 | 12.899× | 0 |
| `aparc.DKTatlas+aseg.mgz` | 27.560 | 2.046 | 12.897× | 0 |
| `wmparc.mgz` | 11.920 | 1.979 | 6.022× | 0 |
| 五步之和的中位数 | 96.420 | 11.228 | 8.368× | 0 |

15 张体积共 251658240 个体素的标签值和几何一致。这项比较只覆盖投影阶段，未检验上游表面是否等价。

```bash
# subject 为单个完整独立原版目录，out 必须是独立新目录
python validation/recon_all/replay_projection.py gpu --subject /data/reference/subject --out /data/verify/subject --device cuda:0
python validation/recon_all/replay_projection.py score --subject /data/reference/subject --out /data/verify/subject
```

`gpu` 生成五张 MGZ 和 `candidate.json`。参数 `--subject` 指定上游文件根目录，`--out` 指定全新候选目录，`--device` 为单卡编号。第二条命令按候选回执核验源码、输入及产物，读取同机 `scripts/recon-all.log`，写出 `paired.json`。评分只需前两项路径。

### 5.4 分步诊断

5 人网格回读检查采用相同输入分别执行原 CPU 判据和 CUDA 候选筛选，CPU 和 GPU 运行后的每项检查结果相同。两端耗时中位数分别为 54.72 秒和 11.86 秒。分时复验受共享资源和文件缓存影响。

<details><summary>10 人快速重建逐阶段耗时中位数</summary>

| FNIT 阶段 | 秒 |
|---|---:|
| `preflight` | 5.101 |
| `import_conform` | 4.062 |
| `synthseg` | 2.417 |
| `anatomy` | 17.914 |
| `callosum` | 0.901 |
| `auxiliary` | 23.964 |
| `aparc_aseg` | 0.779 |
| `deformation_and_intersections` | 1.781 |
| `white_matter` | 4.341 |
| `transforms` | 0.454 |
| `initial_surfaces` | 0.928 |
| `topology` | 5.041 |
| `surface_refinement` | 4.170 |
| `lh_annotation_and_surfaces` | 0.039 |
| `lh_morphometry` | 1.644 |
| `lh_folding` | 1.327 |
| `rh_annotation_and_surfaces` | 0.052 |
| `rh_morphometry` | 1.490 |
| `rh_folding` | 1.290 |
| `registration` | 4.654 |
| `dk_parcellation` | 3.843 |
| `dk_export` | 0.967 |
| `ribbon_aseg` | 2.101 |
| `wmparc` | 0.423 |
| `label_projection` | 3.435 |
| `atlases` | 9.190 |
| `morphometry_extra` | 1.760 |
| `volume_statistics` | 1.108 |
| `mesh_validation` | 11.860 |

内部阶段不含所有启动和退出开销。各阶段中位数之和不能代替端到端实测值。与原版逐项同口径的五步投影计时见上表。

</details>

完整保序路径另做第 1 人左半球首缺陷复验。新版本只批量收集已决定的边，延迟生成诊断字典，保留拓扑容量校验、顺序及分数计算。与前一次 FNIT 计时相比，含准备及最终处理从 613.091 降至 544.951 秒，约 1.125×。841 次候选分数的 SHA-256、终止决策和最终 38 项状态摘要相同。此项在 H200 主机的两核 CPU 上执行，仅代表一个缺陷，未计为新整例。

### 5.5 初始表面局部交叉的复验

同一批数据的第 9 人在第一次运行中用时 120.14 秒。虽然写出了 261 份文件，左侧白质面和软脑膜面仍然交叉，质控返回失败。第 5.1 节单列了此次失败的时间成本。

[初始表面修复](../../src/fnit/recon_all/mesh_collisions_gpu.py)的输入是同一半球白质面和软脑膜面的顶点坐标及共用三角面。原有 24 轮通过中间面的法线校正两面间距。在该例左侧继续用这一更新方式做至 112 轮，仍有 4 个白质面顶点和 4 个软脑膜面顶点涉及两面交叉。新的处理只在前 24 轮后仍有交叉时触发。先局部平滑自交区，再将两侧各自的法线位移在邻域平均两次。单轮每侧最多移动 0.10 mm（平滑位移另计），最多追加 24 轮。每轮重新检查两个完整表面的自交及双向穿越。全部通过才接受，精修和写盘后的独立检查保持不变。调用和参数见第 2、3 节。

从原始 T1w 重新运行，第 9 人左侧在第 36 轮通过修复。初始表面与最终表面四项检查全部归零。端到端用时 104.64 秒，进程峰值采样 15808 MiB，读回 261 项，其中标准 138 项齐全。第 5.1 节采用该次成功结果。其余九人的首次记录均在原有轮数内通过或无须触发修复，未将这些记录当作新版本重跑。

## 6. 更新记录

- 2026-12-14，完成十人端到端复验，补充分割读回和重试成本。前五人统计见[此前记录](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/blob/0335bcabd9c45fe3df6dda20474d081866424977/docs/recon_all/MESH_SOURCE_VALIDATION.md)。
- 2026-12-14，补充初始双表面交叉的局部修复及第 9 人失败后复验，见第 5.5 节。
- 2026-12-14，本次通过单例入口提供明确网格选项，加入 FP64 网格检查、皮层定位修正、图谱先验球心校正、独立拓扑投影复验和保序搜索优化。修复有序边缓存诊断器未接受当前球面参数的接口问题。
- 2026-12-14，[原完整路线提速及构像修复](README.md#5-最新精度和运行时间)。保留前次原始评分，单例测试不并入十人冻结队列。
- 2026-12-13，[网格路线的早期版本和方法](MESH_EXTENDED.md)。

## 7. 数据、文献和实现

[脱敏明细与源码摘要](../../validation/recon_all/optimizations/20261214_mesh/summary.json) · [十人 CSV](../../validation/recon_all/optimizations/20261214_mesh/timings.csv) · [统一入口](../../src/fnit/recon_all/native_free.py) · [网格实现与其他参考文献](MESH_EXTENDED.md) · [FreeSurfer 源码](https://github.com/freesurfer/freesurfer/tree/d932c45b7941662ea380a05efef580568b98d41a)

- Dale AM, Fischl B, Sereno MI. Cortical surface-based analysis I. Segmentation and surface reconstruction. NeuroImage, 1999. [DOI](https://doi.org/10.1006/nimg.1998.0395)
- Fischl B, Sereno MI, Dale AM. Cortical surface-based analysis II. Inflation, flattening, and a surface-based coordinate system. NeuroImage, 1999. [DOI](https://doi.org/10.1006/nimg.1998.0396)
- Desikan RS et al. An automated labeling system for subdividing the human cerebral cortex on MRI scans into gyral based regions of interest. NeuroImage, 2006. [DOI](https://doi.org/10.1016/j.neuroimage.2006.01.021)
