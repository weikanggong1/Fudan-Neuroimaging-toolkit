# GPU 白质分割和半球填充

当前 `thresholds` 还返回 `wm_mean`、`wm_std`、`gm_mean`、`gm_std`，分别是白质和灰质交界样本的均值与总体标准差，单位为去噪后影像强度。[变换与分割记录](MESH_TRANSFORMS_GPU.md)据此写入本例的 `segment.dat`。

## 1. 功能

`run_wm` 根据单幅 T1w 的强度图、初步解剖分割和初步皮层带，生成白质分割、按解剖标签编辑的白质、局部连接修复结果与左右半球填充图。它在初步皮层带之后运行，白质面精修可直接使用生成的 `wm.mgz`。不需要最终的 aseg、aparc+aseg 或 wmparc。

```mermaid
flowchart LR
    A[去噪脑图] --> B[两次局部直方图分割]
    C[解剖分割和初步皮层带] --> D[皮层下和内侧颞叶编辑]
    B --> D
    D --> H[复核高信号候选能否连入半球]
    H --> E[修复局部边和角连接]
    E --> F[按半球分配与连通域筛选]
    F --> G[填补内部孔洞]
```

两轮强度分割和 13³ 邻域直方图复用 FNIT 的 [mri_segment](../../src/fnit/recon_all/mri_segment.py) 与 [GPU 直方图](../../src/fnit/recon_all/mri_segment_histogram_torch.py)。未决体素根据局部强度和邻点支持判定。编辑阶段复用 [WM 与 aseg 编辑](../../src/fnit/recon_all/edit_wm_aseg_torch.py) 中的海马下缘、颞叶上缘、内嗅区、杏仁核与大脑皮层交界规则。局部连接修复沿用 [pretess](../../src/fnit/recon_all/pretess_python.py) 的三个模式，方向之间顺序更新，同一方向内同时提交。半球归属优先按 aseg 赋值，其次按初步皮层带，再用 26 邻域投票。每侧保留最大的 18 连通分量，并填补与外界不连通的 6 邻域背景孔洞。

与 FreeSurfer 的主要差别是未决点不做逐条射线和细束扫描，补点不依赖原来的逐体素编辑顺序，胼胝体归属使用皮层带与投票。投票平局归右。该路径没有独立运行原生的切割平面和有序快速行进算法。

**高信号边界复核**在解剖编辑后执行。仅检查 `aseg.presurf` 为背景 0 或脑脊液 24 且尚未纳入白质的体素，保留明确排除值 1。要求去噪强度落在个体白质下限 `wm_low` 至 125 之间，且 3 × 3 × 3 邻域中至少 9 个位置属于现有白质或符合上述条件。先试做一次连接修复和半球填充，只有进入该次半球填充图的候选才记为 250。随后从保留的编辑结果重新执行正式连接修复和填充。该规则源于 FNIT 既有的强度和邻域判据，只作用于白质处理分支，原始组织标签保持不变。高信号的来源可能包括非脑组织，这一处理仍有误检风险。

## 2. Python 调用、输入和输出

```python
from pathlib import Path
from fnit.recon_all.mesh_wm_gpu import run_wm

subject_directory = Path("/data/subjects/sub-06")  # 含下列六张已有影像
cuda_device = "cuda:0"  # 当前进程可见的第一张 GPU
white_matter_report = run_wm(
    root=subject_directory,
    device=cuda_device,
    restore_boundary=True,  # 复核高信号边界，设为 False 可使用 v14 编辑流程
)
print(white_matter_report["thresholds"], white_matter_report["fill"])
```

`root` 为单例被试目录，可传字符串或 Path。`device` 为带序号的 CUDA 设备。计算使用整数标签和 FP32，边界强度统计使用 FP64，不改变调用者的精度设置。所有输入位于 `root/mri`，为 256 × 256 × 256 的 1 mm LIA 同网格 MGZ。强度图应已按白质归一化到 0–255。输入网格或标签不符合要求时抛出异常。

| 输入 | 用途 |
|---|---|
| `antsdn.brain.mgz` | 去噪后的脑内强度图，用于局部直方图和白质初分割。 |
| `brain.mgz` | 脑内 T1 强度，辅助判断皮层边界的部分容积。 |
| `norm.mgz` | 强度归一化 T1，修复白质边或角连接时优先取强度较高的路径。 |
| `aseg.presurf.mgz` | 整数解剖分区，提供皮层、脑室、海马、深部结构及左右标识。 |
| `entowm.mgz` | 内嗅区白质标签，使用 3006、3201、4006、4201。 |
| `ribbon.mgz` | 初步表面生成的皮层带，左侧白质和皮层编码 2、3，右侧 41、42。 |

全部输出为与输入同网格的 uint8 MGZ。目标文件存在时停止，保留手工编辑。

| 输出 | 取值和含义 |
|---|---|
| `wm.seg.mgz` | 强度分割和细小末端清理后的白质，保留所选 T1 灰度。 |
| `wm.asegedit.mgz` | 结合解剖标签后的结果，250 表示补入的白质，255 表示固定保留。 |
| `wm.mgz` | 局部连接修复结果，215 表示修复点。三张 WM 图均以 ≥5 判定前景。 |
| `filled.auto.mgz` | 自动填充快照，左侧 255、右侧 127、背景 0。 |
| `filled.mgz` | 首次无手工编辑时与自动快照相同，这与原脚本的首次输出约定一致。 |

返回对象包含相对文件名 `outputs`、GPU 设备 `device`、分步及总秒数 `seconds`、`total_seconds`、个体阈值 `thresholds`、修复轮数与体素数 `repair`、半球体素数与孔洞重叠计数 `fill`。两个填充文件代表同一次自动计算，按一项生物学结果解读。

关键字参数 `restore_boundary` 默认为 True。返回的 `boundary.candidates` 是通过强度和邻域判定的体素数，`boundary.retained` 是通过半球复核的体素数，`seconds.boundary` 记录耗时。关闭时 `boundary` 为 None，分步计时省略该项。

## 3. 命令行

```bash
python -m fnit.recon_all.mesh_wm_gpu --subject-dir /data/subjects/sub-06 \
  --device cuda:0 --report /data/sub-06-wm.json
```

只在需要复现旧版编辑流程时添加 `--no-restore-boundary`。比较两个版本时应为同一套输入分别准备没有旧输出的被试目录。

`--subject-dir` 是必填被试目录。`--device` 默认 cuda:0。`--report` 可选，指向已有目录中的新 JSON 文件。程序也将报告写到标准输出。

## 4. 原软件对照

在独立参考实验中使用 FreeSurfer 8.2.0，只向 FNIT 提供本例上游结果。完整命令及主要分步示例如下。分步命令应使用单独的测试副本，不能覆盖已存档的参考。

```bash
recon-all -i /data/sub-06_T1w.nii.gz -sd /data/reference -s sub-06 -all -openmp 4
cd /data/reference-copy/sub-06/mri
mri_segment -wsizemm 13 -mprage antsdn.brain.mgz wm.seg.mgz
mri_edit_wm_with_aseg -keep-in -fix-ento-wm entowm.mgz 3 255 255 \
  -fix-acj aseg.presurf.mgz 255 255 -fill-seg-wm -fix-scm-ha 1 \
  wm.seg.mgz brain.mgz aseg.presurf.mgz wm.asegedit.mgz
mri_pretess wm.asegedit.mgz wm norm.mgz wm.mgz
mri_edit_wm_with_aseg -sa-fix-ento-wm entowm.mgz 3 255 255 wm.mgz wm.mgz
mri_edit_wm_with_aseg -sa-fix-acj aseg.presurf.mgz 255 255 wm.mgz wm.mgz
mri_fill -a ../scripts/ponscc.cut.log -xform transforms/talairach.lta \
  -segmentation aseg.presurf.mgz -topofix norm.mgz wm.mgz filled.mgz
```

## 5. 真实数据对照

### 当前边界复核

使用 [OpenNeuro ds000114 1.0.2](https://doi.org/10.18112/openneuro.ds000114.v1.0.2) 三例 ses-test T1w 的 FNIT v14 上游结果，固定旧版的 `wm.asegedit` 和磁盘中的皮层带，比较新增步骤及随后的修复、填充。先用 sub-06 与 sub-07 比较强度和邻域约束，再纳入 sub-08 核对连通性方案。参考结果仅供独立进程在生成候选之后评分。WM 按强度 ≥5、填充图按双侧前景并集计算 Dice。表格中的箭头表示复核前后。

| 被试 | 候选 / 保留 | WM 前景体积变化，mm³ | WM Dice | 填充图 Dice | 复核耗时，秒 |
|---|---:|---:|---:|---:|---:|
| sub-06 | 6,533 / 21 | +23 | 0.966891 → 0.966899 | 0.977134 → 0.977141 | 0.830 |
| sub-07 | 848 / 507 | +657 | 0.973970 → 0.974073 | 0.976220 → 0.976243 | 0.711 |
| sub-08 | 1,013 / 113 | +182 | 0.979262 → 0.979318 | 0.981382 → 0.981275 | 0.544 |

单张共享 H200，张量已驻留 GPU，按最新函数单次同步计时。正式连接修复还会增加部分体素，所以最终 WM 前景增量与候选保留数有差别。三例重新执行后，`wm.asegedit`、`wm` 和 `filled` 与开发回放逐体素一致。填充图平均 Dice 从 0.978245 变为 0.978220。对[缺陷定位和修复前孔洞](MESH_TOPOLOGY_GPU.md)的影响更明显，各病例变化方向不同。独立回放使用已有的皮层带，完整重建中还会更新表面。整例对照及脑图见[网格扩展流程](MESH_EXTENDED.md)。

### 早期版本的分步基准

在 H200 上使用 [OpenNeuro ds000114](https://doi.org/10.18112/openneuro.ds000114.v1.0.2) 的 sub-06 和 sub-07。首先固定两例官方上游影像与皮层带，只评估该模块。另以 sub-06 的 FNIT 强度和分割阶段输出配合 V6 的初步皮层带测一次。所有结果与同人的官方文件逐体素比较。WM 表报告前景 Dice，填充图按左右标签分别计算 Dice。

| 输入 | wm.seg | wm.asegedit | wm | filled 左 | filled 右 | wm 不同值体素数 | filled 不同值体素数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| sub-06 固定官方上游 | 0.95315 | 0.96567 | 0.96524 | 0.97479 | 0.97476 | 53,569 | 26,056 |
| sub-07 固定官方上游 | 0.96447 | 0.97314 | 0.97292 | 0.97569 | 0.97347 | 34,775 | 23,807 |
| sub-06 FNIT 上游和 V6 皮层带 | 0.95053 | 0.96834 | 0.96785 | 0.97773 | 0.97845 | 202,802 | 22,274 |

分母为每张图 16,777,216 个体素。白质图保留强度，前景相同但数值不同的体素也计入不同值体素数。sub-06 的 FNIT 上游测试填充前景为 520,526 个体素，官方为 509,480，偏多 11,046 个。三次测试的左右孔洞重叠计数均为零。两份填充图分别与对应官方文件核对，所得指标相同。

| 输入，秒 | 载入 | 分割 | 解剖编辑 | 连接修复 | 半球填充 | 写出 | 模块总计 | PyTorch 峰值 GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sub-06 固定官方上游 | 0.700 | 0.365 | 0.149 | 0.289 | 0.372 | 0.702 | 2.577 | 1.03 |
| sub-07 固定官方上游 | 0.677 | 0.294 | 0.156 | 0.232 | 0.389 | 0.696 | 2.443 | 1.03 |
| sub-06 FNIT 上游和 V6 皮层带 | 0.974 | 0.523 | 0.160 | 0.327 | 0.323 | 0.710 | 3.017 | 0.90 |

先运行 FNIT 上游测试，再运行两例固定输入，每组测一次。每步用 CUDA 同步，模块总时间包含输入加载、数据传输和输出写入，未计入上游计算和离线评分。两例原版完整重建的历史墙钟分别为 [5735.36 和 6138.30 秒](../../validation/recon_all/optimizations/20261016_accelerator-a-1_cbaffa_two_case/README.md)。没有同机官方分步计时，不能从这些数值推出整例加速倍数。

## 6. 更新记录

新增半球连通性复核，在三例真实 T1w 逐例检查体积变化和缺陷位置。保留关闭该步骤的参数，便于按同一输入复核 v14 的结果。

2026-12-13，加入局部直方图、皮层带辅助编辑、GPU 并行局部修复和半球连通域处理，完成两例固定输入与一例 FNIT 上游对照。尚未评估手工编辑迁移或多时间点重建。

## 7. 实现与文献

[本模块](../../src/fnit/recon_all/mesh_wm_gpu.py) · [FreeSurfer 8.2 recon-all 源码](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/scripts/recon-all) · [mri_segment](https://github.com/freesurfer/freesurfer/tree/d932c45b7941662ea380a05efef580568b98d41a/mri_segment) · [mri_fill](https://github.com/freesurfer/freesurfer/tree/d932c45b7941662ea380a05efef580568b98d41a/mri_fill) · [Dale、Fischl 和 Sereno，1999，皮层分割与表面重建](https://doi.org/10.1006/nimg.1998.0395)。
