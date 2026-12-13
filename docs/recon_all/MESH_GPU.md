# 单张 GPU 从 T1w 重建皮层并计算 68 区形态指标

本文介绍默认的 61 项模式。需要 MNI 变换、球面配准和多图谱结果时，见 [261 项扩展模式](MESH_EXTENDED.md)。

## 1. 适用范围

`fnit-recon-all-mesh` 是面向非商业学术研究的独立实验入口。输入一幅 T1w，输出皮层与皮层下分割、双侧白质面和软脑膜面、逐顶点形态图和 Desikan–Killiany（DK）脑区统计。两例均生成 [FNIT 标准清单](../../src/fnit/recon_all/expected_outputs.py)中的 **61/138 项**。文件覆盖数只统计存在的路径，不能说明数值等效。

默认模式沿用原 138 项清单中的 61 项。添加 `--extended` 后另生成 200 项。希望保留原方法时请使用[原有完整入口](README.md)，可另行启用[GPU 去噪](ANTS_DENOISE_CUDA.md)。

```mermaid
flowchart TD
    T[单幅 T1w] --> C[读入和重采样至 1 mm LIA]
    C --> S[FNIT SynthSeg 分割和软体积]
    S --> A[胼胝体五分区]
    C --> V[三维网络预测体积标签]
    V --> W[质心配准与双半球图网络变形]
    C --> W
    W --> P[沿法向精修并检查相交]
    P --> L[皮层带内采样和邻域投票]
    V --> L
    L --> M[厚度 面积 体积 曲率和 DK 统计]
    P --> F[平滑 膨胀 沟深]
    A --> R[皮层带体素化及脑区标签融合]
    P --> R
    L --> R
    R --> B[aseg 和 aparc+aseg 及 wmparc]
```

体积与表面网络使用原作者发布的参数，由 FNIT 以 PyTorch 独立推理。两侧共用一套 ico7 三角网格连接关系，每侧 163,842 个顶点、327,680 个三角面。逐级变形后沿法向采样，限制可能造成穿插的位移，局部平滑并重新检测。每个顶点在白质面至软脑膜面之间取六个位置，结合邻域投票生成 DK 标签。该方法没有执行个体球面到图谱的配准，不能将同编号顶点当作已经完成 FreeSurfer 跨被试配准的对应点。

推理、变形、相交查询、形态测量和标签融合主要在 CUDA 上完成。CPU 管理文件、头信息、小矩阵、部分标量计算和调度，离线质量评估单独运行。运行时不启动 FreeSurfer 或其他影像软件，不调用 ScaleSurfer 软件包。启用 TF32，SynthSeg 卷积保留 FP32，质心拟合和部分几何归约使用 FP64。未使用 FP16 或 BF16。

### 白质分区的低信号修正

此前 [GPU 白质投射](../../src/fnit/recon_all/mesh_wm_labels_gpu.py)只处理白质标签 2 和 41，会把 77 等原标签直接带入 `wmparc`。v17 起与 [FNIT 的独立白质分区实现](../../src/fnit/recon_all/surf2volseg_wm_python.py)一致。77 按 tkReg RAS 的 x 坐标分侧，x ≤ 0 属左侧，78、79 分属左、右侧。在距白质面 5 mm 内查找满足法向条件的同侧标注顶点。无合适顶点时用 5001 或 5002，87 至 89 直接归为所在侧的未知区。此修正只改变 `wmparc`，低信号评价仍以 `aseg` 的 77 为准。详见[三例实测](MESH_EXTENDED.md)。

## 2. Python 调用、资源和文件

按[主页](../../README.md)安装或更新 Conda 环境及 FNIT，新增依赖为 `safetensors>=0.4`。需要 Linux、支持 CUDA 的 PyTorch 和对应的 Triton。实测环境见第 5 节。先阅读两张模型卡和 [FreeSurfer 许可](../../licenses/FreeSurfer.txt)，再按用途获取外部资源。

```bash
# FNIT 固定 Release 中的 SynthSeg 模型和标签
fnit-setup-weights --model synthseg --dest /data/weights
# 从原作者处获取体积模型、网格模型及两个模板，仅补齐缺失文件
python -m fnit.recon_all.mesh_assets /data/mesh --download
# 不加 --download 时离线验证目录
python -m fnit.recon_all.mesh_assets /data/mesh
```

[模型与模板清单](../../src/fnit/recon_all/mesh_assets.py)固定了原作者版本、字节数和 SHA-256。目录中应有 `transunet3d.safetensors`、`meshnet.safetensors`、`fsaverage_ico.npz` 和 `fsaverage_label_centroids.npz`。这四个文件未随 FNIT 发布。SynthSeg 读取 [FNIT 清单](../../src/fnit/weights.py)中的 2.0 版本 H5、分割标签、名称和拓扑类别。每次重建都会复核八个文件，已存在但校验失败的文件不会自动覆盖。

```python
from fnit.recon_all.mesh_recon_gpu import run_mesh_recon

reconstruction_report = run_mesh_recon(
    t1="/data/sub-06_ses-test_T1w.nii.gz",  # 单次采集的三维 T1w
    subject_dir="/data/fnit/sub-06",         # 新的被试目录
    assets_dir="/data/mesh",                 # 两个模型和两个模板
    weights_dir="/data/weights",             # FNIT SynthSeg 文件
    device="cuda:0",                         # 进程可见的第一张卡
)
print(reconstruction_report["screen_pass"], reconstruction_report["missing"])
```

| Python 参数 | 命令行 | 含义 |
| --- | --- | --- |
| `t1` | 第一个位置参数 | 必填，三维 NIfTI-1 的 .nii 或 .nii.gz，float32，缩放斜率 1、截距 0，有效 sform，空间单位 mm，时间单位 sec、msec 或 usec。沿用现有 [T1 导入限制](../../src/fnit/recon_all/nifti_import.py)。 |
| `subject_dir` | 第二个位置参数 | 必填，空目录或新目录。失败后另选新目录，防止混用残留文件。 |
| `assets_dir` | `--assets-dir` | 必填，四个外置文件所在目录。 |
| `weights_dir` | `--weights-dir` | 可选，默认从 assets_dir 读取 SynthSeg 文件。 |
| `device` | `--device` | 默认 cuda:0，显式逻辑编号。没有 CUDA 时停止。 |

| 目录及文件 | 内容 |
| --- | --- |
| `mri/orig/001.mgz`、`rawavg.mgz`、`orig.mgz` | 原始输入转换、单次采集副本及 256³ 的 1 mm LIA 构像。构像头中沿用导入阶段的变换路径，实验流程不产生 talairach.xfm。 |
| `mri/synthseg.rca.mgz`、`aseg.presurf.mgz` | 33 类组织图含背景，及[加入胼胝体五区](MESH_CC_GPU.md)的标签图。SynthSeg MGZ 不嵌入颜色表。 |
| `mri/{lh.,rh.,}ribbon.mgz`、`aseg.mgz`、`aparc+aseg.mgz`、`wmparc.mgz` | [双侧及合并皮层带](MESH_RIBBON_GPU.md)、组织标签、DK 融合标签和白质分区，每个体素一个整数。 |
| `surf/{lh,rh}.*` | 每侧 white、pial、smoothwm、inflated 四张表面，坐标为 tkReg RAS 毫米。逐顶点图含 thickness（mm）、area、area.pial、area.mid（mm²）、volume（mm³）、curv、curv.pial、sulc、膨胀面 H/K 和八张平滑面曲率图。smoothwm 从最终 white 计算，标准流程使用 white.preaparc。 |
| `label/{lh,rh}.aparc.annot` 和 `*.cortex.label` | DK 颜色表与顶点分区，以及额外的皮层顶点列表。后者不计入 61 项。 |
| `stats/{lh,rh}.aparc.stats` | 每个有顶点的 DK 脑区一行，依次为名称、顶点数、表面积、灰质体积、厚度均值与标准差、平均曲率、高斯曲率、折叠指数和曲率指数。两例每侧均有 34 行。没有完整流程的全部全脑表头指标。 |
| `stats/synthseg.tiv.dat`、`synthseg.vol.csv` | 颅内容积与标签后验概率求和的软体积，单位 mm³。 |
| `mesh_report.json` | 与 Python 返回值相同，记录输入与资源 SHA-256、分步秒数、峰值显存字节数、相交检查、分区统计、已生成及缺失项。固定 `complete_recon_all=false`。 |

## 3. 命令行与独立核对

```bash
# 与 Python 示例任选一种，输出目录必须为空
time fnit-recon-all-mesh /data/sub-06_ses-test_T1w.nii.gz /data/fnit/sub-06 \
  --assets-dir /data/mesh --weights-dir /data/weights --device cuda:0

# 在仓库根目录运行。下列命令只做事后评估，候选重建无需参考目录
mkdir -p /data/check
python tools/evaluate_recon_gpu.py --candidate /data/fnit/sub-06 \
  --reference /data/fs/sub-06 --output /data/check/06.json --figure /data/check/06.png
python tools/compare_mesh_label_stages.py /data/fnit/sub-06 /data/check/06-stage.json
python tools/compare_ico7_metrics.py /data/fnit/sub-06 lh /data/check/06-lh --device cuda:0
```

`--candidate` 与 `--reference` 是同一输入的两个被试目录，`--output` 是 JSON 报告，`--figure` 为可选 PNG。第二个脚本接收候选目录、输出 JSON，用相同中间量复算 CPU 标签。第三个脚本接收候选目录、半球 lh 或 rh、新的对照目录和可选逻辑设备号，复用既有 FNIT GPU 文件接口。两侧应分别运行。网格入口的 CLI 在同半球快速相交检查仍发现问题时以非零状态退出，Python 调用方应检查 `screen_pass`。该标志不检查左右半球之间的交叉或解剖准确度。

## 4. 原软件对照

```bash
# 仅在独立参考环境执行。不得把参考目录作为候选的输出目录
export SUBJECTS_DIR=/data/fs
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1
recon-all -s sub-06 -i /data/sub-06_ses-test_T1w.nii.gz -all -openmp 4 -seed 1234
```

本次复用相同原始文件的 FreeSurfer 8.2.0（d932c45）历史结果。按已有清单复核了两例输入及实际取用的 86 个参考文件的大小或哈希。700 项清单中的其余文件未转入本次对照。参考文件仅用于事后评估和明确标注的单步对照。

## 5. 真实数据与结果

使用 [OpenNeuro ds000114](https://openneuro.org/datasets/ds000114/versions/1.0.2) 中 sub-06 和 sub-07 的 ses-test 三维 T1w。两例同时用于开发和比较，外部模型是否见过相同样本未知。这些结果不能验证其他人群上的表现。完整指标、输入哈希和分步计时见[汇总 JSON](../../validation/recon_all/optimizations/20261212_h200_mesh/summary.json)。[06 全量报告](../../validation/recon_all/optimizations/20261212_h200_mesh/06-mesh.json)和[07 全量报告](../../validation/recon_all/optimizations/20261212_h200_mesh/07-mesh.json)均列出了所有缺失项。

### 整例用时及显存

单张共享 H200，PyTorch 2.10.0a0+b558c986e8.nv25.11、CUDA 13.0、Triton 3.6.0、Python 3.12、NiBabel 5.4.2、safetensors 0.6.2。使用节点现有环境及项目独立依赖目录，本次未在主页锁定的 PyTorch 2.5.1 环境复测。每例启动一个新进程，用 `time python -m fnit.recon_all.mesh_recon_gpu` 测量含导入、校验、读写、计算和退出的时间。磁盘编译缓存已存在，下载和离线对照单独执行。

| 指标 | sub-06 | sub-07 |
| --- | ---: | ---: |
| FreeSurfer 8.2.0 完整历史记录，秒 | 5735.36 | 6138.30 |
| FNIT 实验入口 CLI，秒 | 21.290 | 22.054 |
| FNIT 函数内计时，秒 | 18.740 | 19.564 |
| 标准文件 | 61/138 | 61/138 |
| PyTorch 分配 / 保留峰值，GB | 15.30 / 18.15 | 15.30 / 18.15 |

显存按十进制 GB 计，统计当前进程的 PyTorch 分配器，不含全部 CUDA 上下文。参考实现和实验入口的输出范围及硬件条件不同，不能据此计算完整重建加速倍数。没有同机 FreeSurfer 单步计时，以下分步对照使用已验证的 FNIT 算子。

| 内部阶段，秒 | sub-06 | sub-07 |
| --- | ---: | ---: |
| 预检与校验 | 0.504 | 0.429 |
| 导入和构像 | 2.945 | 3.087 |
| SynthSeg | 3.343 | 3.364 |
| 胼胝体及写盘 | 1.316 | 1.201 |
| 三维分区网络 | 0.916 | 0.872 |
| 双侧变形、精修和相交处理 | 3.448 | 3.728 |
| 左 / 右标注与表面写盘 | 0.315 / 0.307 | 0.309 / 0.294 |
| 左 / 右形态测量 | 0.440 / 1.290 | 1.286 / 1.275 |
| 左 / 右平滑、膨胀与曲率 | 1.081 / 1.128 | 0.928 / 1.152 |
| 皮层带及标签融合 | 1.316 | 1.266 |
| 白质分区 | 0.368 | 0.355 |

### 从原始 T1w 到 FreeSurfer 配对结果

两例构像与参考的几何及体素完全一致。对相同网格上两端非零标签的并集取逐类 Dice 算术平均，仅一端存在的标签记为零。不做二次插值或按体积加权。[06 逐区结果](../../validation/recon_all/optimizations/20261212_h200_mesh/06.json)和[07 逐区结果](../../validation/recon_all/optimizations/20261212_h200_mesh/07.json)还给出了单区体素数、标签交集和区域厚度偏差。

| 指标 | sub-06 | sub-07 |
| --- | ---: | ---: |
| SynthSeg 宏 Dice，32 类 | 0.9999998 | 1.0000000 |
| aseg.presurf 宏 Dice，37 类 | 0.9961 | 0.9980 |
| aseg 宏 Dice，37 / 38 类 | 0.9904 | 0.9665 |
| aparc+aseg 宏 Dice，103 / 104 类 | 0.8877 | 0.8912 |
| wmparc 宏 Dice，171 类 | 0.8640 | 0.8831 |
| ribbon 宏 Dice，4 类 | 0.9413 | 0.9443 |
| DK 厚度 MAE，68/68 区，mm | 0.1399 | 0.1124 |
| 厚度平均有符号偏差，FNIT 减参考，mm | +0.1089 | −0.0020 |
| 单区最大绝对厚度差，mm | 0.454 | 0.385 |
| 区域面积平均绝对百分比误差 | 7.29% | 7.48% |

两例 SynthSeg 标签分别差 2 和 0 个体素。GPU 以双精度对软概率求和，颅内容积分别为 1,629,902.75 和 1,385,184.235 mm³，参考为 1,629,142.8 和 1,384,672.1 mm³。分区、白质和部分区域的厚度仍有明显差异。较早的[完整 FNIT 流程](../../validation/recon_all/optimizations/20261016_accelerator-a-1_cbaffa_two_case/README.md)在相同两例上的厚度 MAE 为 0.0182 和 0.0326 mm。当前快速流程的精度低于该记录。

| 双向表面距离，均值 / 第 95 百分位 / 最大值，mm | sub-06 | sub-07 |
| --- | --- | --- |
| 左白质面 | 0.195 / 0.577 / 5.398 | 0.198 / 0.556 / 6.512 |
| 右白质面 | 0.221 / 0.656 / 7.884 | 0.196 / 0.580 / 6.287 |
| 左软脑膜面 | 0.230 / 0.740 / 4.043 | 0.229 / 0.745 / 5.597 |
| 右软脑膜面 | 0.241 / 0.833 / 4.896 | 0.219 / 0.710 / 5.044 |

离线评估以每个顶点到另一网格最近三角面的距离为样本，合并两个方向。八个候选表面的欧拉示性数均为 2，自相交及同侧白质面与软脑膜面间的严格相交均为 0。该检查不计共面及相切。合并左右皮层带前两侧仍重叠 99 和 103 个体素，按既有规则优先左侧。平均表面距离小于 0.25 mm，但局部距离可接近 8 mm。

固定相同中间输入，分别用原有 FNIT CPU 函数复算三张 ribbon、aseg.presurf、aseg、aparc+aseg、wmparc，每例 7 张图的标签逐体素一致。调用原有 FNIT GPU 文件接口复算，四个半球共 655,368 个顶点厚度完全一致，DK 表格各数值列也一致。其他浮点图存在舍入差异。见[06 算子核对](../../validation/recon_all/optimizations/20261212_h200_mesh/06-stages.json)及[07 算子核对](../../validation/recon_all/optimizations/20261212_h200_mesh/07-stages.json)。固定中间量的核对不包含模型预测误差。

### 脑图

每张图的上、中两行分别为 FreeSurfer 和 FNIT，青色为白质面，橙色为软脑膜面。最后一行的红色标出 aparc+aseg 标签不一致的体素。

![sub-06 三视图和标签差异](../../validation/recon_all/optimizations/20261212_h200_mesh/06.png)
![sub-07 三视图和标签差异](../../validation/recon_all/optimizations/20261212_h200_mesh/07.png)

## 6. 更新与基准记录

下表列出 2026-12-12 在同两例上的开发迭代。版本号仅用于这次试验。各列按 sub-06 / sub-07 排列。

| 版本和变更 | 文件数 | CLI 秒 | 68 区厚度 MAE，mm |
| --- | ---: | --- | --- |
| v1 初始体积分区和网格变形 | 26 | 13.458 / 14.755 | 0.1661 / 0.1451 |
| v2 皮层内多点投票和体素化 | 30 | 15.228 / 14.060 | 0.1400 / 0.1124 |
| v3 SynthSeg、膨胀和曲率 | 60 | 20.563 / 20.379 | 0.1399 / 0.1124 |
| v4 胼胝体及白质标签更新 | 61 | 22.022 / 21.570 | 0.1400 / 0.1124 |
| v5 最近点和方向约束 | 61 | 21.514 / 21.183 | 0.1399 / 0.1124 |
| v6 固定法向量归约次序 | 61 | 21.290 / 22.054 | 0.1399 / 0.1124 |

在 sub-06 上重新启动进程并指定空 Triton 缓存，v5 两次 aparc+aseg 相差 31 个体素，右软脑膜面顶点坐标的最大分量差为 0.348 mm。v6 将浮点原子累加改为按固定相邻面次序求和，复跑用时 24.856 秒。核对 mri 顶层全部 10 张体积图和两侧 white、pial 顶点坐标，差异均为 0。这里只验证了一个被试在同一环境下的两次执行。

另修复既有 [Triton 编译器选择](TRITON_RUNTIME.md)对 3.6 私有接口的依赖，保留 3.1 的校验逻辑。原有完整重建默认去噪算法不变，选择 Triton 时两例与存档官方结果逐体素相同。独立测量见[去噪文档](ANTS_DENOISE_CUDA.md)。

## 7. 参考文献、源码和许可

- Fischl B. FreeSurfer. *NeuroImage*, 2012. [论文](https://doi.org/10.1016/j.neuroimage.2012.01.021)，[固定版本 recon-all](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/scripts/recon-all)。
- Fischl B, Dale AM. Measuring the thickness of the human cerebral cortex from magnetic resonance images. *PNAS*, 2000. [论文](https://doi.org/10.1073/pnas.200033797)。
- Desikan RS 等. An automated labeling system for subdividing the human cerebral cortex on MRI scans into gyral based regions of interest. *NeuroImage*, 2006. [论文](https://doi.org/10.1016/j.neuroimage.2006.01.021)。
- Billot B 等. SynthSeg. *Medical Image Analysis*, 2023. [论文](https://doi.org/10.1016/j.media.2023.102789)，[原作者源码](https://github.com/BBillot/SynthSeg)。
- Hammonds 等，Voytek Lab 的 [ScaleSurfer 架构与模板](https://github.com/voytekresearch/scalesurfer/tree/b102700ed680c2b051e9627b10b33bab5a3a663d)，[体积模型](https://huggingface.co/rphammonds/scalesurfer-v8)和[表面模型](https://huggingface.co/rphammonds/scalesurfer-surface)。模型和模板的使用条款与代码许可不同，见[第三方说明](../../THIRD_PARTY_NOTICES.md)。
- 公开数据来自 [OpenNeuro ds000114](https://openneuro.org/datasets/ds000114/versions/1.0.2)，见[数据说明和 CC0 许可](https://raw.githubusercontent.com/OpenNeuroDatasets/ds000114/1.0.2/dataset_description.json)。[FNIT 重建入口](../../src/fnit/recon_all/mesh_recon_gpu.py)，[离线评估](../../tools/evaluate_recon_gpu.py)。
