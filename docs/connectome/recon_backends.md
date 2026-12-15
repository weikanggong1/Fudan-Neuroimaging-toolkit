# 结构连接组的两种解剖来源

## 1. 功能与策略

结构像只在解剖准备阶段重建一次。用户可以提供已完成的 subject 目录，或由 FNIT 根据 T1w 生成。配准、5TT、GMWMI、追踪、SIFT2 和矩阵计算复用 FNIT 实现，详见[追踪算子](TRACKING_OPERATORS.md)。

```mermaid
flowchart TD
    INPUT["BIDS T1w 或已完成的 subject 目录"] --> CHOOSE{"recon_backend"}
    CHOOSE -->|provided| READ["只读检查用户 subject"]
    CHOOSE -->|fnit| FNIT["FNIT 单 T1 CUDA 网格重建"]
    FNIT --> FNITCHECK["261 项输出、完成报告与网格检查"]
    READ --> ANATOMY["brain / aparc+aseg / ribbon / white / pial"]
    FNITCHECK --> ANATOMY
    ANATOMY --> DOWNSTREAM["共享核心：配准 → 5TT/GMWMI → PyTorch iFOD2/ACT → SIFT2"]
    DOWNSTREAM --> ASSIGN["已有全脑轨迹的端点分配 → 模板矩阵"]
    ANATOMY --> MAP["模板映射到 DWI / 固定节点表"]
    MAP --> ASSIGN
    ANATOMY --> CACHE["输入、资源、源码与输出内容 SHA-256"]
    NEW["更换 surface / volume 模板"] --> MAP
    CACHE -->|身份与完整性检查通过| REUSE["跳过已完成的解剖重建"]
```

默认 `auto` 在提供 `freesurfer_subject_dir` 时选择 `provided`，其余情况选择 `fnit`。缺少所需资源会直接报错。原版重建可按[独立对照命令](#4-对应原软件调用)另行完成，然后通过 `provided` 读入。

原始 T1w 由 `fnit.recon_all.FNIT_recon_all(..., backend="mesh")` 在当前进程的指定 GPU 上重建。重建完成后才启动 TOPUP 和 EDDY。此路径无需另装重建程序。具体模型、图谱、安装方法和实测差异见 [recon-all 文档](../recon_all/README.md)。

## 2. Python 调用、输入与输出

### 已完成的 subject

```python
from fnit.connectome import UKBConnectome_pipeline

connectome_result = UKBConnectome_pipeline(device="cuda:0").run_bids(
    bids_root="/data/bids",  # 标准 BIDS 数据集，含 DWI/bval/bvec/JSON
    output_dir="/data/results/sub-01",  # 此被试的可重用输出目录
    subject="01",  # BIDS subject 标签；有多个 session 时显式指定 session
    freesurfer_subject_dir="/data/subjects/sub-01",  # 用户已完成的官方或 FNIT subject
    recon_backend="provided",  # 只读消费该目录
    n_seeds=100000,  # 保留既有追踪参数含义
    atlas="fs-aparc",  # 模板或模板配对接口见主说明
)
```

### FNIT recon-all

```python
from fnit.connectome import UKBConnectome_pipeline

connectome_result = UKBConnectome_pipeline(device="cuda:0").run_bids(
    bids_root="/data/bids",
    output_dir="/data/results/sub-01",
    subject="01",
    recon_backend="fnit",
    recon_options={
        "weights_dir": "/data/fnit-weights",  # 已校验的模型和图谱目录
        "assets_dir": "/data/fnit-mesh-assets",  # 网格模型权重与几何模板目录
        "threads": 4,  # 限制 PyTorch 和 Numba 的 CPU 工作线程数
    },
    n_seeds=100000,
    atlas="fs-aparc",
)
```

### 输入合同

| 输入 | 格式、内容与检查 |
|---|---|
| `bids_root`、`subject`、可选 session/run/acquisition/direction | 与主流程相同的 BIDS DWI 选择方式；原始 DWI 从选择的扫描处理。 |
| `t1` | 可选显式单幅 T1w；否则从 BIDS 选择。不能同时传入 `t1` 与 `freesurfer_subject_dir`。 |
| `freesurfer_subject_dir` | 已完成 subject 目录，至少包含 `mri/brain.mgz`、`aparc+aseg.mgz`、`ribbon.mgz`、双侧 `surf/*.white` 和 `*.pial`。该目录只读；provided 检查这七个核心文件的格式/几何，不要求官方 done marker 或 FNIT 261 项完整报告。 |
| 体积 | 3D、有有限且可逆 affine；三个核心体积的 shape 和 affine 必须一致；分割为有限的非负整数标签。 |
| 表面 | FreeSurfer 二进制三角网格；坐标有限、面索引合法，同侧 white/pial 有相同顶点数和有序三角面。坐标为 subject 的 surface RAS，单位 mm。 |
| surface 模板依赖 | `sphere.reg`、sphere、annotation 等额外文件由具体模板 builder 检查；七个核心文件检查不代替模板文件检查。 |
| `corrected_dwi`、`rotated_bvecs` | 可选，但必须一起提供；提供时跳过 TOPUP/EDDY，不跳过解剖输入检查。 |

### 所有新增参数

| 参数 | 默认值与含义 |
|---|---|
| `recon_backend` | 默认为 `auto`，也可指定 `provided` 或 `fnit`。 |
| `recon_options` | `None`；backend 对应的 Python mapping。未知键会报错，provided 不接受执行选项。 |
| FNIT `threads` | 默认为 4，必须是正整数，用于限制 PyTorch 和 Numba 线程数。 |
| FNIT `weights_dir` | 必填。包含已校验的模型和图谱树。 |
| FNIT `assets_dir` | 必填。包含 `transunet3d.safetensors`、`meshnet.safetensors`、`fsaverage_ico.npz` 与 `fsaverage_label_centroids.npz`。 |
| FNIT `profile_stages` | 默认为 `False`，设为 `True` 会在阶段边界同步 CUDA 并计时。 |
| FNIT `cuda_allocator_cache` | 默认为 `"auto"`，沿用当前进程已初始化的分配器。还可选 `"enabled"` 或 `"disabled"`。 |
| `device` | 取自 `UKBConnectome_pipeline(device=...)`。FNIT 重建要求显式 CUDA 序号，默认为 `"cuda:0"`。读取已有目录无需启动重建或初始化 CUDA。 |
| `tracking_threads` | 仅兼容已有调用，须为正整数。追踪在所选 PyTorch 设备上执行，参数不改变线程数。 |
| `overwrite` | False；True 发起新的空目录尝试，保留旧结果，不删除用户或历史 subject。 |

### 输出与缓存

BIDS 入口继续返回原来的 connectome 结果。内部 `prepare_bids_connectome` 返回 `BIDSConnectomeInputs`：corrected DWI、bval、rotated bvec、实际 subject 目录、各准备步骤 decision，以及新增 `recon_metadata`。后者包含解析后的 backend、体积/表面格式检查和内容哈希。

下层接口也可直接用于解剖准备：

```python
from fnit.connectome.recon_backend import prepare_recon_subject

recon_result = prepare_recon_subject(
    t1="/data/sub-01_T1w.nii.gz",
    output_dir="/data/results/sub-01",
    subject_name="sub-01",
    recon_backend="fnit",
    recon_options={"weights_dir": "/data/fnit-weights", "assets_dir": "/data/fnit-mesh-assets"},
    device="cuda:0",
)
# recon_result.subject_dir 是实际生成或重用的 subject 目录。
# recon_result.stage 为 supplied / completed / skipped。
# recon_result.metadata 为可序列化的来源、完成检查与 SHA-256 字典。
```

生成的目录为 `output_dir/anatomy/<backend>/<subject>-<执行身份哈希前缀>/`；重试在新的 `-attempt-N` 目录运行。成功状态保存在 `output_dir/anatomy/state/*.json`。

新版缓存使用第 2 版格式，记录 `single-t1-mesh-261`、设备、执行选项以及原始 T1、源码、模型和图谱的 SHA-256。旧重建缓存不会自动复用。只改文件时间戳不会触发重建。更换连接组模板时，仍可复用通过完整检查的重建。已有目录按只读方式使用。

复用前重新检查 261 个文件（含标准 138 项）、`mesh_report.json` 和 `fnit-native-free-run.json` 的内容。两份报告的输入摘要须与当前 T1 一致。阶段执行、文件清单、网格检查和七个核心输入的几何检查全部通过后才发布缓存。模板映射所需的双侧 `sphere.reg`、`aparc.annot` 和 `aparc.a2009s.annot` 也在扩展清单内。自定义表面模板仍须与实际使用的网格顶点顺序一致。

## 3. 命令行调用

主 CLI 使用同名 backend 和 JSON 选项：

```bash
fnit UKBConnectome_pipeline --bids-root /data/bids --subject 01 \
  --recon-backend provided --freesurfer-subject-dir /data/subjects/sub-01 \
  --atlas fs-aparc --n-seeds 100000 --device cuda:0 \
  --output-dir /data/results/sub-01

fnit UKBConnectome_pipeline --bids-root /data/bids --subject 01 \
  --recon-backend fnit \
  --recon-options '{"weights_dir":"/data/fnit-weights","assets_dir":"/data/fnit-mesh-assets","threads":4}' \
  --atlas fs-aparc --n-seeds 100000 --device cuda:0 \
  --output-dir /data/results/sub-01
```

基础库见 [Conda 环境](../../environment.yml)。权重与图谱按 [FNIT 重建说明](../recon_all/README.md) 安装。网格资源的作者链接、文件大小和 SHA-256 见[资源清单](../../src/fnit/recon_all/mesh_assets.py)。

## 4. 对应原软件调用

仅在独立原版环境中执行下列命令。FNIT 主入口不会启动官方重建。

```bash
export FREESURFER_HOME=/opt/freesurfer
export FS_LICENSE=/path/to/your/legal/license.txt
source "$FREESURFER_HOME/SetUpFreeSurfer.sh"
recon-all -sd /data/subjects -s sub-01 -i /data/sub-01_T1w.nii.gz \
  -all -parallel -openmp 4
```

FNIT 对应入口为：

```bash
fnit-recon-all /data/sub-01_T1w.nii.gz /data/fnit-subjects/sub-01 \
  --weights-dir /data/fnit-weights --assets-dir /data/fnit-mesh-assets \
  --backend mesh --device cuda:0 --threads 4
```

provided 的目录读取与文件/几何检查没有独立官方重建命令。

自定义模板配对发生在全脑追踪之后。原生注释必须对应实际消费的 subject 顶点顺序；更换重建来源时使用匹配新网格的注释，或从同一 fsaverage 模板映射。跨被试的 volume/surface 两轴应分别提供固定 `nodes_tsv`，格式和缺失节点规则见[模板说明](template_pairs.md#跨被试比较的固定节点表)。

## 5. 当前验证与精度/耗时范围

当前追踪结果见[十人独立追踪评测](../../validation/standard/expanded/connectome117/independent/README.md)。既有 [H200 单例网格重建记录](../../validation/standard/expanded/standalone/README.md) 中，原始 T1 单独重建复测耗时 86.471 秒，对 FreeSurfer 的 68 区皮层宏 Dice 为 0.868745。这次重建计时不包含 DWI、追踪和矩阵计算。连接组从原始 T1 到矩阵的本版端到端性能尚待实测。

本地接口测试检查两份报告和输入的绑定、261 项输出、旧版缓存失效、缺失文件、重建中断后重试、已有输入只读和无效参数拒绝。单元测试使用小型文件核对接口，不计入真实数据评测。

![既有 H200 单例的 FreeSurfer 与 FNIT 表面和分区对照](../../validation/standard/expanded/standalone/sub06.png)

上图依次展示原版、FNIT 和分区差异。青色为白质面，橙色为软脑膜面。

## 6. 更新记录

| 日期 | 修改与验证范围 |
|---|---|
| 2026-12-15 | 原始 T1 统一使用公共 CUDA 网格重建入口，检查 261 项输出和两份报告。保留已有重建目录的只读输入。 |
| 2026-10-03 | 加入解剖输入、输出和重建资源的 SHA-256 校验。 |

## 7. 原实现与参考文献

- [FNIT 公开重建入口](../../src/fnit/recon_all/__init__.py)、[网格重建与校验](../../src/fnit/recon_all/mesh_profile.py)、[261 项输出清单](../../src/fnit/recon_all/mesh_outputs.py)。
- [FreeSurfer recon-all 官方说明](https://surfer.nmr.mgh.harvard.edu/fswiki/recon-all)。
- [FreeSurfer 源码](https://github.com/freesurfer/freesurfer)。
- Dale AM, Fischl B, Sereno MI. Cortical surface-based analysis. I. Segmentation and surface reconstruction. *NeuroImage*. 1999;9:179–194.
- Fischl B. FreeSurfer. *NeuroImage*. 2012;62:774–781.
