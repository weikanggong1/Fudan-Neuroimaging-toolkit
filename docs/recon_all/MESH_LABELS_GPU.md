# GPU 皮层标签、BA 与 VPNL 投影

## 1. 功能与范围

v17 起扩展入口用[解剖约束的 DK 分类](MESH_DK_GPU.md)写出双侧 `cortex.label`。v18 在内部函数 `_cortex` 增加关键字 `largest_only`。默认 True 保持现有标签与最终皮层掩膜只保留最大连通区的规则。只有[修复前的缺陷图投射](MESH_TOPOLOGY_GPU.md)使用 False，避免把被缺陷分隔开的异常区域提前剔除。

[mesh_labels_gpu](../../src/fnit/recon_all/mesh_labels_gpu.py) 为每个被试生成 76 份 ASCII 表面标签和 5 份颜色表。两例公开数据上，固定与 FreeSurfer 8.2 相同的输入表面和分割后，152 份标签及 10 份颜色表均与参考逐字节一致。这个实验检验标签生成与文件格式。独立重建的球面配准和皮层边界仍会影响最终分区，见[重建对照](MESH_EXTENDED.md)。

```mermaid
flowchart TD
    A[aseg.presurf] --> B[沿顶点法向采样及图上形态学]
    C[orig.nofix] --> B
    D[white.preaparc] --> B
    B --> E[双侧 nofix.cortex 与 cortex+hipamyg]
    F[fsaverage 标签和注册球] --> G[双向球面最近点匹配]
    H[个体 sphere.reg] --> G
    G --> I[保留源行序和统计值]
    J[个体 white 坐标] --> I
    I --> K[72 份 BA 和 VPNL 标签]
    K --> L[按最大统计值生成分区]
    L --> M[从被试注释导出颜色表]
    N[DK DKT 和 Destrieux 注释] --> M
```

- 解剖标签复用 FNIT 有序单位法向和皮层选择规则。沿法向从 0 到 2 mm 每 0.5 mm 采样，结合脑室、丘脑、壳核、白质、病变及邻域灰质信息筛选。网格上按原顺序执行闭运算、最大连通域和四轮腐蚀与膨胀。`nofix.cortex` 排除海马和杏仁核，`cortex+hipamyg` 保留这些位置参与筛选。
- 将模板和个体注册球的平均半径各自缩放到 100。模板顶点向被试投影，多个源点命中同一目标时取源文件中最早的一行。再按个体顶点编号递增，用反向最近点补全遗漏。`stat` 随命中的源行传递，坐标来自个体最终白质面。
- BA 阈值版直接使用上游独立的 `*.thresh.label`，不再从未阈值版或第五列推断阈值。按颜色表顺序比较 `stat`，同值取后出现的标签。值为 0 的有效顶点也参与比较。
- 顶点匹配、法向、体素查询、连通域和重叠裁决在 CUDA 上执行。几何使用 FP32，半径估计与采样坐标用 FP64。CPU 负责模板核验、文件解析和写出。运行时不调用原版命令或 SciPy 最近点查询。

## 2. Python 调用与文件

按[主页](../../README.md)安装环境，按[扩展模式](MESH_EXTENDED.md)准备资源。`weights` 指向 FNIT 模板目录。投影时按[固定清单](../../src/fnit/recon_all/assets.py)复核两幅 fsaverage 注册球、72 份模板标签和 3 份颜色表的字节数及 SHA-256。资源来自 [assets-v1](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/releases/tag/assets-v1)，使用前请核对 [FreeSurfer 许可](../../licenses/FreeSurfer.txt)。

```python
from pathlib import Path
from fnit.recon_all.mesh_labels_gpu import run_labels, mapped_annotation, write_ctabs

subject_root = Path("/data/fnit/sub-06")   # 已有下表列出的组织图和表面
weights_root = Path("/data/weights")      # 含 subjects/fsaverage 和 average
cuda_device = "cuda:0"                     # 进程可见的第一张 GPU

# 完成球面配准后写 76 份标签。返回每份的顶点数和分步秒数
label_report = run_labels(subject_root, weights_root, cuda_device)
print(label_report["seconds"])

# 现有图谱步骤会调用此函数。这里单独演示左侧阈值 BA
vertices, region_names, colors = mapped_annotation(
    root=subject_root, weights=weights_root,
    hemi="lh", suffix="BA_thresh", device=cuda_device,
)
print(vertices.shape, region_names[1], colors[1])

# 在被试的五种注释已经生成后导出颜色表，返回每张表的行数
table_sizes = write_ctabs(subject_root)
```

`root` 为被试目录，`device` 需显式指定 `cuda:N`。`mapped_annotation` 另接收 `hemi`（`lh` 或 `rh`）和 `suffix`（`BA`、`BA_thresh` 或 `vpnl`），返回长度为个体顶点数的 CUDA int64 分类、按编号排列的区域名及 RGBT 颜色。此函数不写文件。下表中 `H` 代表单侧前缀，路径相对于 `root`。

| 方向 | 文件 | 格式和用途 |
| --- | --- | --- |
| 输入 | `mri/aseg.presurf.mgz` | 整数组织标签，256³、1 mm LIA 体积 |
| 输入 | `surf/H.orig.nofix` | 修复前网格，用于选择 nofix.cortex 顶点 |
| 输入 | `surf/H.white.preaparc` | 精修前白质面，用于选择 cortex+hipamyg 顶点 |
| 输入 | `surf/H.white`、`surf/H.sphere.reg` | 最终白质面和配准球面，两者需有相同顶点顺序和三角面 |
| 输入 | `label/lh.{aparc,aparc.DKTatlas,aparc.a2009s,BA_exvivo,BA_exvivo.thresh}.annot` | 只在导出颜色表时读取，使用其中的名称和 RGBT 值 |
| 输出 | `label/H.nofix.cortex.label`、`label/H.cortex+hipamyg.label` | 每侧两份解剖标签，`stat` 为 0 |
| 输出 | `label/H.*_exvivo.label`、`label/H.*_exvivo.thresh.label` | 每侧各 14 份，包括 BA、V1、V2、MT、内嗅和嗅周区 |
| 输出 | `label/H.*.mpm.vpnl.label` | 每侧 FG1 至 FG4、hOc1、hOc2、hOc3v、hOc4v 共 8 份 |
| 输出 | `label/{aparc.annot,aparc.annot.DKTatlas,aparc.annot.a2009s,BA_exvivo,BA_exvivo.thresh}.ctab` | 5 份共享表，依次有 36、36、76、15、15 行。每行为区域编号、名称、红、绿、蓝、透明度 |

每份 `.label` 前两行是坐标系说明和行数，之后每行是零起始顶点编号、tkReg RAS 的 x、y、z 毫米值及 `stat`。坐标保留 3 位小数，`stat` 保留 10 位。不同网格上的同一编号没有跨网格的解剖对应关系。

## 3. 命令行与核验

```bash
# 常规使用。由扩展重建按依赖顺序生成表面、标签和注释
fnit-recon-all-mesh /data/sub-06_ses-test_T1w.nii.gz /data/fnit/sub-06 \
  --assets-dir /data/mesh --weights-dir /data/weights --device cuda:0 --extended

# 单独复测。另备只有上表输入的目录，已有输出会触发保护
# 位置参数为 root，--weights 必填，--device 默认 cuda:0
python -m fnit.recon_all.mesh_labels_gpu /data/check/sub-06 \
  --weights /data/weights --device cuda:0

# 仓库根目录执行固定输入回归。环境变量分别指向只读参考被试和模板目录
FNIT_LABEL_REFERENCE=/data/fs/sub-06 FNIT_WEIGHTS_DIR=/data/weights \
  python -m pytest -q tests/recon_all/test_mesh_labels_gpu.py
```

独立命令只生成标签和颜色表，保留已有的注释。两侧的 `orig.nofix` 等表面必须齐全，缺失时在写标签前停止。[回归测试](../../tests/recon_all/test_mesh_labels_gpu.py)使用单独的临时输出目录。它按行核对全部标签、比较 BA 和 VPNL 原始颜色编号，并检查 5 份颜色表的字节。缺少真实参考或 GPU 时跳过相应测试。

## 4. 原软件调用

下列完整命令用于生成参考。FreeSurfer 的 `mri_label2label --label-cortex` 生成两类解剖标签，`mri_label2label --regmethod surface` 投影各区，`mris_label2annot --maxstatwinner` 处理重叠。以 BA1 为例可单独核验投影，需先在 `SUBJECTS_DIR` 中准备 fsaverage。

```bash
export SUBJECTS_DIR=/data/fs
recon-all -s sub-06 -i /data/sub-06_ses-test_T1w.nii.gz -all -openmp 4 -seed 1234
mkdir -p /data/check/labels
mri_label2label --regmethod surface --hemi lh --srcsubject fsaverage --trgsubject sub-06 \
  --srclabel "$SUBJECTS_DIR/fsaverage/label/lh.BA1_exvivo.label" \
  --trglabel /data/check/labels/lh.BA1_exvivo.label
```

## 5. 真实数据与时间

[OpenNeuro ds000114 v1.0.2](https://openneuro.org/datasets/ds000114/versions/1.0.2) 两例 ses-test 同时用于开发和评估。固定输入实验只读取参考的表面和 `aseg.presurf` 生成候选标签。颜色表单独按已有注释导出。参考 `.label` 与 `.ctab` 仅供事后核对，未参与标签计算。顶点行数按文件累加，包含跨区域重叠。

| FreeSurfer 8.2.0 同输入核验 | sub-06 | sub-07 |
| --- | ---: | ---: |
| 逐字节一致的标签 | 76/76 | 76/76 |
| 标签总行数 | 678,890 | 597,533 |
| 逐字节一致的颜色表 | 5/5 | 5/5 |
| BA、阈值 BA、VPNL 注释有差异的顶点数，双侧合并 | 0/783,399 | 0/687,909 |

单张共享 H200，PyTorch 2.10.0a0，4 个 CPU 线程。各列为一次实测秒数，含相应步骤的文件读写，已初始化 CUDA。CPU 对照用 FNIT 既有的同输入实现。FreeSurfer 8.2.0 的历史日志只有完整重建的 5,735.36 和 6,138.30 秒，缺少独立的标签计时。

| 步骤 | sub-06 GPU | sub-06 CPU | sub-07 GPU | sub-07 CPU |
| --- | ---: | ---: | ---: | ---: |
| 4 份解剖标签 | 1.498 | 11.546 | 1.249 | 11.347 |
| 72 份双向投影 | 1.384 | 1.627 | 1.322 | 1.523 |
| **全部 76 份标签** | **2.882** | **13.173** | **2.571** | **12.870** |

生成 76 份标签时，PyTorch 已分配显存峰值为 0.435 / 0.359 GB。另行读取并合并 6 套投影注释用时 1.130 / 0.629 秒，5 份颜色表的导出用时 0.020 / 0.024 秒。以上均为子步骤计时，完整 T1w 重建耗时和配准误差见[扩展模式对照](MESH_EXTENDED.md)。

另取前一版 FNIT v11 两例真实上游，在缺少 `orig.nofix` 的情况下独立核对其余 74 份。两次分别写入 514,732 / 517,904 行，与 FNIT 原有 CPU 双向投影和解剖标签逐字节一致。GPU 用时 3.370 / 2.406 秒，CPU 用时 8.576 / 7.806 秒。

下图固定 FNIT v11 的个体白质面与注册球，使用 v12 双向投影，并按相同顶点顺序显示在左半球膨胀面上。两侧彩色列展示 BA1 和 FG1 的 `stat`，中间绿色为 BA1 阈值版成员。两例该阈值标签的 `stat` 均为零，若再按正值筛选会丢失全部顶点。

![两例公开数据的 BA1、阈值 BA1 与 FG1 投影](../../validation/recon_all/optimizations/20261213_h200_compat/labels.png)

## 6. 版本记录

- v11 只按个体顶点反查模板标签，未保存区域标签。原实现固定两球等长，用目标顶点数分配模板统计数组。在顶点数较少的原版个体球上直接复测会越界。为核对旧投影规则，离线将目标索引尾部补到模板长度，比较时只取原有目标顶点。固定原版输入后，旧规则在两例分别有 1,797 / 783,399 和 2,030 / 687,909 个顶点分区不同。
- v12 依据模板与个体各自的顶点数分配数组，改为双向查找。相同实验中两例差异均为 0。这个数字不包含 FNIT 从 T1w 独立生成表面和注册球造成的差异。

## 7. 实现与文献

- FNIT 的[双向投影](../../src/fnit/recon_all/label2label_surface_python.py)、[皮层掩膜](../../src/fnit/recon_all/label_cortex_python.py)、[注释裁决](../../src/fnit/recon_all/label2annot_python.py)和[有序顶点法向](../../src/fnit/recon_all/place_surface_normals.py)。
- FreeSurfer 8.2.0 [重建脚本](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/scripts/recon-all)、[表面标签投影](https://github.com/freesurfer/freesurfer/tree/d932c45b7941662ea380a05efef580568b98d41a/mri_label2label)和[标签转注释](https://github.com/freesurfer/freesurfer/tree/d932c45b7941662ea380a05efef580568b98d41a/mris_label2annot)。
- Fischl，2012，[FreeSurfer](https://doi.org/10.1016/j.neuroimage.2012.01.021)。Rosenke 等，2017，[腹侧视觉通路的细胞构筑图谱](https://doi.org/10.1016/j.neuroimage.2017.02.040)。
