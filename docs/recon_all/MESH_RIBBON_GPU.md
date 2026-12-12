# 从皮层表面生成 ribbon 并融合组织标签

## 1. 功能

`ribbon` 读取 FNIT 自产白质面和软脑膜面，在 1 mm 构像网格上生成皮层带和大脑白质掩膜。v6 使用 `return_tensor=True`，让掩膜留在 GPU 上供后续组织修正和分区投射使用。它沿用 [FNIT 已有体素化方法](../../src/fnit/recon_all/volmask_python.py) 的射线偏移、共享边归属和半球优先级。CUDA 用整数累积每个网格处的交叉事件，再沿第一轴求前缀和，奇数次交叉代表内部。低于一个体素的薄三角形仍按投影实际范围检测。单根射线的总交点数为奇数时停止并报错。

```mermaid
flowchart LR
    A[tkReg RAS 四张表面] --> B[按 orig.mgz 的头变换到体素坐标]
    B --> C[候选三角形与射线相交]
    C --> D[整型前缀和与奇偶分类]
    D --> E[左、右皮层带和双侧组织掩膜]
    E --> F[结合表面标记修正组织边界]
    G[自产 aseg.presurf] --> F
    F --> H[aseg]
    H --> I[按两侧表面投射脑区标签]
    I --> J[aparc+aseg]
```

## 2. Python 调用和参数

```python
from pathlib import Path
import nibabel as nib
from fnit.recon_all.mesh_ribbon_gpu import ribbon
from fnit.recon_all.mesh_fusion_gpu import finish_labels

subject_directory = Path("/data/fnit/sub06")
conformed_image = nib.load(subject_directory / "mri/orig.mgz")
ribbon_report, ribbon_tensor = ribbon(
    white=white_vertices,                # 白质面顶点，左半球在前
    pial=pial_vertices,                  # 与白质面共用三角面的软脑膜面
    faces=shared_faces,                  # 两侧共用的零起始三角面索引
    aparc=presurface_segmentation,       # v6 传入加过胼胝体标签的组织图
    directory=subject_directory,         # 含 mri/orig.mgz 的被试目录
    return_tensor=True,                  # 写三张掩膜并返回合并的 CUDA 张量
)
fusion_report, combined_labels = finish_labels(
    root=subject_directory,              # 保存最终组织图与脑区分区图
    image=conformed_image,               # 提供目标网格的 affine
    presurf=presurface_segmentation,     # 同网格 CUDA int32 的 aseg.presurf
    ribbon=ribbon_tensor,                # 双侧 CUDA uint8 掩膜
    white=white_vertices,                # 与上一调用共用的 tkReg RAS 坐标
    pial=pial_vertices,
    faces=shared_faces,
    annotations=hemisphere_annotations,  # 左右两组长度 V 的皮层分区索引
)
```

| 输入 | 格式和含义 |
| --- | --- |
| `white`、`pial` | 同一张 CUDA 卡上的 float32 张量，形状均为 (2,V,3)，第一维按左、右排列。顶点为 tkReg RAS 毫米坐标。 |
| `faces` | 同卡 int64 张量，形状 (F,3)，每行三个顶点编号，范围 0 到 V−1。四张表面拓扑相同。 |
| `aparc` | 同卡 int32 张量，形状 (256,256,256)，与 `orig.mgz` 同一 LIA 构像网格。沿用参数名 `aparc`。v6 传入 [aseg.presurf](MESH_CC_GPU.md)，此处只核对形状、类型和设备。默认独立模式传入标准 aparc+aseg 标签。 |
| `directory` | 被试根目录。只读 `mri/orig.mgz` 的图像头，不向原图和输入分区图写入数据。 |
| `return_tensor` | 仅限关键字，默认 `False`，独立模式额外写简化版 `aseg.mgz` 并只返回报告。v6 指定 `True`，返回 `(报告, 双侧掩膜)`，不在本函数写 `aseg.mgz`。 |
| `annotations` | 仅 `finish_labels` 使用。按左、右排列的两组 CUDA 整数张量，每侧每个顶点一个分区索引，大于 0 表示有效皮层分区。 |
| `with_hypos` | `finish_labels` 的可选参数，默认 False。[扩展模式](MESH_EXTENDED.md)传 True，先以白质面修订 presurf，再按皮层带[修订低信号标签](MESH_HYPOS_GPU.md)。 |

输出位于 `directory/mri`。已有同名结果会被替换，应使用当前候选独立的被试目录。

| 文件 | 数据类型和标签 |
| --- | --- |
| `lh.ribbon.mgz`、`rh.ribbon.mgz` | uint8，1 表示本侧软脑膜面内且白质面外的体素，其余为 0。 |
| `ribbon.mgz` | uint8，0 为背景，左侧白质和灰质为 2 和 3，右侧为 41 和 42。单侧优先取白质，左右重叠优先取左侧。 |
| `aseg.mgz` | v6 由 `finish_labels` 写入的 int32 组织图。依据皮层带修正大脑灰白质以及重叠的小脑皮层，对掩膜内背景和掩膜外白质再核对最近表面顶点是否带有皮层标记。 |
| `aparc+aseg.mgz` | v6 由 `finish_labels` 写入的 int32 分区图。根据白质面和软脑膜面的距离、法向和皮层标记选择顶点，左右分区分别使用 1000 和 2000 的编码基数。 |

`ribbon` 的报告包含每张表面的候选数、交点数、奇数交点射线数、内部体素数、两半球重叠数、白质面内超出软脑膜面的体素数，以及写盘前和写盘后的累计时间。`finish_labels` 返回最近顶点查询、有效标记和未分配计数，并返回 CUDA int32 的合并分区图。两份报告分别写入 `mesh_report.json` 的 `ribbon` 和 `fusion`。

**独立调用的默认行为与 v6 不同。** 当 `return_tensor=False` 时，`ribbon` 用掩膜直接改写输入图中编号为 0、2、3、41、42 和 1000 至 4999 的体素，其余标签保留。它只生成简化的 `aseg.mgz` 和三张掩膜，跳过最近顶点判别和分区投射。请使用单独目录，避免覆盖 v6 的 `aseg.mgz`。

## 3. 命令行调用

### 从原始 T1w 运行 v6 并复核同输入结果

```bash
PYTHONPATH=src python -m fnit.recon_all.mesh_recon_gpu \
  /data/public/sub-06_T1w.nii.gz /data/fnit/new-sub-06 \
  --assets-dir /data/fnit/mesh-assets --weights-dir /data/fnit/weights --device cuda:0

PYTHONPATH=src python tools/compare_mesh_label_stages.py \
  /data/fnit/new-sub-06 /data/fnit/sub-06-stages.json
```

首条命令的两个位置参数分别为单幅原始 T1w 和新的被试输出目录。`--assets-dir` 指向已校验的网格模型和模板，`--weights-dir` 指向 SynthSeg 权重，省略时沿用资产目录。`--device` 默认 `cuda:0`。第二条命令只做离线验证，位置参数为已完成的被试目录和新建的 JSON 报告路径。详见[网格重建流程、安装与真实脑图](MESH_GPU.md)。

### 单独生成三张皮层带掩膜

在仓库根目录，若已将 FNIT 自产的四个张量用 `torch.save` 分别写入下列文件，可独立运行。

```bash
PYTHONPATH=src python - <<'PY'
import json
from pathlib import Path
import torch
from fnit.recon_all.mesh_ribbon_gpu import ribbon

subject_directory = Path("/data/fnit/sub06")
def load_tensor(name):
    return torch.load(subject_directory / (name + ".pt"), map_location="cuda:0", weights_only=True)

report, ribbon_tensor = ribbon(
    load_tensor("white"), load_tensor("pial"), load_tensor("faces"),
    load_tensor("presurf"), subject_directory, return_tensor=True,
)
print(json.dumps(report, indent=2))
PY
```

## 4. 原软件对应命令

仅用于独立原软件对照。原软件结果和被试目录应与 FNIT 候选分开保存。

```bash
mris_volmask --aseg_name aseg.presurf \
  --label_left_white 2 --label_left_ribbon 3 \
  --label_right_white 41 --label_right_ribbon 42 \
  --save_ribbon --parallel sub06

cd "$SUBJECTS_DIR/sub06"
mri_surf2volseg --i mri/aseg.presurf.hypos.mgz --o mri/aseg.mgz \
  --fix-presurf-with-ribbon mri/ribbon.mgz --threads 4 \
  --lh-cortex-mask label/lh.cortex.label --lh-white surf/lh.white --lh-pial surf/lh.pial \
  --rh-cortex-mask label/rh.cortex.label --rh-white surf/rh.white --rh-pial surf/rh.pial
```

## 5. 精度和耗时

### 固定同一份表面，对照 FNIT CPU

在 OpenNeuro ds000114 的 sub-06 和 sub-07 上，[同输入脚本](../../tools/compare_mesh_label_stages.py)用每例自产的四张表面、同一份几何头和标签分别复核各阶段。每例三张掩膜各 16,777,216 个体素，GPU 与原有 `ribbon_arrays` **六张图的差异体素均为 0**。固定相应的上游输入后，`aseg` 和 `aparc+aseg` 两例也均为 0 个差异体素。这些结果对应 v6 的 `return_tensor=True` 加标签融合路径。

| 被试 | CPU 三张掩膜计算，秒 | GPU 掩膜写盘前，秒 | GPU 掩膜含写盘，秒 | CPU 组织修正 / 分区投射，秒 | GPU 掩膜加两步融合、写盘，秒 |
| --- | ---: | ---: | ---: | ---: | ---: |
| sub-06 | 0.552 | 0.140 | 0.553 | 1.845 / 1.201 | 1.316 |
| sub-07 | 0.545 | 0.128 | 0.528 | 1.884 / 1.085 | 1.266 |

CPU 计时只含函数计算。GPU 的三列分别取自 `ribbon.before_write_seconds`、`ribbon.total_seconds` 和 `seconds.ribbon_aseg`，后一列包含前面时间，不能相加。每例各测一次。两例单张 H200 从原始 T1w 到 v6 内部完成检查分别为 18.740 和 19.564 秒，仅覆盖[实验网格流程及其已实现输出](MESH_GPU.md)。未在同一环境单独计时原版 `mris_volmask`。

### 从原始 T1w 开始，对照 FreeSurfer 8.2

两端在相同 256³ 网格上直接比较。每张双侧 `ribbon.mgz` 以四个非背景标签的 Dice 取算术平均。

| 被试 | 左白质 2 | 左皮层 3 | 右白质 41 | 右皮层 42 | 四类宏平均 | 不同体素数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sub-06 | 0.968168 | 0.917118 | 0.965140 | 0.914805 | **0.941308** | 82,626 |
| sub-07 | 0.968329 | 0.915674 | 0.969674 | 0.923628 | **0.944326** | 65,964 |

两例灰质的 Dice 均低于同侧白质。四张表面各自检测到的奇数交点射线均为 0，白质面内且超出软脑膜面的体素均为 0。左右半球仍分别有 99 和 103 个重叠体素，按左侧优先合并。射线奇偶检查不能排除网格自相交。两例融合时分别查询 674 和 484 个不确定体素，最近点标记有效的有 292 和 141 个。左右皮层分区均无未分配体素。

与原软件相比，最终 `aseg.mgz` 宏平均 Dice 分别为 0.9904（37 类）和 0.9665（38 类），`aparc+aseg.mgz` 为 0.8877（103 类）和 0.8912（104 类）。统计范围取两端所有非背景标签的并集，单侧缺失的标签记 0。整例差异还包括上游的表面与标注差异，详见[两例脑图和表面误差](MESH_GPU.md)。

## 6. 更新记录

- v6 固定了表面变形时法向量的累加顺序，体素化和标签融合算法未改。上表使用重新生成的表面。与原软件相比，v5 两例双侧掩膜分别有 82,620 和 65,957 个体素不同，v6 分别为 82,626 和 65,964 个。两版各自固定表面与 FNIT CPU 对照时，三张掩膜的差异体素均为 0。
- 2026-12-12，v5 新增 `return_tensor=True`，三张掩膜写盘后直接将设备张量交给[组织修正与分区模块](../../src/fnit/recon_all/mesh_fusion_gpu.py)。保留最初独立调用生成简化组织图的接口。未增加环境依赖。

## 7. 参考文献和源码

- Fischl B，FreeSurfer，*NeuroImage*，2012，[DOI](https://doi.org/10.1016/j.neuroimage.2012.01.021)。
- [原版重建命令及标签](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/scripts/recon-all#L4854-L4857)、[左右和双侧掩膜生成](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/mris_volmask/mris_volmask.cpp#L768-L882)、[独立原版组织标签修正](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/scripts/recon-all#L5030-L5040)。
- [FNIT CUDA 实现](../../src/fnit/recon_all/mesh_ribbon_gpu.py)和[原有最近顶点修正](../../src/fnit/recon_all/surf2volseg_fix_python.py)。
