# CUDA 胼胝体五分区

扩展模式保存本次估计的 `voxel_rotation`（3 × 3）和 `voxel_translation`（三维平移）。两者在 1 mm LIA 网格上作用于列向量，用于[写入 cc_up.lta](MESH_TRANSFORMS_GPU.md)。扩展模式使用本例归一化后的强度值，默认模式仍使用构像 T1。

## 1. 功能与流程

`segment_cc` 针对单幅 T1w 的 LIA 构像网格，从双侧大脑皮层和白质标签估计正中矢状面，沿前后主轴把胼胝体划分为五区。计算由 PyTorch CUDA 执行，Python 控制搜索和收敛并读取汇总标量。代码沿用 FNIT 的切面搜索、种子扩张和穹隆分离规则。

```mermaid
flowchart LR
    A[未分区的 SynthSeg 标签] --> B[双侧皮层交界与正中面搜索]
    C[同网格 uint8 T1] --> D[强度筛选]
    B --> D
    D --> E[最近邻旋转和双侧白质交界]
    E --> F[五层种子扩张和穹隆修剪]
    F --> G[闭运算和前后主轴五等分]
    G --> H[映回输入网格并修正小连通域]
```

每个角度下将白质或皮层点对各整数切面的判别结果转换为阈值变化，用整数前缀和一次得到所有切面的分数。搜索步长为 0.25°，初始半宽 7°，随更高分移动搜索上界。种子区采用三维六邻接，穹隆修剪后逐片采用二维四邻接。五等分后把标签映回输入网格。

## 2. Python 调用、输入和输出

```python
from fnit.recon_all.mesh_cc_gpu import segment_cc

presurface_segmentation, callosum_report = segment_cc(
    labels=synthseg_labels,  # 未细分皮层分区的 CUDA int32 组织图
    t1=normalized_t1,        # 同卡、同空间、同方向的 CUDA uint8 norm
    normalized=True,          # 表明上游已经归一化
)
print(callosum_report["label_voxels"])
```

| 参数 | 格式和含义 |
| --- | --- |
| `labels` | CUDA int32 张量，形状为 (256,256,256)，LIA 方向。需含左侧白质 2、皮层 3、右侧白质 41 和皮层 42，不得含已分割的 251 至 255。 |
| `t1` | 同一 CUDA 卡、同网格的 uint8 T1 强度张量。强度下限为 40。 |
| `normalized` | 仅限关键字。默认 False，报告来源为 orig。True 记录为 norm，不在函数内重复校正强度。 |

函数不读写文件。返回的第一项为新建的同网格 CUDA int32 标签图。251 到 255 依次为后部、中后部、中央、中前部、前部，其他位置保留输入标签。第二项为可写入 JSON 的字典，包含切面分数、候选角度数量、旋转角度、旋转后中心切片索引、五个标签的体素数、改变的体素数、运行设备和墙钟秒数。无双侧标签、没有可用种子或连通域迭代失败时抛出异常。输出不含 `cc_up.lta`。

[扩展重建](MESH_EXTENDED.md)在本轮生成 `norm.mgz` 后直接使用内存中的归一化强度图，输出 `aseg.auto.mgz` 和 `aseg.presurf.mgz`。默认 61 项模式使用构像 T1。主轴协方差采用并行归约和 CUDA 特征分解，角度循环采用整数步数。输入的强度标定、特征向量尾差或相同得分的候选顺序都可能改变五区边界。报告将此实现标记为实验候选。

[v6 重建入口](../../src/fnit/recon_all/mesh_recon_gpu.py) 在 SynthSeg 完成后直接传入未分区的组织图和 `mri/orig.mgz` 对应的构像 T1。调用方将返回张量保存为 `mri/aseg.presurf.mgz`，将诊断写入 `mesh_report.json` 的 `callosum` 字段。随后[皮层带与组织标签融合](MESH_RIBBON_GPU.md)从该组织图生成最终 `aseg.mgz`。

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

### 单独运行五分区

在仓库主页的 Conda 环境运行。下面的示例从同一被试预先保存的两个张量读入，文件读写独立于计算函数。

```bash
PYTHONPATH=src python - <<'PY'
import json
import torch
from fnit.recon_all.mesh_cc_gpu import segment_cc

labels = torch.load("synthseg_labels.pt", map_location="cuda:0", weights_only=True)
t1 = torch.load("conformed_t1.pt", map_location="cuda:0", weights_only=True)
presurf, report = segment_cc(labels, t1)
torch.save(presurf, "aseg_presurf_candidate.pt")
print(json.dumps(report, indent=2))
PY
```

## 4. 原软件对应调用

独立 FreeSurfer 被试目录中的对应步骤为 `seg2cc --s sub06`。在标准构像网格上，底层调用为下列命令。原软件的输入和输出仅用于事后对照。

```bash
mri_cc -aseg aseg.auto_noCCseg.mgz -o aseg.auto.mgz \
  -lta transforms/cc_up.lta sub06
```

## 5. 真实数据精度和耗时

### v18 三例端到端

使用 ds000114 的 sub-06、07、08，每例从原始扫描开始。每一行只统计一个标签，最后再对五区等权平均。

| aseg.presurf 标签 | sub-06 | sub-07 | sub-08 |
| --- | ---: | ---: | ---: |
| 251 Dice | 1.000000 | 1.000000 | 1.000000 |
| 252 Dice | 1.000000 | 1.000000 | 1.000000 |
| 253 Dice | 1.000000 | 1.000000 | 1.000000 |
| 254 Dice | 0.998454 | 1.000000 | 1.000000 |
| 255 Dice | 1.000000 | 1.000000 | 0.999483 |
| v16 五区宏 Dice | 0.970935 | 0.984996 | 0.993647 |
| v18 五区宏 Dice | 0.999691 | 1.000000 | 0.999897 |
| v18 分区含写盘，秒 | 1.326 | 1.216 | 1.166 |
| 原版 mri_cc，秒 | 67.68 | 27.75 | 56.00 |

各区的预测、参考与交集体素数见[三例计数](../../validation/recon_all/optimizations/20261213_h200_dice/changes.json)。白质低信号单独见[整例表格和脑图](MESH_EXTENDED.md)。

### 固定同一份输入，对照 FNIT CPU

OpenNeuro ds000114 的两例原始 T1w 均在单张 NVIDIA H200 上完成 v6 网格流程。[同输入脚本](../../tools/compare_mesh_label_stages.py)将每例自产的 `synthseg.rca.mgz` 和 `orig.mgz` 交给 FNIT CPU 的 `segment_callosum`，再与 GPU 保存的 `aseg.presurf.mgz` 逐体素比较。**两例各 16,777,216 个体素全部相同**。两端在这项测试中都使用构像 T1。

| 被试 | CPU 函数，秒 | GPU 函数，秒 | GPU 阶段含写盘，秒 | 旋转后中心切片 | 绕 Y / Z 旋转，度 | 新增胼胝体体素 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sub-06 | 12.421 | 1.027 | 1.316 | 127 | −2.992 / 3.510 | 2,553 |
| sub-07 | 8.480 | 0.926 | 1.201 | 128 | −0.632 / −1.938 | 3,335 |

两例各搜索 3,249 个角度组合。CPU 列只计原有函数，GPU 函数列取 `callosum.total_seconds`，含写盘阶段列取 `seconds.callosum`。每例各测一次，未按重复运行估算性能波动。

### v6 从原始 T1w 开始，对照 FreeSurfer 8.2

两端的 `aseg.presurf.mgz` 在相同的 256³ 网格上直接比较。下表的每个体素数均按 FNIT / FreeSurfer 排列。

| 胼胝体分区 | sub-06 体素数 | sub-06 Dice | sub-07 体素数 | sub-07 Dice |
| --- | ---: | ---: | ---: | ---: |
| 251 后部 | 718 / 723 | 0.9785 | 925 / 925 | 1.0000 |
| 252 中后部 | 415 / 409 | 0.9587 | 613 / 613 | 1.0000 |
| 253 中央 | 390 / 393 | 0.9527 | 496 / 556 | 0.9392 |
| 254 中前部 | 320 / 324 | 0.9752 | 695 / 715 | 0.9858 |
| 255 前部 | 710 / 725 | 0.9895 | 606 / 606 | 1.0000 |
| 五区合计及各区 Dice 的算术平均 | 2,553 / 2,574 | **0.9709** | 3,335 / 3,415 | **0.9850** |

两例差异最大的分区均为 253。对整幅 `aseg.presurf` 的 37 个非背景标签取宏平均 Dice，结果为 0.9961 和 0.9980，分别有 88 和 84 个体素标签不同。五区 Dice 单独列出，便于观察容易被其他标签掩盖的边界差异。

v6 从读入原始 T1w 到程序内部完成检查用时 18.740 和 19.564 秒，包含上表的胼胝体阶段。该时间只覆盖[实验网格流程](MESH_GPU.md)已实现的输出。没有同硬件、同输入的原版 `mri_cc` 独立计时。与原软件的差异包含上游输入差异，不能只归因于 CUDA 运算。

## 6. 版本记录

- v17 起扩展模式只用本轮归一化影像做胼胝体强度筛选，保留单独调用接口。

- v6 固定了表面变形时法向量的累加顺序。胼胝体分割在表面变形前执行，分割算法未改。重新运行后，两例的最优切片、五区体素数和各区 Dice 均与 v5 相同。上表时间来自 v6。
- 2026-12-12，v5 接入 CUDA 候选，实现角度批量评分、二维和三维连通域、穹隆修剪及五区回写，保留原有 CPU 版本作为独立回归标准。

## 7. 参考文献与代码

- Fischl B，FreeSurfer，*NeuroImage*，2012，[DOI](https://doi.org/10.1016/j.neuroimage.2012.01.021)。
- [FreeSurfer 固定源码 mri_cc](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/mri_cc/mri_cc.cpp)和[seg2cc 脚本](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/scripts/seg2cc)。
- FNIT [切面搜索](../../src/fnit/recon_all/mri_cc_plane_python.py)、[种子与穹隆](../../src/fnit/recon_all/mri_cc_masks_python.py)、[原有 CPU 入口](../../src/fnit/recon_all/mri_cc_python.py)和[CUDA 入口](../../src/fnit/recon_all/mesh_cc_gpu.py)。
