# 三维 TOF 血管骨架

## 功能

`skeletonize(mask)` 在原采集网格对血管候选二值掩膜执行 Lee 有序细化，得到单体素宽的中心线候选。它是 [FNIT_Head_fnit](README.md) 的后处理步骤。逐点复核依赖前面已删除的体素，因此采用单线程 Numba 循环。只扫描当前前景，背景按零填充。每轮的六个方向先依次检查第二轴负向、正向和第三轴正向、负向，再检查第一轴正向、负向。第一轴恰为单层时只处理前四个方向。

候选去除前检查端点、欧拉数和局部前景连通性。欧拉数由立方体的顶点、棱、面和体计数计算。对每个候选的 26 邻域用位运算做连通检查。第二遍按数组 C 顺序逐个重查连通性并删除，完整一轮均未删除时停止。无须附加权重。

## Python 调用

```python
from pathlib import Path
import nibabel as nib
import numpy as np
from fnit.head_fnit.engine.src.tof_lee import skeletonize

# 已完成分割的原网格血管候选，保留变换和采样顺序
source = Path("visit/mra/desc-vessels_mask.nii.gz")
image = nib.load(source)
vessel_mask = np.ascontiguousarray(image.dataobj, dtype=np.bool_)
vessel_skeleton = skeletonize(mask=vessel_mask)

# 新文件保存二值结果，单位与原图一致
header = image.header.copy()
header.set_data_dtype(np.uint8)
result = nib.Nifti1Image(vessel_skeleton.astype(np.uint8), image.affine, header)
nib.save(result, "vessel_skeleton.nii.gz")
```

- `mask` 为唯一参数，无默认值。输入须为三维布尔数组或有限的实数数组，零表示背景。请先完成血管分割，避免把微小的非零模型响应当成候选。函数保持输入数组不变。
- 返回相同形状的布尔数组。真值表示保留的骨架点。流程以 uint8 保存到 `mra/vessel_skeleton.nii.gz`。空掩膜返回全假。原始体素顺序影响方向和扫描次序，请勿在计算前重排三个轴。
- 骨架点数不能直接当作血管长度。分叉、体素间距和对角线连接会改变物理距离。上游分割和脑区覆盖的偏差也会影响骨架。
- Numba 首次调用触发编译。可用 `NUMBA_CACHE_DIR` 指定当前任务的可写缓存目录。Numba 会记录编译时的模块名，只有通过上例正式包名导入时才启用磁盘缓存，避免直接运行与包导入的模块名冲突。

## 命令行

沿用 [MRA 调用方式](README.md#命令行)，细化阶段无独立命令行选项。使用同一访视已有的 T1 中间结果即可单独运行 TOF 分支。

```bash
FNIT_Head_fnit --bids "$bids_directory" --subject "$subject" --session "$session" \
  --assets "$asset_directory" --work-root "$working_directory" --mra-only \
  --anatomy "$anatomy_directory" --batch tof_lee
```

## 参考实现

独立验证时按原软件流程调用 scikit-image。保持输入与 FNIT 所用的 `vessel_mask` 完全一致。

```python
from skimage.morphology import skeletonize as reference_skeletonize

reference_skeleton = reference_skeletonize(vessel_mask.copy(), method="lee") > 0
different_voxels = np.count_nonzero(vessel_skeleton != reference_skeleton)
print(different_voxels)
```

## 单步验证与版本记录

在 1 例真实三维 TOF 的冻结血管候选掩膜上验证。输入为 524 × 640 × 254，前景为 343,239 个体素。原软件已保存的骨架、独立复测的 scikit-image 骨架和 FNIT 骨架均为 15,020 个体素。85,181,440 个网格位置逐一比较，差异为 0，Dice 为 1。该检查仅验证给定相同二值输入时的细化结果，未使用人工标注。实际分割及配准差异需另外评估。

| 调用方式 | 首次调用秒 | 后续 3 次中位秒 |
|---|---:|---:|
| FNIT，C 顺序布尔掩膜，已有编译缓存 | 0.561 | 0.241 |
| FNIT，原始 NIfTI 顺序 uint8 数组，首次编译 | 1.615 | 0.759 |

scikit-image 0.21.0 在相同的 C 顺序布尔掩膜上运行 3 次，中位 2.114 秒，含原软件调用中的掩膜复制和二值化。时间均不含图像读写、库导入或上游分割。测试主机使用 Intel Xeon Gold 6430，FNIT 采用 NumPy 1.26.4 和 Numba 0.68.1，参照环境采用 NumPy 1.23.5。序列化文件在内存中的排列方式与编译缓存状态均影响用时。

本次新增有序细化及原网格骨架输出。7 项单元测试覆盖扫描顺序、边界、端点、斜向连接、空掩膜及错误输入。此前的 TOF 分支仅提供增强图和分割掩膜，无对应的骨架复测。其他处理步骤、质控图打开方法及全程对照见[多模态处理说明](README.md)。

## 参考文献及代码

- [Lee、Kashyap、Chu，1994，三维中轴和中面细化](https://doi.org/10.1006/cgip.1994.1042)
- [scikit-image 的 Lee 算法接口](https://scikit-image.org/docs/stable/api/skimage.morphology.html#skimage.morphology.skeletonize) · [参考实现](https://github.com/scikit-image/scikit-image/blob/v0.21.0/skimage/morphology/_skeletonize_3d_cy.pyx.in)
- [FNIT 原生实现](../../src/fnit/head_fnit/engine/src/tof_lee.py)
