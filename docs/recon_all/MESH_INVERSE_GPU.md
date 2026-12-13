# 在 GPU 上按固定次序构建 MNI 逆位移场

## 1. 功能与流程

[网格重建](MESH_GPU.md)扩展模式将个体 T1w 配准到 MNI152 后，需将 MNI 网格上的正向位移场转成个体网格上的逆向位移场。设置 `cuda_splat=True` 后，坐标变换、三线性散射、控制点求均值、全网格填充和平滑均在 GPU 上执行。CPU 负责解析文件头、调度、压缩和读写。

```mermaid
flowchart LR
    A[MNI 网格上的正向 RAS 位移] --> B[换算为个体体素坐标]
    B --> C[生成八邻点索引和三线性权重]
    C --> D[按个体体素索引稳定排序]
    D --> E[逐项累加并求控制点坐标]
    E --> F[全网格 Voronoi 填充和迭代平滑]
    F --> G[个体网格上的逆向 RAS 位移]
    G --> H[NIfTI 文件]
```

同一个体体素可能收到多个 MNI 网格节点的贡献。按目标索引稳定排序后，同一体素内保留原来的节点顺序，先遍历 x，再遍历 y 和 z。每个节点的八个邻点沿 z 最快变化。权重与乘积使用 FP64，权重和与三个坐标和每累加一次就舍入到 FP32。权重和达到 0.1 的体素作为控制点。先夹取真正越界的坐标，再用半整数取偶规则处理最后半个体素。

部分裁剪区域之外的节点会映到同一个边界体素。若同一体素的非零贡献超过 2,048 项，支持 `tl.gather` 的 Triton 版本用 32 个线程一起取数，仍按原顺序逐项相加。较早版本继续在 CUDA 上逐项处理。所有路径均不使用浮点原子累加。

## 2. Python 调用、输入和输出

```python
from pathlib import Path
from fnit.recon_all.mni_warp_inverse import invert_mni_warp

transform_directory = Path("/data/fnit/sub-06/mri/transforms/synthmorph.1.0mm.1.0mm")
inverse_report = invert_mni_warp(
    forward=transform_directory / "warp.to.mni152.1.0mm.1.0mm.nii.gz",  # 已生成的正向位移
    output=transform_directory / "inverse.check.nii.gz",                # 新文件，避免覆盖原结果
    device="cuda:0",                                                  # 进程可见的设备
    parallel_write=True,                                             # 分块并行压缩，同一个 gzip 流
    cuda_splat=True,                                                  # 坐标转换和散射均用 GPU
)
print(inverse_report["timings_seconds"], inverse_report["soap_iterations_xyz"])
```

| 参数或返回值 | 含义 |
| --- | --- |
| `forward` | 路径，FP32 NIfTI，形状 [193, 229, 193, 1, 3]，每个 MNI 节点指向个体图像的 scanner RAS 位移，单位 mm。要求 FreeSurfer ecode 14 几何扩展、DISP_RAS 编码、节点间距 1、无剪切。 |
| `output` | 可写的新文件路径。逆向场为 [256, 256, 256, 1, 3] FP32，定义在个体网格上，单位 mm，文件头中交换源和目标几何。 |
| `device` | CUDA 逻辑设备，默认 `cuda:0`。没有可用 GPU 时停止。 |
| `cuda_splat` | 布尔值。独立函数默认为 False，保留原有的 CPU 有序散射和坐标转换。网格扩展模式传入 True。两种模式均由 CUDA 执行全域填充。 |
| `parallel_write` | 布尔值。独立调用为 False，保留原有压缩级别和顺序。扩展模式传入 True，调用四线程压缩。仅改变 gzip 编码。 |
| `inverse_report` | 包含每阶段秒数、总秒数、填充与平滑迭代次数、计算设备、输出路径、散射与填充方式的字典。 |

需要单独核对中间结果时，可在同一设备上串联三个函数。

```python
import nibabel as nib
import numpy as np
from fnit.recon_all.ca_register_inverse import read_warp_geometries
from fnit.recon_all.mesh_inverse_gpu import displacements, splat
from fnit.recon_all.mni_warp_inverse import fill_inverse_fields

forward_image = nib.load(transform_directory / "warp.to.mni152.1.0mm.1.0mm.nii.gz")
source, atlas, source_shape = read_warp_geometries(forward_image)
displacement = np.asarray(forward_image.dataobj, dtype=np.float32)[:, :, :, 0, :]
averages, control = splat(displacement, atlas, source, source_shape, device="cuda:0")
fields, fill_report = fill_inverse_fields(averages, control, device="cuda:0")
inverse_displacement = displacements(fields, atlas, source)
```

- `displacement` 是形状 [X, Y, Z, 3] 的 NumPy FP32 正场，最后一维依次表示 R、A、S。`atlas` 和 `source` 是 MNI 与个体的 4 × 4 体素到 scanner RAS 矩阵，`source_shape` 是个体三维网格大小。
- `averages` 是 CUDA FP32 张量，形状 [3, 256, 256, 256]，保存控制点对应的 MNI 绝对体素坐标。其余位置为零。`control` 是同网格 CUDA 布尔掩模。
- `fields` 是全域填充后的同形 CUDA FP32 坐标。`fill_report` 记录迭代次数。`inverse_displacement` 是可传给现有写盘函数的 NumPy FP32 数组，形状 [256, 256, 256, 3]，单位 mm。

## 3. 命令行

```bash
# 仅生成逆向场。输入与输出必须是两个不同路径。
python - /data/forward.nii.gz /data/inverse.check.nii.gz <<'PY'
import sys
from fnit.recon_all.mni_warp_inverse import invert_mni_warp
print(invert_mni_warp(sys.argv[1], sys.argv[2], device="cuda:0", cuda_splat=True))
PY
```

直接从原始 T1w 运行时，按[网格重建说明](MESH_GPU.md)准备资源并给 `fnit-recon-all-mesh` 加上 `--extended`。逆场计算本身不增加模型或模板依赖。

## 4. FreeSurfer 对照

```bash
# 仅在独立的原软件环境中运行
mri_ca_register -invert-and-save /data/forward.nii.gz /data/inverse.fs.nii.gz
```

`GCAMinvert` 中的散射、Voronoi 填充和迭代平滑没有各自的原软件命令。

## 5. 真实数据、精度和耗时

### v18 三例端到端

三例相对 v16 的逆场解压 SHA-256 全部相同，见[逐例哈希](../../validation/recon_all/optimizations/20261213_h200_dice/changes.json)。既有编译缓存下，逆场含写盘分别用 3.719 / 3.833 / 5.334 秒。sub-06 单独建立空 Triton 缓存，填充与平滑由 v17 的 15.922 秒降到 2.585 秒，整例由 124.003 秒变为 119.449 秒。原版计时与位移误差见[端到端记录](MESH_EXTENDED.md)。

### v16 的无损并行写盘

`run_mni_nonlinear_chain` 和 `invert_mni_warp` 新增可选参数 `parallel_write=False`。扩展模式启用该选项。按 NIfTI 的 X 最快、分量最慢顺序将数据分成 4 MiB 的块，用 Python 标准库的四个压缩线程计算独立 DEFLATE 块，按序写入同一 gzip 成员，并核验解压流。压缩级别为 1，输出占用可能略增。其他入口维持原有单线程写法。

端到端运行中三例逆场压缩和写盘分别用时 1.586 / 1.568 / 1.776 秒，原 v14 记录为 8.676 / 8.597 / 8.342 秒。三例解压后含头、扩展与所有位移数据的 SHA-256 均与 v14 一致，见[逐例校验值](../../validation/recon_all/optimizations/20261213_h200_native/changes.json)。并行写盘另经 gzip、zlib 单成员解析和 nibabel 三种方式复核。

### 早期有序散射回放

采用 [OpenNeuro ds000114 1.0.2](https://openneuro.org/datasets/ds000114/versions/1.0.2) 的 sub-06 和 sub-07，均为 ses-test T1w。固定 FNIT v7 各自生成的正场，在共享 H200、PyTorch 2.10、Triton 3.6 上独立调用 `invert_mni_warp(..., cuda_splat=True)`。先完成逆场计算与写盘，再和原 FNIT 生成的逆场比较。两套流程使用相同的正场和全域填充算法。

| 包含读写的单例计时，秒 | sub-06 | sub-07 |
| --- | ---: | ---: |
| 加载、坐标转换和散射 | 2.281 | 2.546 |
| 全网格填充和平滑 | 0.731 | 12.873 |
| 还原 RAS 位移和下载 | 0.060 | 0.077 |
| 压缩和写盘 | 8.723 | 9.213 |
| 总计 | 11.796 | 24.709 |
| Voronoi 轮数 | 76 | 91 |
| 三轴平滑轮数 | 50 / 50 / 50 | 50 / 50 / 50 |
| PyTorch 分配峰值，十进制 GB | 3.016 | 3.016 |
| 与原 FNIT 相异的位移分量 | 0 / 50,331,648 | 0 / 50,331,648 |

每例单独启动进程，复用磁盘编译缓存。单次计时受共享卡负载影响。两例压缩后的 NIfTI 与原 FNIT 均逐字节相同。下列哈希覆盖整个 `.nii.gz` 文件。

| SHA-256 | sub-06 | sub-07 |
| --- | --- | --- |
| 正场 | `0efa0197ea001d5461a7aa998ce5797fa4dc4cc1029bc42f6b79cb4511663d6c` | `ee78e5b009ebd334792e88235c08835192ddfd7a8e3656fd29056e7b5265981c` |
| 逆场 | `90e9db3ad268002c186def67dd2a2f12a227b60f0fcaa1779df28176392a6eba` | `8cbbaecccf201a24d1d388f5df048c78eb633ffcfc24bb84fb0222169eead0b0` |

另对 sub-06 单独计时。CPU 为原 FNIT 的 NumPy 和 Numba 实现，CUDA 各运行四次，每次计时两端同步。下表给出 CPU 单次结果和 GPU 后三次中位数。正场已读入内存，散射含上传，位移转换含下载。

| sub-06 分步耗时，秒 | 原 FNIT CPU | CUDA |
| --- | ---: | ---: |
| 正向坐标转换、散射和控制点求均值 | 3.027 | 0.283 |
| 逆向坐标转 RAS 位移 | 2.350 | 0.052 |

首次 CUDA 调用含编译，两步分别为 2.247 和 0.334 秒。正向计算中，CPU 转换坐标用 0.424 秒，散射和求均值用 2.603 秒。CPU 与 GPU 均生成 3,605,550 个控制点，掩模完全相同，三轴初始坐标最大绝对差为 0。四次 GPU 运行的控制点与初始坐标相同。

本次对照核验了更换计算设备后对 FNIT 结果的影响。没有对这两个正场重新运行 FreeSurfer 原命令。已有原软件对照见 [MNI 后处理说明](MNI_WARP_GPU.md)，从原始 T1w 开始的重建结果、脑图与计时见[网格重建说明](MESH_GPU.md)。

## 6. 更新记录

v18 的 [Triton 内核](../../src/fnit/recon_all/mni_warp_kernels.py)按原顺序循环最外层 z，内层 y 和 x 静态展开。六个动态边界参数不按数值或对齐方式生成新版本，减少首次编译。停止条件、浮点精度和邻点顺序不变。[单卡回归](../../tests/recon_all/test_mesh_inverse_fill_gpu.py)检查控制点不变、部分分块、非连续张量、边界和错误输入。

| 版本 | 实现和测量 |
| --- | --- |
| 原 FNIT | CPU 依次散射、GPU 全域填充、CPU 还原位移。仍可通过独立函数默认参数执行。 |
| CUDA 有序散射 | GPU 稳定排序后逐项累加。sub-06 初始实现热运行用时 2.93–4.12 秒，控制点和最终逆场均无差异。 |
| CUDA 长段批量取数 | 保存相同的舍入和累加次序。sub-06 热运行散射中位数 0.283 秒，双例完整逆场文件与原 FNIT 相同。 |

## 7. 代码和参考文献

- [CUDA 坐标转换和有序散射](../../src/fnit/recon_all/mesh_inverse_gpu.py)、[求逆入口](../../src/fnit/recon_all/mni_warp_inverse.py)、[填充和平滑](../../src/fnit/recon_all/mni_warp_kernels.py)、[原有散射实现](../../src/fnit/recon_all/ca_register_inverse.py)与[逆场写盘](../../src/fnit/recon_all/ca_register_inverse_output.py)。
- FreeSurfer 8.2.0 的 [GCAMinvert](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/utils/gcamorph.cpp) 和 [warpfield](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/utils/warpfield.cpp)。
- Hoffmann M, et al. [SynthMorph: Learning Contrast-Invariant Registration Without Acquired Images](https://doi.org/10.1109/TMI.2021.3116879). IEEE Transactions on Medical Imaging, 2022, 41, 543–558.
