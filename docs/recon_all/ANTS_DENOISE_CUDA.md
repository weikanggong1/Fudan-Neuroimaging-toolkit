# recon-all 的 GPU 自适应非局部均值去噪

## 1. 功能和流程

`denoise_volume` 接收 FNIT 已生成的 `mri/brain.mgz`，降低脑组织强度中的局部噪声，输出 `mri/antsdn.brain.mgz` 供白质分割使用。这里的输入已经过配准、强度归一化和脑提取。原始 T1w 应交给[完整重建入口](README.md)。

```mermaid
flowchart LR
    A[brain.mgz] --> B[局部均值、方差和残差]
    B --> C[预计算每个候选的残差能量]
    C --> D[搜索相邻图像块并计算权重]
    D --> E[按原顺序合并重叠估计]
    E --> F[半向上取整并保留 MGH 元数据]
    F --> G[antsdn.brain.mgz]
    G --> H[白质分割]
```

沿用[已有 Numba 实现](DENOISE_NUMBA.md)的高斯噪声模型、3×3×3 局部统计窗和图像块、5×5×5 搜索窗。每个中心最多检查 124 个相邻候选。候选的局部残差能量与当前搜索中心无关，GPU 只计算一次。中心间并行，每个中心内仍按原来顺序累加权重，最后按相邻中心的原有顺序读取估计值，避免浮点原子加改变求和顺序。局部统计在边界重复最外层体素，图像块距离只用双方都在影像边界内的体素。

GPU 后端使用 PyTorch 分配 CUDA 张量，用 Triton 计算权重和合并结果。保留 float32 累加及局部统计中的双精度计算，指数用双精度求值后转回 float32，禁用乘加融合。全局 TF32 设置不变。CPU 负责文件读写和调度。该步骤不调用 FreeSurfer、ANTs 或封装软件，也不需模型权重。

## 2. Python 调用、输入和输出

在仓库主页的 Conda 环境运行。GPU 版本使用其中的 PyTorch、Triton 和 NiBabel。默认 CPU 路径沿用 Numba。

```python
from fnit.recon_all.ants_denoise_python import denoise_volume

denoising_result = denoise_volume(
    input_file="/data/fnit/sub-06/mri/brain.mgz",       # 已生成的三维脑图像
    output_file="/data/fnit/check/antsdn.brain.mgz",    # 新的去噪结果路径
    backend="triton",                                   # 选择 GPU 去噪
    device="cuda:0",                                    # 当前进程可见的第 0 张卡
)
print(denoising_result["voxels"], denoising_result["total_seconds"])
```

| 参数 | 类型和默认值 | 含义 |
| --- | --- | --- |
| `input_file` | 路径，必填 | 三维 uint8 MGH/MGZ 文件，轴顺序为 (X,Y,Z)。GPU 固定配方支持每轴 1 至 256 个体素，标准重建为 256³。 |
| `output_file` | 路径，必填 | 输出 .mgh 或 .mgz 文件，指定与输入不同的路径以保留原图。输出目录自动创建，已有同名文件会被覆盖。 |
| `backend` | 字符串，默认 `"numba"` | `"numba"` 运行原有 CPU 核，`"triton"` 运行 CUDA 核，GPU 不可用或计算失败时抛出异常。 |
| `device` | 字符串，默认 `"cuda:0"` | GPU 模式须明确指定 `cuda:N`，N 为当前可见的逻辑序号。CPU 模式忽略此项。 |

输出为单幅三维 uint8 影像。先将非负估计限制到 0 至 255，再执行 `floor(value + 0.5)`。输出继承输入的维度、仿射、体素尺寸、MGH 文件头和尾部标签。返回字典含 `voxels`（写出体素数）、`total_seconds`（从读入到写盘的秒数）、`backend`（实际后端）和 `device`（实际计算设备）。

已有 CUDA 图像可直接调用 `fnit.recon_all.ants_denoise_triton.denoise_tensor(image)`。`image` 是上述形状的三维 CUDA uint8 张量。函数返回同形状、同设备的 float32 去噪估计，保留取整前的数值，不读写文件。每批最多处理 2,097,152 个有效中心，所有批次均参与最终合并。

## 3. 命令行和完整重建接入

```bash
python -m fnit.recon_all.ants_denoise_python \
  --i /data/fnit/sub-06/mri/brain.mgz \
  --o /data/fnit/check/antsdn.brain.mgz \
  --backend triton --device cuda:0
```

`--i`、`--o`、`--backend` 和 `--device` 分别对应表中的四个参数。单独运行模块时，省略 `--backend` 使用原有 CPU 核。

完整重建通过当前进程的 `FNIT_RECON_DENOISE_BACKEND` 选择去噪后端，允许 `numba`（默认）和 `triton`。以下命令只为本次调用启用 GPU 去噪，其他步骤仍按完整重建各自的后端执行。该开关不会将其余 CPU 步骤切换到 GPU。

```bash
FNIT_RECON_DENOISE_BACKEND=triton fnit-recon-all \
  /data/public/sub-06_T1w.nii.gz /data/fnit/runs/new-sub-06 \
  --weights-dir /data/fnit/weights --assets-dir /data/fnit/assets \
  --backend python --topology-backend python-ga --device cuda:0 --threads 4
```

上述命令需要新的被试目录及通过校验的模型和模板，其他参数见[重建手册](README.md)。完整流程的 `fnit-native-free-run.json` 中，`denoising` 记录实际调用结果，`stages` 下的 `ants_denoise` 记录阶段计时。单独运行旧版体积前段脚本时，请核对该脚本是否接入相同选项。

## 4. 原软件对应命令

下列 FreeSurfer 命令只用于独立参考。对照时保持输入文件完全一致并分开保存结果。

```bash
AntsDenoiseImageFs -i /data/fnit/sub-06/mri/brain.mgz \
  -o /data/reference/sub-06/antsdn.brain.mgz
```

默认使用高斯模型，不传 `--rician`。对应整例为 `recon-all -i sub-06_T1w.nii.gz -s sub-06 -all`。独立参考不进入 FNIT 的生产输入。

## 5. 精度、性能与可复现实验

从仓库根目录对真实的 `brain.mgz` 执行下面的命令。脚本按轮交替先后次序，每一轮都重新读写文件。输出目录必须尚不存在。

```bash
PYTHONPATH=src python tools/benchmark_recon_denoise_gpu.py \
  --input /data/fnit/sub-06/mri/brain.mgz \
  --output-dir /data/fnit/validation/new-sub-06-denoise \
  --device cuda:0 --repeat 2
```

| 参数 | 说明 |
| --- | --- |
| `--input` | 必填，两个后端共用的真实三维 uint8 脑图像文件。 |
| `--output-dir` | 必填，保存各轮 `numba-N.mgz`、`triton-N.mgz` 和 `report.json` 的新目录。 |
| `--device` | 默认 `cuda:0`，用于 GPU 的逻辑设备编号。 |
| `--repeat` | 默认 2，正整数，每个后端的执行次数，包含首次。 |
| `--reference` | 可选，同一输入生成的独立原软件输出路径，只用于运行后对照。 |

报告记录输入和源码 SHA-256、设备和版本。每次调用的墙钟包括图像加载、数据传输、必要的首次编译、计算、取整及写盘，排除模块导入、CUDA 上下文初始化和事后评分。后续各轮取中位数。显存报告为本进程的 PyTorch 分配峰值和保留峰值。脚本对照每轮的体素值、绝对误差、仿射、类型和完整解压 MGH，并将后续 GPU 结果与首轮核对。这些检查中，FNIT CPU 与 GPU 的解压内容不同或重复 GPU 输出不同均以退出码 2 报告。独立原软件对照单列，因为官方写盘可能改变尾部标签。

### 本次 H200 同输入结果

2026-12-12，使用 [ds000114 的两例公开影像](MESH_GPU.md)各自存档的 FreeSurfer 8.2.0 `brain.mgz`，只在本项测试固定输入。各后端各读写两轮，表中是每轮的秒数。首轮可复用磁盘编译缓存，另一次清空缓存前的首次编译及运行在 sub-06 用时 9.36 秒。

| 被试 | FNIT Numba 首轮 / 次轮 | Triton 首轮 / 次轮 | GPU 与官方去噪图差异体素 | 次轮加速比 |
| --- | ---: | ---: | ---: | ---: |
| sub-06 | 18.936 / 18.339 | 0.986 / 0.431 | 0 / 16,777,216 | 42.6× |
| sub-07 | 15.749 / 15.451 | 1.082 / 0.396 | 0 / 16,777,216 | 39.0× |

两例 CPU 与 GPU 的解压 MGH 内容一致，GPU 分配峰值均低于 3.13 GB。官方图像来自独立存档，另行读入核对，只有 FNIT 两个后端在本次计时。该核属于完整流程的可选优化，实验性网格流程没有经过这个步骤。

### 历史原软件对照

[2026-09-27 的同输入实验](../../validation/recon_all/python_gpu_port/ANTS_DENOISE_STATUS.md)中，FNIT Numba 与 FreeSurfer 的 16,777,216 个体素、仿射和 MGH 固定头全部一致，官方输出尾部多 1 字节。两者单次 CLI 用时分别为 19.72 秒和 27.58 秒。该记录只适用于当时的输入、版本和硬件。整例时间还包括拓扑、表面配准、标注与统计等步骤，详见[整例基准](README.md)。

## 6. 版本与基准记录

- 2026-12-12，在 FNIT 提交 `c709e82d` 基础上增加可选 Triton 去噪、完整入口开关和同输入 CPU/GPU 对照脚本。
- 2026-09-27，原有 Numba 后端完成单例同输入[逐体素对照](../../validation/recon_all/python_gpu_port/ants_denoise_numba_20260927.json)。

## 7. 参考文献与代码

- Manjón JV 等，Adaptive non-local means denoising of MR images with spatially varying noise levels，*Journal of Magnetic Resonance Imaging*，2010，[DOI](https://doi.org/10.1002/jmri.22003)。
- Fischl B，FreeSurfer，*NeuroImage*，2012，[DOI](https://doi.org/10.1016/j.neuroimage.2012.01.021)。
- [FreeSurfer 固定版本的命令入口](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/AntsDenoiseImageFs/AntsDenoiseImageFs.cpp)和[固定版自适应非局部均值滤波器](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/AntsDenoiseImageFs/itkAdaptiveNonLocalMeansDenoisingImageFilter.hxx)。滤波器版权归 Insight Software Consortium，许可见 [Apache 2.0](../../licenses/Apache-2.0.txt) 和[第三方说明](../../THIRD_PARTY_NOTICES.md)。
- FNIT 的 [CPU 核](../../src/fnit/recon_all/ants_denoise_core.py)、[GPU 核](../../src/fnit/recon_all/ants_denoise_triton.py)和[配对脚本](../../tools/benchmark_recon_denoise_gpu.py)。
