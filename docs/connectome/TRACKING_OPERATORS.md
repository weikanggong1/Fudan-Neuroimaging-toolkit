# PyTorch iFOD2 与 ACT 纤维追踪

[结构连接组流程](README.md) · [十人独立追踪实测](../../validation/standard/expanded/connectome117/independent/README.md) · [计时与精度指标](TRACKING_PERFORMANCE_OPTIMIZATION.md)

## 1. 功能与流程

`probabilistic_tractography` 从灰白质交界处播种。iFOD2 按白质纤维方向分布（FOD）沿圆弧采样，ACT 用五种组织的概率判断哪些路径可以继续、在哪里终止。函数返回流线、原始播种点、端点和长度。整条连接组流程通过 `FNIT_UKBconnectomePipeline` 调用同一追踪函数。

在[项目 Conda 环境](../../README.md#安装)中即可运行。指定 CUDA 时，PyTorch 在 GPU 上对多条流线进行批量采样。流线直接传给 SIFT2 和 FA 采样。FNIT 无需下载、编译或执行 MRtrix3。

```mermaid
flowchart TD
    FOD[归一化白质 FOD] --> INIT[初始方向采样]
    MASK[灰白质交界权重 GMWMI] --> SEED[界面播种]
    ACT[五组织概率 5TT] --> SEED
    SEED --> INIT
    INIT --> ARC[iFOD2 圆弧采样]
    FOD --> ARC
    ARC --> DECISION{ACT 组织判定}
    ACT --> DECISION
    DECISION -->|推进| ARC
    DECISION -->|终止| KEEP[筛选有效端点和长度]
    KEEP --> TRACKS[流线与播种点]
    TRACKS --> SIFT[SIFT2 权重]
    TRACKS --> FA[逐流线精准 FA]
    TRACKS --> REGION[图谱端点分配]
    REGION --> MATRIX[四种连接矩阵]
    SIFT --> MATRIX
    FA --> MATRIX
```

## 2. Python 调用、输入与输出

### 从 NIfTI 文件追踪

三个输入均应使用同一 DWI 世界坐标系。FOD 与解剖图像可采用不同分辨率，但 5TT 和 GMWMI 必须逐体素对应。文件输入直接读取图像的仿射和体素间距。也可以传入已加载的 nibabel 图像。 FOD、5TT 和 GMWMI 的体素值都须有限。若为文件显式传入仿射或间距，参数须与文件头一致。

```python
from fnit.connectome import probabilistic_tractography

tracking_result = probabilistic_tractography(
    wm_sh="wm_norm.nii",              # 归一化白质 FOD，8 阶时每个体素有 45 个系数
    five_tissue="five_dwi.nii",       # 组织概率，最后一维长度为 5
    gmwmi="gmwmi_dwi.nii",            # 与组织概率图同网格的交界权重
    n_seeds=10_000,                   # 尝试播种数，接受的流线数可能更少
    seed=0,                           # 当前追踪调用使用的随机种子
    device="cuda:0",                  # 在第一个可见的 GPU 上追踪
    output_tck="fnit_tracks.tck",     # 可选，导出到尚不存在的文件
)
print(tracking_result.seeds_attempted, len(tracking_result.paths))
print(tracking_result.endpoints.shape, tracking_result.accepted_seeds.shape)
```

### 复用内存中的张量

```python
import nibabel as nib
import numpy as np
import torch
from fnit.connectome import probabilistic_tractography

tracking_device = torch.device("cuda:0")
white_matter_fod_image = nib.load("wm_norm.nii")
five_tissue_image = nib.load("five_dwi.nii")
interface_image = nib.load("gmwmi_dwi.nii")
# 数组输入已经没有文件头，先核对两个解剖图像的网格。
assert five_tissue_image.shape[:3] == interface_image.shape
np.testing.assert_allclose(five_tissue_image.affine, interface_image.affine, rtol=0, atol=1e-6)

def image_tensor(image):
    return torch.from_numpy(image.get_fdata(dtype=np.float32)).to(tracking_device)

tracking_result = probabilistic_tractography(
    wm_sh=image_tensor(white_matter_fod_image),
    fod_affine=white_matter_fod_image.affine,       # FOD 体素中心到 DWI RAS 毫米
    five_tissue=image_tensor(five_tissue_image),
    five_tissue_affine=five_tissue_image.affine,    # 解剖体素中心到同一坐标系
    five_tissue_spacing_mm=five_tissue_image.header.get_zooms()[:3],
    gmwmi=image_tensor(interface_image),
    n_seeds=10_000,
    seed=0,
    lmax=8,
    max_length_mm=250.0,                           # 最大流线长度
    min_length_mm=None,                            # 使用 FOD 体素尺寸计算下限
    step_mm=None,                                  # 使用 FOD 体素尺寸计算步长
    max_angle_degrees=45.0,                        # 单步方向的最大转角
    cutoff=0.1,                                    # FOD 幅值阈值
    power=0.5,                                     # 圆弧概率的幂指数
)
```

### 输入与参数

令 `v` 为 FOD 三轴体素间距的几何平均值，单位为毫米。体素到世界坐标的仿射为有限、可逆的 `[4,4]` 矩阵，底行为 `[0,0,0,1]`。FOD、5TT 和 GMWMI 均支持 PyTorch 张量、NumPy 数组、nibabel 图像或 NIfTI 路径。

| 参数 | 默认值 | 含义 |
|---|---|---|
| `wm_sh` | 必填 | 归一化白质 FOD 的实球谐系数，形状 `[Xf,Yf,Zf,C]`，`C=(lmax+1)*(lmax+2)//2`。 |
| `fod_affine` | `None` | FOD 体素中心到 DWI RAS 毫米的变换。张量或数组输入须提供。 |
| `five_tissue` | 必填 | `[Xa,Ya,Za,5]`，依次为皮层灰质、皮层下灰质、白质、脑脊液和病理组织的概率。 |
| `five_tissue_affine` | `None` | 解剖网格体素中心到 DWI RAS 毫米的变换。张量或数组输入须提供。 |
| `gmwmi` | 必填 | `[Xa,Ya,Za]`，灰白质交界处的播种权重。数组沿用 5TT 的几何。 |
| `n_seeds` | 必填 | 正整数，播种尝试预算，对应独立参考的 `-seeds N -select 0`。 |
| `lmax` | `8` | 球谐最高阶数，须为非负偶数且与输入系数个数匹配。 |
| `five_tissue_spacing_mm` | `None` | 5TT 三轴间距，三个有限正数。缺省时取图像头信息，张量或数组取仿射前三列的空间范数。 |
| `fa` | `None` | 可选的 float32 FA 张量 `[Xf,Yf,Zf]`，与 FOD 同网格、同计算设备。按流线实际穿过各体素的长度计算加权均值。 |
| `seed` | `0` | PyTorch 追踪随机种子，非负整数。 |
| `tracking_threads` | `8` | 兼容旧调用，仍要求正整数。该参数不调节 GPU 并行度或 PyTorch 线程数。 |
| `max_length_mm` | `250.0` | 流线长度上限，有限正数。 |
| `min_length_mm` | `None` | 长度下限，默认 `2 × v`。显式值介于 0 与长度上限之间。 |
| `step_mm` | `None` | iFOD2 步长，默认 `v / 2`。显式值须为正数且小于最大长度。 |
| `max_angle_degrees` | `45.0` | 单步最大转角，取值范围 `(0, 90]` 度。 |
| `cutoff` | `0.1` | 初始方向和传播使用的 FOD 幅值下限，正数。 |
| `power` | `0.5` | 圆弧概率的幂指数，正数。每步用起点、中点和终点三个位置评估。 |
| `output_tck` | `None` | 可选的新 `.tck` 文件路径。省略时仅在内存中返回结果。 |
| `device` | `None` | 计算和返回张量的设备，例如 `cuda:0` 或 `cpu`。缺省时跟随 FOD 张量，文件和数组默认使用 CPU。 |
| `batch_size` | `None` | 批次大小由内部决定，传入其他值会报错。 |
| `arc_proposals` | `None` | 内部按待采样点数调整候选方向数，传入其他值会报错。 |
| `compile_arc` | `False` | 仅兼容旧默认参数。显式启用会报错。 |

### 输出 `Tractogram`

设 `T` 为接受的流线总数，`Pi` 为第 `i` 条流线的存储点数。各字段按相同的流线顺序排列。

| 字段 | 结构与含义 |
|---|---|
| `paths` | 长度 `T` 的元组，每项为 float32 张量 `[Pi,3]`，坐标为 DWI RAS 毫米。 |
| `endpoints` | float32 `[T,2,3]`，分别为各条流线的首尾点。 |
| `lengths_mm` | float32 `[T]`，每条流线的折线长度，单位为毫米。 |
| `mean_fa` | 传入 `fa` 时为 float32 `[T]`，否则为 `None`。整条流程另在追踪后执行精准 FA 采样。 |
| `seeds_attempted` | 整数，记录请求的播种预算。通过 `len(paths)` 读取接受数。 |
| `accepted_seeds` | float32 `[T,3]`，每条流线对应的播种点。双向路径的播种点可能位于路径内部。 |
| `native_provenance` | 兼容字典。`backend` 为 `fnit-torch-ifod2-act`。SIFT2 从 `["tck_header"]["step_size"]` 读取实际步长，无需 TCK 文件。 |

`native_provenance["tck_header"]` 中的 `count` 表示接受数，`total_count` 记录 FNIT 的播种预算。参考端的 TCK 可能只计入初始化成功的候选轨迹，因此两个文件的 `total_count` 不能用来判定输入预算是否相同。跨软件比较时核对 `n_seeds` 与 `-seeds`。如需保存每条轨迹的原始播种位置，应另存 `accepted_seeds` 或使用[完整流程的缓存](checkpoints.md)。

如果没有任何流线被接受，组件返回空流线集合，整条连接组流程会在进入 SIFT2 前报错。检查三张图像是否在同一物理空间、交界权重是否有效、系数阶数与方向顺序是否正确。

### 对照用影像导出

`write_tracking_image(value, affine, output_path, voxel_spacing_mm=None)` 从 `fnit.connectome.tracking` 导入，用于将内存中的数据写为未压缩 NIfTI-2。`value` 为张量、数组或 nibabel 图像，`affine` 为体素到 RAS 毫米的变换，`output_path` 以 `.nii` 结尾，`voxel_spacing_mm` 可指定三个独立的头文件间距。函数返回输出路径，保留原网格。常规追踪无需导出这些中间文件。

## 3. 命令行调用

连接组命令从校正后 DWI 开始自动估计 FOD、追踪和生成矩阵。若只需从已有 FOD 生成流线或导出 TCK，请使用第 2 节的 Python 调用。下例复用已有结构分区、图谱和配准，不需要重新运行解剖重建。

```bash
# 所有文件来自同一受试者。bvec 必须是校正后旋转过的梯度方向。
FNIT_UKBconnectomePipeline \
  --dwi corrected_dwi.nii.gz --bvals dwi.bval --bvecs rotated.bvec \
  --t1 brain.nii --t1-segmentation parc.nii --atlas-dwi atlas.nii \
  --brain-mask brain_mask.nii.gz --response-mask brain_mask.nii.gz \
  --dwi-to-t1-world dwi_to_t1_ras.txt \
  --n-seeds 10000 --seed 0 --assignment-radius 4 \
  --device cuda:0 --output-dir results/sub-01
```

`dwi_to_t1_ras.txt` 是从 DWI 到 T1 的 4×4 世界坐标变换，单位为毫米。显式单图谱模式写出 `connectome_count.csv`、`connectome_sift2_fbc.csv`、`connectome_mean_length.csv` 和 `connectome_mean_fa.csv`。其余参数及图谱文件见[完整流程](README.md#3-命令行调用)。需要换图谱复用同一批流线时，请设置 [`--checkpoint-dir`](checkpoints.md)。

## 4. 原软件等价调用

在独立的 MRtrix3 环境中，可用以下命令对照追踪参数。这里的文件为参考端白质 FOD、5TT 和交界图。FNIT 的生产代码不执行该命令。

```bash
MRTRIX_RNG_SEED=0 MRTRIX_CONFIGFILE=/dev/null \
  tckgen wm_norm.nii reference_tracks.tck \
  -algorithm iFOD2 -seed_gmwmi gmwmi_dwi.nii -act five_dwi.nii \
  -seeds 10000 -select 0 -maxlength 250 -angle 45 \
  -cutoff 0.1 -samples 3 -power 0.5 -nthreads 1 \
  -config RealignTransform false -config NIfTIUseSform true \
  -config NIfTIAutoLoadJSON false -config TckgenEarlyExit false
```

如在 Python 中指定了步长和最短长度，参考命令需同步添加 `-step` 和 `-minlength`，单位均为毫米。完整的独立参考命令、配置和下游权重计算见[十人参考脚本](../../validation/standard/expanded/connectome117/reference.py)。

## 5. 真实数据上的精度与耗时

[本版逐人和分步骤报告](../../validation/standard/expanded/connectome117/independent/README.md)采用 OpenNeuro ds003138，10 人，每人 117 帧校正 DWI、84 个图谱节点、10,000 次播种。两端分别生成流线。计时从共同输入开始，涵盖信号建模、追踪、SIFT2 加权、逐流线 FA 和矩阵生成。EDDY、结构分区及配准提前完成。

相同整数种子控制各自的随机序列，PyTorch 和 MRtrix3 产生的播种坐标和方向可以不同。独立追踪看接受数、连接边重叠、边权及长度和 FA 一致性。若要单独考察 SIFT2 或端点分配的数值误差，参见[固定流线对照](../../validation/standard/expanded/connectome117/README.md)。

![十人独立追踪及连接矩阵对照](../../validation/standard/expanded/connectome117/independent/agreement.png)

## 6. 更新记录

- 2026-12-15，`torch-ifod2-act-v3` 在 FNIT 内完成追踪。新结果直接保留接受的播种点，缓存按核心源码和数值版本区分。
- 2026-12-15，[响应函数复测](../../validation/standard/expanded/connectome117/THRESHOLD_RECHECK.md)核对了扩散壳均值及阈值判断对组织计数的影响。
- 2026-10-09，旧版使用 CPU 追踪程序，相关耗时仅用于[历史比较](../../validation/connectome/native_tracking_20261009/README.md)。

## 7. 原实现与参考文献

- [FNIT 追踪源码](../../src/fnit/connectome/tracking.py)与[流程入口](../../src/fnit/connectome/pipeline.py)。
- [MRtrix3 参考实现](https://github.com/MRtrix3/mrtrix3)、[tckgen](https://github.com/MRtrix3/mrtrix3/blob/3.0.4/cmd/tckgen.cpp)、[iFOD2](https://github.com/MRtrix3/mrtrix3/blob/3.0.4/src/dwi/tractography/algorithms/iFOD2.h)、[ACT 追踪逻辑](https://github.com/MRtrix3/mrtrix3/blob/3.0.4/src/dwi/tractography/tracking/exec.h)。
- Tournier JD, Calamante F, Connelly A. Improved probabilistic streamlines tractography by 2nd order integration over fibre orientation distributions. ISMRM 2010, 1670.
- Smith RE et al. [Anatomically-constrained tractography](https://doi.org/10.1016/j.neuroimage.2012.06.005). *NeuroImage* 62 (2012), 1924–1938.
- Smith RE et al. [SIFT2](https://doi.org/10.1016/j.neuroimage.2015.06.092). *NeuroImage* 119 (2015), 338–351.
- Tournier JD et al. [MRtrix3](https://doi.org/10.1016/j.neuroimage.2019.116137). *NeuroImage* 202 (2019), 116137.
