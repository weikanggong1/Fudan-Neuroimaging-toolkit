# GPU 白质面定位影像

**2026-12-14** [新一轮十例配对及脑图](MESH_PRECISION_1214.md)。同一批 ds000030、ds000114 各 5 人，网格流程从 9 人通过质控提高到 10 人。新版命令行中位数 98.73 秒。旧版和新版都通过的 9 人中，低信号合并 Dice 从 0.4667 升至 0.6077，召回率下降。

**2026-12-14** 此前的[十人配对、原版耗时及逐脑区结果](MESH_DK68.md)。下文保留前版开发试验。

## 1. 功能

下游[局部表面精修](../../src/fnit/recon_all/mesh_refinement_gpu.py)沿两层表面的外法线在 −0.5、0、+0.5 mm 采样。有效剖面要求内外强度差大于 8，中心强度在 8 至 110 之间且两层间距大于 1.2 mm。分别对有效中心强度和支持权重做五轮邻域平均，相除得到局部目标。梯度阻尼取每侧有效剖面的强度差中位数。位移限于 ±0.18 mm，再做邻域平均和薄层保护。输出表面仍需通过单面自交和两面穿越检查。参数随主流程固定。详见[原版定位逻辑和真实对照](MESH_DK68.md)。

[run_placement_images](../../src/fnit/recon_all/mesh_placement_gpu.py) 生成白质面初次定位和最终精修使用的强度图。两次定位使用相同的体积处理规则，所用表面、分区与顶点约束不同。GPU 只需算一次，生成的两个标准文件分别供两步读取。此函数不移动顶点，也不生成软脑膜面的定位图。

```mermaid
flowchart LR
    B[brain.finalsurfs] --> C[限制白质高强度]
    W[wm] --> C
    W --> N[统计邻域白质数]
    C --> S[检测非白质亮区]
    N --> S
    S --> F[闭运算和边界扩展]
    F --> Z[清除亮区并恢复原值 255 的点]
    B --> Z
    Z --> P[mrisps.wpa]
    Z --> Q[mrisps.white]
    Z --> T[可选返回 CUDA 张量]
```

GPU 实现沿用 [FNIT 白质面定位的体积规则](../../src/fnit/recon_all/place_surface_volume.py)。将 `wm >= 5` 视为白质，对应强度上限为 110。在 3 × 3 × 3 邻域内统计白质体素数，图像外沿重复边界值。非白质中强度大于 125 且邻域白质数小于 13 的点作为亮区种子。按同一邻域做一次闭运算，标记相邻且强度至少为 100 的外边界。核心向零强度区域扩展三轮，核心与边界均置零，最后将输入中值为 255 的体素恢复为 110。计算使用 CUDA 整型及 FP32，CPU 负责文件和压缩。

## 2. Python 调用与文件格式

```python
from pathlib import Path
from fnit.recon_all.mesh_placement_gpu import run_placement_images

placement_report, search_volume = run_placement_images(
    root=Path("/data/fnit/sub-06"),  # 已有两个输入文件的被试目录
    device="cuda:0",                 # 进程可见的第一张 GPU
    return_tensor=True,               # 供后续顶点采样直接使用，省去读盘
)
print(placement_report["changed_voxels"], search_volume.shape)
```

`root` 和 `device` 必填，设备必须含 CUDA 编号。`return_tensor` 为仅限关键字的可选参数，默认 `False` 时仅返回报告。报告记录设备、处理时间、亮区核心与边界数、恢复的 255 体素数和实际变化体素数。无须新增权重。各文件都在 `root/mri` 下，必须使用相同的 256³、1 mm LIA 网格和 uint8 类型。目标路径已存在时停止。

| 文件 | 用途 |
| --- | --- |
| `brain.finalsurfs.mgz` | 输入，表面重建用的脑内强度图，可含特殊值 255 |
| `wm.mgz` | 输入，白质编辑值图，保留原有数值，不能预先转成 0 和 1 |
| `mrisps.wpa.mgz` | 输出，白质面初次定位所用的强度图 |
| `mrisps.white.mgz` | 输出，最终白质面精修所用的强度图 |

如果上游数据已在显存，`placement_tensor(brain, wm)` 可直接接收同一 CUDA 设备上的两个三维 uint8 张量。它按顺序返回强度图与亮区图，后者以 0、100、130 分别表示其他区域、亮区边界、扩展后的核心。此接口不读写文件。

返回的强度图按 `[i,j,k]` 索引。对于本页限定的构像，表面 tkReg RAS 坐标 `(x,y,z)` 的毫米值对应 `(128-x,128-z,128+y)`。沿表面法向采样时应先完成坐标换算，再在连续体素坐标上做三线性插值。PyTorch 的 `grid_sample` 对输入 `[1,1,i,j,k]` 按 `(k,j,i)` 接收归一化采样位置。

## 3. 命令行

```bash
# 与上面的 Python 示例任选一种。位置参数为被试目录，设备默认 cuda:0
python -m fnit.recon_all.mesh_placement_gpu /data/fnit/sub-06 --device cuda:0
```

命令在标准输出打印 JSON 报告。在实际[网格重建](MESH_GPU.md)中使用 FNIT 的上游影像。第 5 节给出固定上游输入、单独验证体积算子的方法。

## 4. 原软件对照

以下是 FreeSurfer 8.2 左侧白质面定位的对应调用，假定参考目录中已经有相关影像、统计、表面和分区文件。使用新的输出目录，以免覆盖参考文件。FNIT 运行时无需原版二进制。原命令还执行表面变形，本模块只对照 `--outvol` 生成的体积。

```bash
reference_subject=/data/fs/sub-06
mri_directory="$reference_subject/mri"
surface_directory="$reference_subject/surf"
label_directory="$reference_subject/label"
check_directory=/data/check/fs-placement-06
mkdir -p "$check_directory"

# 两次定位共用的影像、组织图和灰白质强度阈值
white_options=(
  --adgws-in "$surface_directory/autodet.gw.stats.lh.dat"
  --seg "$mri_directory/aseg.presurf.mgz" --threads 4
  --wm "$mri_directory/wm.mgz" --invol "$mri_directory/brain.finalsurfs.mgz"
  --lh --white --restore-255 --rip-bg --rip-bg-lof
)

# 初次白质面定位
mris_place_surface "${white_options[@]}" --nsmooth 5 --rip-bg-no-annot \
  --i "$surface_directory/lh.orig" --o "$check_directory/lh.white.preaparc" \
  --outvol "$check_directory/mrisps.wpa.mgz"

# 最终白质面精修，使用已归档的初次定位结果和分区
mris_place_surface "${white_options[@]}" --nsmooth 0 \
  --rip-label "$label_directory/lh.cortex.label" \
  --rip-surf "$surface_directory/lh.white.preaparc" --aparc "$label_directory/lh.aparc.annot" \
  --i "$surface_directory/lh.white.preaparc" --o "$check_directory/lh.white" \
  --outvol "$check_directory/mrisps.white.mgz"
```

## 5. 真实数据单步对照

使用 [OpenNeuro ds000114 v1.0.2](https://openneuro.org/datasets/ds000114/versions/1.0.2) 的两例 ses-test。将 FreeSurfer 8.2.0（d932c45）归档的 `brain.finalsurfs` 和 `wm` 放入隔离目录，再运行本模块。两个被试、每人两幅定位图共 67,108,864 个体素，**四幅图均与对应参考逐体素一致**，形状、仿射和数据类型也一致。亮区图与 FNIT 原有 CPU 实现完全一致。该实验隔离了上游差异，不能据此推断原始 T1w 到白质面顶点的误差。

| 被试 | 边界体素 | 扩展后核心体素 | 恢复的 255 体素 | 实际变化体素 | wpa 差异数 | white 差异数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| sub-06 | 6,631 | 95,115 | 897 | 35,716 | 0 | 0 |
| sub-07 | 620 | 10,767 | 997 | 13,002 | 0 | 0 |

部分扩展区原值已经是零，因此亮区体素数与实际变化体素数不同。下图从 LIA 第二维索引 70 至 184 中选取变化体素最多的轴位切片。依次显示输入、输出、变化位置。青色表示限制白质强度，橙色表示亮区清零，黄色表示将 255 恢复到 110。

![两例定位强度图及发生改变的体素](../../validation/recon_all/optimizations/20261213_h200_mesh/placement.png)

单卡 H200，环境同[解剖预处理实验](MESH_ANATOMY_GPU.md)。时间单位为秒，首轮从读取两幅影像到写完两个 MGZ。纯 GPU 算子报告数据已在显存时连续 4 次同步计时的中位数。CPU 算子对内存中的数组各测 1 次。FreeSurfer 参考记录仅有完整重建耗时，缺少独立的体积准备计时。

| 环节 | sub-06 | sub-07 |
| --- | ---: | ---: |
| 读取和传入显存 | 0.14224 | 0.09586 |
| 首轮 GPU 处理与计数 | 0.13899 | 0.01277 |
| 压缩及写入两幅影像 | 0.17203 | 0.20798 |
| **本模块全程** | **0.45326** | **0.31660** |
| 单独 GPU 算子，预热后 | 0.01231 | 0.01234 |
| 单独 FNIT CPU 算子 | 4.00844 | 3.57167 |

可在单独目录复现同输入验证。以下代码只用于离线评估。

```python
from pathlib import Path
import nibabel as nib
import numpy as np
from fnit.recon_all.mesh_placement_gpu import run_placement_images

for subject_name in ("sub-06", "sub-07"):
    reference_mri = Path("/data/fs") / subject_name / "mri"
    candidate_root = Path("/data/check/placement") / subject_name
    candidate_mri = candidate_root / "mri"
    candidate_mri.mkdir(parents=True, exist_ok=False)
    # 只链接两幅输入，参考输出始终保留在原目录
    for filename in ("brain.finalsurfs.mgz", "wm.mgz"):
        (candidate_mri / filename).symlink_to(reference_mri / filename)
    print(run_placement_images(candidate_root, "cuda:0"))
    for filename in ("mrisps.wpa.mgz", "mrisps.white.mgz"):
        candidate = nib.load(candidate_mri / filename)
        reference = nib.load(reference_mri / filename)
        assert candidate.shape == reference.shape
        assert candidate.get_data_dtype() == reference.get_data_dtype()
        np.testing.assert_allclose(candidate.affine, reference.affine, rtol=0, atol=1e-5)
        np.testing.assert_array_equal(np.asarray(candidate.dataobj), np.asarray(reference.dataobj))
```

## 6. 更新记录

- 原有 [CPU 体积步骤](../../src/fnit/recon_all/place_surface_volume.py)使用 `prepare_placement_volume` 的白质模式，保留为对照。
- GPU 初版共用两次白质面定位的准备结果，并可直接返回显存张量。两例的纯算子耗时从 4.008 / 3.572 秒降至 0.0123 / 0.0123 秒。写盘和表面优化不计入纯算子时间。

## 7. 参考

- [FreeSurfer mris_place_surface 源码](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/mris_make_surfaces/mris_place_surface.cpp)和 [recon-all 脚本](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/scripts/recon-all)。
- Fischl 与 Dale，2000，[皮层厚度测量方法](https://doi.org/10.1073/pnas.200033797)。
- Fischl，2012，[FreeSurfer](https://doi.org/10.1016/j.neuroimage.2012.01.021)。
