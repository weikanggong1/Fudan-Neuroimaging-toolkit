# 颅骨配准与组织体积

`FNIT_sienax` 从同一网格的 T1 图和 FAST 组织部分容积图估计颅骨缩放系数，返回原始体积与校正体积。计算可分两步运行，便于单独复核组织估计或颅骨配准。该模块用于单次采集的横断面测量。上游需先生成脑图、组织分割和标准空间反向变换。

```mermaid
flowchart LR
  A[全头 T1] --> B[表面形变与颅骨搜索]
  C[同网格 T1 脑图] --> D[脑仿射配准]
  D --> E[颅骨配准]
  B --> E
  E --> F[颅骨尺度与剪切]
  D --> G[脑旋转与平移]
  F --> H[刚性细化]
  G --> H
  H --> I[三轴尺度乘积]
  J[FAST 组织部分容积图] --> K[体积积分]
  L[模板区域与逆场] --> K
  K --> M[校正后体积]
  I --> M
```

## 输入

`anat`、`assets`、`out` 都接收字符串或 `pathlib.Path`。每次调用使用一个访视和独立的结果目录。图像按下表的文件名直接放在相应目录中。

| `anat` 中的文件 | 类型和作用 |
|---|---|
| `T1_iso.nii.gz` | 1 mm 各向同性、覆盖整个头部的三维 T1，取偏场校正前的图像，用于表面形变和颅骨搜索。 |
| `T1_brain_pre.nii.gz` | 与上图同网格的三维脑图，颅外信号置零，保留脑内原始强度。用于第一次仿射和最后的刚性细化。 |
| `T1.nii.gz` | 同网格 T1 参考图，用于核对 PVE 几何和计算单体素体积。可用去偏图，强度不参与体积积分。 |
| `T1_brain_pve_0.nii.gz` | 三维 CSF 部分容积分数，取值 0–1，脑外置零。 |
| `T1_brain_pve_1.nii.gz` | 三维 GM 部分容积分数。 |
| `T1_brain_pve_2.nii.gz` | 三维 WM 部分容积分数。 |
| `MNI_to_T1_warp.nii.gz` | 可选，T1 网格上的四维相对位移场，末轴为 3。采用 FSL scaled-mm 约定，采样位置从 T1 输出点指向 MNI 输入点。可由 FNIT `invwarp` 生成。 |

标准模板均为 MNI152 2 mm 网格，形状 91 × 109 × 91。使用已获许可的本地标准数据目录作为 `assets`。代码对照下列 SHA-256 校验原始压缩文件，没有随包分发资源。请遵守 [FSL 许可](https://fsl.fmrib.ox.ac.uk/fsl/docs/license.html)。

| `assets` 中的文件 | 用途 | SHA-256 |
|---|---|---|
| `MNI152_T1_2mm_brain.nii.gz` | 脑配准，414185 字节 | `09c925ad165dfbe6b41b572876d67e9bbf8c5e26517e7817f9b43a8256227f53` |
| `MNI152_T1_2mm_skull.nii.gz` | 颅骨配准，17658 字节 | `84d81cf10fba646d97f137e07736b16bd2d3a514f5f816fae0c4ca849eb131c0` |
| `MNI152_T1_2mm_strucseg_periph.nii.gz` | 可选，pgrey | `1f8700fed8fcd0048e4d26fdfebfe97b02899c7bb5ce801235461394b62efacc` |
| `MNI152_T1_2mm_strucseg.nii.gz` | 可选，vcsf | `eb4f1e596ca85aadaefc359d409fb9a3e27d733e6def04b996953b7c54bc26d4` |

运行环境使用项目 Conda 环境和 CUDA。默认使用第一张可见显卡，开启 TF32，使用两个 PyTorch CPU 线程，将当前进程 PyTorch 分配器上限设为显卡总量的 95% 和 5 GB 中较小者。建议在独立进程中运行。CPU 辅助完成图像读写、固定拓扑构造、按顺序累加质心及边长、参数优化调度与小矩阵运算。形变、影像采样、配准代价和体积积分在 GPU 上完成。

## Python 调用

```python
from pathlib import Path
from fnit.sienax import FNIT_sienax

anatomy_directory = Path("input/anat")       # 一个访视的 T1、PVE 和逆场
standard_directory = Path("templates")        # 本地 MNI152 标准模板
result_directory = Path("results/sienax")     # 独立输出目录
result = FNIT_sienax(anatomy_directory, standard_directory, result_directory)
print(result["vscale"], result["normalised_mm3"]["brain"])
```

`run` 和 `FNIT_sienax` 是同一函数。若要分别复核两步，可使用以下接口。

```python
from fnit.sienax import run_tissue, run_skull

# 只积分 PVE。返回按组织简称索引的体积字典。
native = run_tissue(anatomy_directory, standard_directory, result_directory)
# 传入上一步的 tissue.json 时核对同目录的 tissue_qc.json 及各输入摘要。
scaled = run_skull(anatomy_directory, standard_directory, result_directory,
                   tissue=result_directory / "tissue.json")
```

## 命令行

```bash
# 全流程
python -m fnit.sienax --anat input/anat --assets templates --out results/sienax
# 只计算原始体积
python -m fnit.sienax --anat input/anat --assets templates --out results/tissue --stage tissue
# 只计算颅骨缩放因子
python -m fnit.sienax --anat input/anat --assets templates --out results/skull --stage skull
```

`--anat` 指定输入图像目录，`--assets` 指定标准模板目录，`--out` 指定结果目录。`--stage` 默认 `all`。仅执行 `skull` 时只需前两张 T1 和脑、颅骨模板。仅执行 `tissue` 时需要 T1 参考图和三张 PVE。缺少逆场或区域模板时，程序省略相应区域，原因见 `tissue_qc.json` 的 `missing`。现有模板摘要或空间几何不匹配时会报错。

## 输出和定义

完整调用写入 `report.json` 并返回内容相同的字典。

- `vscale` 是三轴缩放的乘积，无量纲。要求变换保持方向，最终值需与颅骨配准的行列式一致。
- `native_mm3` 为原网格体积，`normalised_mm3` 为原体积乘 `vscale`，单位均为 mm³。
- `seconds` 为两步串联的实际时间，包含输入校验和中间产物读写。

| 简称 | 对应的积分区域和计算 |
|---|---|
| `pgrey` | 外周模板三线性回投后取 ≥0.5，在其内积分 GM。 |
| `vcsf` | 标准结构模板先取 ≥4.5 并二值化，最近邻回投后积分区域内 CSF。 |
| `grey`、`white` | 分别对整张 GM、WM 分数图求和，乘体素体积。 |
| `brain` | `grey + white`，另与逐体素相加后的全图积分交叉验证。 |

`tissue.json` 与 `skull.json` 分别保存分步结果，`tissue_qc.json` 和 `skull_qc.json` 保存摘要、几何、分步时间、设备与显存信息。颅骨步骤还写出 `brain_skull.nii.gz`、`pairreg1.mat`、`pairreg2.mat`、`fixed.mat`、`pairreg3.mat`。矩阵按 FSL scaled-mm 坐标解释。

## 算法和原软件对照

用直方图稳健范围与加权质心初始化 2,562 顶点网格，逐步平衡强度、曲率和相邻顶点间距。一次更新执行 1,000 步，自交评分高于 4,000 时从初始网格以更高平滑强度重算。沿法线寻找骨区后的正梯度峰。先对脑图做多尺度仿射，再以该矩阵为初值在 2 mm 层配准颅骨。保留第一次的旋转和平移、第二次的尺度和剪切，最后只调整六个刚性参数。

下列独立参考命令在 FSL 环境、独立空目录执行。输入与 FNIT 相同。此比较从预先准备的组织图和 T1 开始，不涉及上游分割和配准的重估。运行 FNIT 本身无需这些可执行文件。

```bash
# 使用绝对路径指定输入和标准模板，从空的参考结果目录执行。
anatomy_directory="$ANAT"
standard_directory="$FSLDIR/data/standard"
schedule_directory="$FSLDIR/etc/flirtsch"
bet "$anatomy_directory/T1_iso" brain -s
flirt -in "$anatomy_directory/T1_brain_pre" -ref "$standard_directory/MNI152_T1_2mm_brain" \
  -interp trilinear -schedule "$schedule_directory/pairreg1.sch" -omat pairreg1.mat
flirt -in brain_skull -ref "$standard_directory/MNI152_T1_2mm_skull" \
  -init pairreg1.mat -interp trilinear -schedule "$schedule_directory/pairreg2.sch" -omat pairreg2.mat
convert_xfm -fixscaleskew pairreg2.mat pairreg1.mat -omat fixed.mat
flirt -in "$anatomy_directory/T1_brain_pre" -ref "$standard_directory/MNI152_T1_2mm_brain" \
  -init fixed.mat -interp trilinear -schedule "$schedule_directory/pairreg3.sch" -omat pairreg3.mat
# 区域积分参考
applywarp --rel --interp=trilinear --in="$standard_directory/MNI152_T1_2mm_strucseg_periph" \
  --ref="$anatomy_directory/T1" --warp="$anatomy_directory/MNI_to_T1_warp" --out=periph
fslmaths periph -thr 0.5 -bin periph
fslmaths "$standard_directory/MNI152_T1_2mm_strucseg" -thr 4.5 -bin vent_src
applywarp --rel --interp=nn --in=vent_src --ref="$anatomy_directory/T1" \
  --warp="$anatomy_directory/MNI_to_T1_warp" --out=vent
fslmaths "$anatomy_directory/T1_brain_pve_1" -mas periph pgm -odt float
fslmaths "$anatomy_directory/T1_brain_pve_0" -mas vent vcsf -odt float
# 各项取全图均值乘全图物理体积
for image in pgm vcsf "$anatomy_directory/T1_brain_pve_1" "$anatomy_directory/T1_brain_pve_2"; do
    fslstats "$image" -m -v
done
```

## 验证与修订

本次通用接口的 10 例实测共 110 对，平均绝对百分误差为 0.05038%，中位用时 8.52 秒，对照 116.04 秒。薄层颅骨平均 Dice 为 0.837，其中 5 例为 0.641–0.709。运行范围从已生成 FAST 的图像开始。

[标准集验证](../../validation/sienax/README.md) 说明配对方法、计时范围、已测误差和本地绘图方式。首轮网格在平滑重试时对浮点顺序敏感，随后固定了三角面、邻点和关键求和顺序。仍有部分样本的薄层颅骨边界不一致，建议同时检查缩放误差和空间重叠。

算法依据包括 [Smith 的脑提取方法](https://doi.org/10.1002/hbm.10062)、[脑体积归一化方法](https://doi.org/10.1006/nimg.2002.1040)、[FAST 的组织分类方法](https://doi.org/10.1109/42.906424)，以及 [BET2](https://git.fmrib.ox.ac.uk/fsl/bet2/-/blob/2111.4/bet2.cpp)、[meshclass](https://git.fmrib.ox.ac.uk/fsl/meshclass/-/blob/2111.0/mesh.cpp) 和 [FLIRT](https://git.fmrib.ox.ac.uk/fsl/flirt/-/tree/2111.2) 的公开实现。
