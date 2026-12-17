# FIRST 皮层下结构分割

`fnit.first` 从已去颅骨、校正过偏场的 T1 加权脑图拟合 15 个皮层下结构。输出包括 T1 原空间标签图、每个结构的三角网格、体素数、体积和拟合质控。计算使用 FNIT 原生 CUDA 配准、形状拟合和组织分类，无须运行 Oxford 的可执行程序。

## 1. 工作流程

```mermaid
flowchart TD
    A[1 mm T1 脑图] --> B[全脑仿射配准]
    B --> C[皮层下模板加权配准]
    C --> D[将形状和强度模型映射到原空间]
    D --> E[沿表面法向采样并优化形状系数]
    E --> F[三角网格体素化和六邻域填充]
    F --> G[九个结构做局部 FAST 边界修正]
    F --> H[六个结构保留模型边界]
    G --> I[消解重叠并恢复输入方向]
    H --> I
    I --> J[分区图、网格和体积表]
```

## 2. 环境与模型

使用项目 Conda 环境中的 PyTorch、Triton、NumPy 和 nibabel。脚本使用进程可见的第一张 CUDA 卡，允许 TF32。形状协方差分解和易抵消的条件精度投影使用 FP64。调用会把 PyTorch CPU 线程数调整为 2，并把当前进程在第一张卡上的 PyTorch 显存分配上限设为 4.75 GB，驱动及运行库另占显存。与其他任务共用 Python 进程时，建议改用独立命令行进程。

需自行取得允许使用的 Oxford FIRST 模型和标准模板。参见 [Oxford 的安装说明](https://fsl.fmrib.ox.ac.uk/fsl/docs/install/index.html) 和 [许可条款](https://fsl.fmrib.ox.ac.uk/fsl/docs/license.html)。包内仅包含[大小及 SHA-256 清单](../../src/fnit/first/_resources.py)，没有模型、模板或原软件代码。支持的模型包版本为 `fsl-data_first_models_336_bin 2006.0-0`。运行前请确保资源树如下。

```text
资源根目录/
  first/models_336_bin/
    BrStem_bin.bmv
    L_Accu_bin.bmv 和 R_Accu_bin.bmv
    05mm/                 左右 Pall、Puta、Thal 的 *_05mm.bmv
    intref_thal/          左右 Amyg、Caud、Hipp 的 *.bmv
  standard/
    MNI152_T1_1mm_brain.nii.gz
    MNI152_T1_1mm_subbr_mask.nii.gz
```

每次载入时校验相应档案。文件不匹配会终止处理。清单是 Python 模块，随 `fnit.first` 包一同安装。

## 3. Python 调用

```python
from pathlib import Path
import os
from fnit.first import FNIT_first

# 使用已预处理的三维 T1w 脑图和独立输出目录。
brain_image = Path(os.environ["T1_BRAIN"])
output_directory = Path(os.environ["FIRST_OUTPUT"])
resource_directory = Path(os.environ["FIRST_DATA"])
volumes = FNIT_first(
    brain_image,
    output_directory,
    resources=resource_directory,
    reuse_registration=False,
)
print(volumes["10"]["volume_mm3"])  # 左丘脑体积，mm³
```

`run_first` 与 `FNIT_first` 是同一函数。返回字典以解剖标签号的字符串为键。每条记录含 `label`、`structure`、`voxels`、`volume_mm3`。体积为重叠消解后的体素数乘以三个体素尺寸的乘积。

| Python 参数 | 命令行参数 | 说明 |
|---|---|---|
| `input_path` | `--input` | 单个三维 NIfTI 文件，支持 .nii 和 .nii.gz，体素须为 1 mm 等方，空间单位为毫米 |
| `output_dir` | `--out` | 独立结果目录，建议每次新建。重跑可覆盖同名结果 |
| `resources` | `--resources` | 只读资源根目录，包含 first 和 standard。Python 需用关键字传入 |
| `reuse_registration` | `--reuse-registration` | 默认关闭。开启时核对输入、配准代码、FLIRT 代码和资源清单摘要，匹配时复用同一结果目录内的 FNIT 配准记录 |

## 4. 命令行和输出

```bash
# T1_BRAIN 是三维去颅骨 T1w 文件，FIRST_DATA 指向包含 first 和 standard 的目录。
python -m fnit.first --input "$T1_BRAIN" --resources "$FIRST_DATA" --out "$FIRST_OUTPUT"
```

| 文件 | 内容 |
|---|---|
| `T1_first_all_fast_firstseg.nii.gz` | T1 原网格的三维 int16 标签图。背景为 0，15 个标签互斥 |
| `T1_first-<结构>_first.vtk` | 各结构的 ASCII VTK 网格，坐标采用 FIRST 的 FLIRT scaled-mm 约定。不能直接解读为扫描仪 RAS 坐标 |
| `volumes.csv`、`volumes.json` | 标签号、结构简称、体素数和体积。CSV 按整数标签排序 |
| `T1_brain_to_std_sub.mat` | 从输入脑图到标准空间的 4×4 仿射矩阵，单位为 FLIRT scaled mm |
| `first_registration.json` | 配准两阶段矩阵、计时、峰值显存和输入校验信息 |
| `first_qc.json` | 各结构目标值、迭代次数、系数、内外体素数、耗时及显存。系数在变换后的形状基上定义，不能直接当作原版 bvars 文件 |

结构简称前缀 `L_` 和 `R_` 表示左右侧。脑干只输出一个整体标签。

| 结构 | 左、右标签 | 拟合模式数 | 边界 |
|---|---|---:|---|
| Thal，丘脑 | 10、49 | 40 | 保留 |
| Caud，尾状核 | 11、50 | 30 | FAST |
| Puta，壳核 | 12、51 | 40 | 保留 |
| Pall，苍白球 | 13、52 | 40 | 保留 |
| Hipp，海马 | 17、53 | 30 | FAST |
| Amyg，杏仁核 | 18、54 | 50 | FAST |
| Accu，伏隔核 | 26、58 | 50 | FAST |
| BrStem，脑干 | 16 | 40 | FAST |

## 5. 算法与原版对应

- [配准](../../src/fnit/first/registration.py) 先在全脑估计十二自由度变换，再用皮层下模板加权并关闭角度搜索。第二个矩阵左乘第一个矩阵。
- [形状和强度拟合](../../src/fnit/first/model.py) 将模型变换至原空间，用 336×336 的 Gram 矩阵求解变换后的协方差特征空间。沿网格法向在 −3 至 +3 mm 内每 0.5 mm 取一点，对 13 个采样点进行三线性插值。每轮并行评估各模式的双侧扰动和线搜索候选，最多 40 轮。杏仁核、尾状核和海马使用同侧丘脑的十模式拟合结果作为强度参照。
- [边界处理](../../src/fnit/first/pipeline.py) 在需要局部 FAST 修正的结构周围各扩两体素，保留符合目标组织类别的边界。冲突时先比较是否为内部体素，再比较局部强度在区域内部的分位。任一解剖标签为空时程序报错。
- 数值差异可能来自仿射优化、协方差特征基、浮点归约、体素化和局部组织分类。用于定量分析前应结合轮廓图检查小结构和异常体积。

在独立且已获许可的 Oxford 环境中，可按以下方式产生参考分割。使用完全相同的三维输入，将参考图与 FNIT 输出分别存放。

```bash
# 仅用于独立对照。REFERENCE_PREFIX 为原版输出前缀，使用 -b 表示输入已去颅骨。
run_first_all -i "$T1_BRAIN" -b -o "$REFERENCE_PREFIX"
```

## 6. 验证与版本

十例通用入口实测的 150 个区域宏平均 Dice 为 0.98282，平均体积绝对百分误差为 1.585%，单例平均用时 12.66 秒，对照 378.91 秒。最弱的右杏仁核 Dice 仅 0.77859。模型采用固定邻接面顺序累加法向量，以避免平行写入同一顶点造成重复运行差异。详见下方验证页。

[同输入验证脚本和复核说明](../../validation/first/README.md) 提供逐例、逐结构比较，支持在本地生成轮廓叠加图。使用已存在的原程序标签图，无须由验证脚本调用原程序。

通用版沿用开发版的形状拟合、网格处理、边界和重叠算法，将输入改为单张脑图，输出改为独立解剖体积表，资源清单随 Python 包安装。历史同输入验证及其计时限制见验证说明。该验证衡量实现间一致性，没有使用手工分割真值。

## 7. 参考文献与实现

- [Patenaude 等，2011，NeuroImage，皮层下形状和强度模型](https://pubmed.ncbi.nlm.nih.gov/21352927/) 和 [Oxford FIRST 使用说明](https://fsl.fmrib.ox.ac.uk/fsl/docs/structural/first.html)。
- [FIRST 2203.1 的结构配置](https://git.fmrib.ox.ac.uk/fsl/first/-/blob/2203.1/run_first_all)、[仿射配准](https://git.fmrib.ox.ac.uk/fsl/first/-/blob/2203.1/first_flirt)、[拟合目标](https://git.fmrib.ox.ac.uk/fsl/first/-/blob/2203.1/first.cc) 和 [shapeModel 2111.1](https://git.fmrib.ox.ac.uk/fsl/shapeModel/-/blob/e035b0f2adf37f1f77503a38f23b5037427faf22/shapeModel.cc)。
- [原版边界校正](https://git.fmrib.ox.ac.uk/fsl/first/-/blob/2203.1/first_boundary_corr) 和 [重叠区消解](https://git.fmrib.ox.ac.uk/fsl/first/-/blob/2203.1/first_mult_bcorr.cc)。
