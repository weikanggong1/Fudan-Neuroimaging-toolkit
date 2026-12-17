# FNIRT 的三次样条图像插值

## 1. 功能

输入图像在每次优化迭代中都要重新取样。这里增加 `image_interpolation="spline"`，对信号值和三个空间导数使用同一套三次 B 样条。原有三线性分支仍是默认设置。两种模式都用三次 B 样条表示位移场，掩膜仍做三线性取样。单独改变最终图像的重采样方法无法改变拟合出的位移。

每级平滑后计算一次图像系数。系数预滤波复用 FNIT 的递推实现，并用中心镜像延拓处理边界。采样时，域内查询所需的越界系数按半体素反射，域外查询置零。CUDA 路径复用已有内核，计算三次权重、显式空间导数并双精度累加。CPU 路径分块计算。图像和坐标使用 float32，GPU 保留 TF32 设置，不用半精度。无需新增运行依赖。

## 2. Python 调用

~~~python
from pathlib import Path
from fnit import FNIT_fnirt
from fnit.fnirt import T1FNIRTConfig

data_directory = Path("data")
output_directory = Path("products")
output_directory.mkdir(parents=True, exist_ok=True)
settings = T1FNIRTConfig(image_interpolation="spline")  # 保留 T1 六级参数
result = FNIT_fnirt(
    input=data_directory / "T1.nii.gz",                 # 个体三维全头 T1
    reference=data_directory / "template.nii.gz",      # 三维全头 T1 模板
    affine=data_directory / "initial.mat",             # 输入至模板的 FLIRT 仿射
    refmask=data_directory / "fit_mask.nii.gz",        # 模板上的二值拟合掩膜
    config=settings,                                   # 输入信号采用三次样条
    cout=output_directory / "coef.nii.gz",              # 形变系数
    iout=output_directory / "moved.nii.gz",             # 在模板上取样的个体信号
    jout=output_directory / "jac.nii.gz",               # 非线性 Jacobian
    device="cuda:0",                                  # 可见 CUDA 设备号
    execution="optimized",                            # 沿用优化求解器
    overwrite=False,                                  # 保护已有输出
)
print(result.qc["image_interpolation"])
~~~

- `input`、`reference` 接受三维 NIfTI 路径或 nibabel 图像。空间头须有效，强度须有限。个体和模板可有不同体素大小。
- `affine` 可为文本路径或 4×4 矩阵。方向为输入至模板的 FSL scaled-mm，省略时为单位矩阵。低层 `TorchFNIRT` 的世界坐标初值另见[原接口说明](../../../docs/fnirt/README.md)。
- `refmask` 是参考空间二值图。T1 预设需要显式传入它。估场掩膜、最终脑提取掩膜和评测掩膜可分别指定。1 mm 指模板及输出网格间距，示例的控制点间距约 10 mm。
- `config` 接受 FNIRT 配置对象。新增参数 `image_interpolation` 仅允许 `linear` 或 `spline`，前者为默认。未识别的名称会抛出 `ValueError`。其他调度与既有预设一致。完整配对试验只覆盖 T1 配置。
- `cout` 写出含仿射信息的三次样条系数。若未指定，则根据输入名选取默认文件名。`iout` 和 `jout` 为可选输出，均与模板同网格，分别是采样后的灰度图和不含仿射的非线性 Jacobian 行列式。
- `device` 用 `cpu` 或可见 CUDA 设备名。`execution` 可取默认 `optimized` 或密集参考路径 `reference`。`overwrite=True` 才允许替换已有输出。
- 返回对象还含 `pull_transform`、`nonlinear_jacobian` 和 `qc`。世界坐标拉回场与 FSL 的 scaled-mm 稠密位移需按坐标系分别解释。比较位移差时两侧必须使用同一坐标系和相对/绝对约定。

## 3. 命令行

~~~bash
python -m fnit.fnirt --in=data/T1.nii.gz --ref=data/template.nii.gz \
  --aff=data/initial.mat --refmask=data/fit_mask.nii.gz \
  --config=t1 --interp=spline --device=cuda:0 \
  --cout=products/coef.nii.gz --iout=products/moved.nii.gz --jout=products/jac.nii.gz
~~~

`--interp` 的语义与 Python 参数一致。不指定时仍使用 `linear`。两套插值应写入不同目录。

## 4. 原软件对照

在独立验证目录运行 FSL。下方给出等效参数的原软件命令，`$configuration` 表示与六级 T1 调度一致的配置文件。模板和拟合掩膜由命令行显式指定。

~~~bash
fnirt --config="$configuration" --in="$source" --ref="$template" \
  --aff="$initial_affine" --refmask="$fit_mask" --interp=spline \
  --cout=coef --fout=warp --jout=jac
applywarp --in="$source" --ref="$template" --rel --warp=warp --interp=spline --out=moved
~~~

实测时三条分支都从同一份原始工作图用各自形变执行最终三次样条重采样。两条 FNIT 分支均用 FNIT 自己的世界坐标重采样器，FSL 使用 `applywarp`。这样可以单独比较估场时改变图像插值的作用。FNIT 生产计算不调用这些外部程序，也不读取它们生成的配准结果。

## 5. 真实 T1 的十例配对结果

在 [OpenNeuro ds000114 v1.0.2](https://openneuro.org/datasets/ds000114/versions/1.0.2) 的十人同一次访视中，固定每人的 1 mm 全头 T1 和初始仿射，比较 FSL 6.0.7.4 样条估场与 FNIT 两种输入信号插值。三者都使用 1 mm MNI152 参考网格、相同的扩张拟合掩膜和六级 T1 调度。下采样依次为 4、4、2、2、1、1，迭代上限为 5、5、5、5、5、10，位移控制点间距 10 mm。测试前核对每人输入图像和仿射的 SHA-256。

**十人的位移、图像和 Jacobian 误差均减小。** 在固定模板脑掩膜的 1,827,243 个体素内，先独立统计每一人，再对十人等权平均。灰度使用原工作图数值，相关系数为 Pearson r。端点距离是两个 FSL scaled-mm 相对位移向量之差的欧氏长度。Jacobian 仅含非线性变换。P95 先按人计算。

| 相对 FSL 样条结果 | FNIT 三线性 | FNIT 样条 | 改善人数 |
|---|---:|---:|---:|
| 位移端点距离均值（mm） | 0.17446 | 0.03994 | 10/10 |
| 位移端点距离 P95（mm） | 0.41566 | 0.12577 | 10/10 |
| 灰度 r | 0.996500 | 0.999335 | 10/10 |
| 灰度 MAE | 8.960 | 4.043 | 10/10 |
| 灰度 RMSE | 17.163 | 7.360 | 10/10 |
| Jacobian r | 0.993961 | 0.999566 | 10/10 |
| Jacobian MAE | 0.017446 | 0.003748 | 10/10 |
| Jacobian RMSE | 0.028546 | 0.007627 | 10/10 |

### 时间和资源

在同一台主机上使用 Intel Xeon Gold 6430 和 NVIDIA H100 PCIe。FSL 十例并行，每例一个 CPU 线程。FNIT 各模式在同一 GPU 上依次逐例运行，主机端 PyTorch 线程上限为 2，允许 TF32。表中为各阶段每例墙钟秒数，保留首次编译和共享负载影响。

| 每例用时（秒） | FSL 样条 | FNIT 三线性 | FNIT 样条 |
|---|---:|---:|---:|
| 拟合、输出系数、Jacobian 和稠密场，均值 | 1772.40 | 25.17 | 29.52 |
| 最终样条重采样及掩膜，均值 | 23.10 | 2.95 | 3.02 |
| 两项合计，均值 | 1795.51 | 28.12 | 32.54 |
| 两项合计，中位数 | 1518.60 | 28.88 | 32.60 |

FNIT 样条估场和写出系数、Jacobian 及拉回场平均 25.60 秒，另用 3.92 秒转换并保存 FSL 稠密场。三线性分支相应为 21.18 和 3.99 秒。FSL 在同一 `fnirt` 调用中写出稠密场。PyTorch 峰值分配在三线性和样条分支分别为 9.15、9.26 GB。

本表累加从冻结初值到标准空间图像的相应步骤。FNIT 按已加载的 Python 接口计时，含输出写盘，实际运行还在拟合与最终重采样之间执行了独立的反演，该反演单独计时并从表中排除。FSL 按独立命令计时。两侧均不含图像准备、初始仿射估计、求逆或后续脑组织分析。上述测量不能代表整套结构像预处理耗时。

[精度统计](summary.json) 和[各阶段计时](timing.json) 给出未经四舍五入的十人汇总。对照只覆盖该配置，原软件与 FNIT 的求解序列、局部拓扑保护和停止条件仍可能有差异。本轮估场后的 scaled-mm 稠密场在 1 mm 模板脑内未见非正 Jacobian。另查修复前的 RAS 位移场时，脑内 5/10 例、全网格 6/10 例出现非正值。固定系数、修复坐标换算后两者均为 0/10。最新的灰度与位移指标见 [RAS 坐标复测](coordinates/README.md)。

### 图示

用下方的 [plot.py](plot.py) 在数据所在机器生成十例 1 mm 网格的位移误差和 Jacobian 绝对误差图。

从左到右为三线性估场和样条估场的位移误差、三线性估场和样条估场的 Jacobian 绝对误差。三个轴位层分别位于 MNI 的 z = 4、24、44 mm。每个点先计算该人与 FSL 的差值，再取十人均值。

### 复查误差与采样器

[compare.py](compare.py) 从制表符分隔的清单计算配对统计。[plot.py](plot.py) 仅输出组平均误差图。每行是一个访视，九列标题如下。路径可以相对于清单所在目录给出。图像是最终重采样灰度，Jacobian 只含非线性项，位移是 FSL scaled-mm 相对位移，末轴依次为三个分量。三组数据必须对应同一基准图像、仿射初值、模板和最终重采样设置。

~~~text
reference_image	reference_jacobian	reference_warp	linear_image	linear_jacobian	linear_warp	spline_image	spline_jacobian	spline_warp
~~~

~~~bash
validation_directory=validation/fnirt/image_spline
python "$validation_directory/compare.py" --manifest pairs.tsv --mask score_mask.nii.gz --out check
python "$validation_directory/plot.py" --manifest pairs.tsv --mask score_mask.nii.gz --out check/errors.png
FNIT_TEST_T1=data/T1.nii.gz python tests/test_fnirt_image_interpolation.py -v
~~~

`--mask` 指定共同评测区域。绘图程序要求 1 mm LAS 轴向的 MNI 掩膜。比较程序的 `--out` 是输出目录，其中写入 `summary.json`。绘图程序的 `--out` 是图片路径。图中两列位移误差共用色标，另两列 Jacobian 绝对误差共用色标。颜色上界按每对图的第 99.5 百分位设置。汇总统计保留所有脑内点。

测试使用 `FNIT_TEST_T1` 指定的真实三维 T1，三个轴的长度均须至少为 32。未设置时只测 API 与参数，没有可用 CUDA 时跳过对应的图像测试。实测 4 项均通过，覆盖默认参数兼容、错误选项拒绝、CPU 和 CUDA 真实 T1 图像值及梯度。另在真实形变场的 58,944 个非整数脑内坐标上做独立数值核查，使用 SciPy 三次样条及步长 0.0001 体素的中心差分。CPU 与 CUDA 的信号 MAE 都是 9.03 × 10⁻⁶，梯度 MAE 为 1.19 × 10⁻⁶。该核查验证采样器，不能代替上面的原软件配准对照。

## 6. 版本记录

- 2026-12-17，增加可选强度样条和命令行参数。使用既有 CUDA 数值内核，不更改默认三线性分支的运算。保留预设、顶层 Python 函数和原有输出结构，质控记录增加 `image_interpolation`。
- 同次基线来自 fecf69c1，优化阶段只支持三线性信号插值。上述配对采用相同的六级 T1 参数和相同最终重采样方法。该比较没有覆盖其他预设的临床或研究适用性。

## 7. 参考资料

- [FNIRT 的配置和坐标约定](../../../docs/fnirt/README.md)，[FNIRT 2203.0](https://git.fmrib.ox.ac.uk/fsl/fnirt/-/tree/27f514a182b5972094e30d8ea79f4fad89cbf03d)，[NEWIMAGE 2203.11](https://git.fmrib.ox.ac.uk/fsl/newimage/-/tree/19e3ddd10138d8ea1394fd522fb0770435c61ddd) 和 [MISCMATHS](https://git.fmrib.ox.ac.uk/fsl/miscmaths)。
- [Andersson、Jenkinson 与 Smith，非线性配准技术报告 TR07JA2，2007](https://www.fmrib.ox.ac.uk/datasets/techrep/tr07ja2/tr07ja2.pdf)。
- [OpenNeuro ds000114 v1.0.2](https://openneuro.org/datasets/ds000114/versions/1.0.2) 和[标准集核查说明](../../standard/README.md)。模板、掩膜和影像由使用者从原作者处获取，遵循其授权条件。相关模块沿用[项目中的 FSL 6.0 许可说明](../../../licenses/FSL-6.0.txt)。
