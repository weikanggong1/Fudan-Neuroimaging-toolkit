# 修正非线性配准末端的 RAS 位移换算

## 1. 功能与修复原因

FNIRT 将模板网格上的每个点映射到个体图像，再将两端的世界坐标相减。原实现的 FP32 矩阵乘法在部分 CUDA 环境会使用 TF32，绝对坐标邻近 200 个体素时可能丢失约 0.06 个体素的小数。两端坐标相减后，误差会留在 RAS 位移场中，并影响后续按该场重采样的图像。

本次只改最后的坐标换算。在已采用的 NVRTC 模块中，CUDA 内核把每个点的两个仿射变换和减法合在一次调用里，逐项双精度计算后才把位移写成 float32。CPU 与缺少兼容 CUDA 编译环境的设备使用双精度 PyTorch 运算。保留全局 TF32 策略、原估场、默认三线性信号插值和可选样条插值。

`pull_transform` 和据此计算的 `full_pull_jacobian` 会更新。样条系数、`jout` 的非线性 Jacobian、估场器的体素取样和 `iout` 不经过这一步。旧版 RAS 场的重采样结果不能自动获益，需重新生成位移并重采样。

## 2. Python 接口与坐标

~~~python
from fnit import FNIT_fnirt
from fnit.fnirt import T1FNIRTConfig
import nibabel as nb

# 使用已核验的输入、模板、配准掩膜与初始仿射
result = FNIT_fnirt(
    input="data/T1.nii.gz",            # 三维个体图像
    reference="data/template.nii.gz",  # 三维目标网格
    affine="data/initial.mat",         # 输入到模板的 FSL scaled-mm 仿射
    refmask="data/fit_mask.nii.gz",    # 模板网格的二值估场掩膜
    config=T1FNIRTConfig(image_interpolation="spline"),
    cout="products/coef.nii.gz",       # 输出样条系数
    device="cuda:0",
)
nb.save(result.pull_transform, "products/pull_ras.nii.gz")
nb.save(result.full_pull_jacobian, "products/full_jac.nii.gz")
~~~

新实现不增加配准参数。[上一级文档](../README.md) 说明预设、输出和可选参数。RAS 拉回场的形状是模板的 X×Y×Z×3，向量单位是 mm。完整 Jacobian 是模板上的三维无量纲图，含仿射作用。它与 `jout` 的解析非线性 Jacobian 含义不同。

设模板体素中心为 `i`，对应输入体素坐标为 `j`，二者的体素至 RAS 仿射为 `A_ref` 和 `A_src`。记录的相对位移为

~~~text
pull_RAS(i) = A_src(j) − A_ref(i)
~~~

如已有相对 FSL scaled-mm 场 `d`，可由 `j = inverse(S_src)(S_ref(i) + d(i))` 核查，其中 `S` 按图像头体素尺寸构造。对方向矩阵行列式为正的图像，需先用 `nx − 1 − x` 反转存储的 x 索引。不能直接将 FSL 分量加到 RAS 坐标。实际实现内部已经把影像转到放射学顺序，调用时不需要用户手动翻转。

## 3. 命令行和测试

~~~bash
python -m fnit.fnirt --in=data/T1.nii.gz --ref=data/template.nii.gz \
  --aff=data/initial.mat --refmask=data/fit_mask.nii.gz \
  --config=t1 --interp=spline --device=cuda:0 --cout=products/coef.nii.gz
~~~

坐标换算是 FNIRT 的内部步骤，不增加独立命令行开关。保存 RAS 场使用上方 Python 返回值。

~~~bash
FNIT_TEST_T1=data/T1.nii.gz FNIT_TEST_WARP=products/relative_field.nii.gz \
  python tests/test_fnirt_pull_ras.py -v
python validation/fnirt/image_spline/coordinates/benchmark.py \
  --manifest replay.tsv --out replay_results --repetitions 12
~~~

测试读取真实 T1 和对应的相对 FSL scaled-mm 稠密场。未提供路径时跳过影像检查。实测 CPU 和 CUDA 均通过。

`--manifest` 为制表符分隔表，一行一例，文件路径相对于表所在目录或使用绝对路径。脚本按本次试验限定模板为 LAS 轴向 1 mm。各列如下。

| 列名 | 输入 |
|---|---|
| `source` | 三维个体 T1 |
| `reference` | 三维模板 |
| `mask` | 模板网格的二值评测掩膜 |
| `coefficients` | FNIT 已保存的三次样条系数 |
| `dense` | 由同一系数生成的 FNIT 相对 FSL scaled-mm 稠密场 |
| `saved_pull` | 修复前的 FNIT RAS 拉回场，用于核对回放与历史输出 |
| `fsl_warp` | 独立 FSL 相对位移场，末轴为三个分量 |
| `fsl_moved` | FSL 最终样条重采样的三维灰度图 |

`--out` 为独立验证目录。每例结果写入 `cases.json`，汇总为 `summary.json`。`--repetitions` 指每组调用次数，默认 12。固定同一份系数、源体素和模板，按 ABBA、BAAB 顺序穿插计时。每组前后同步目标 CUDA 设备，每例取四组各自平均耗时的中位数。候选图像生成后才读取原软件对照。

## 4. 原软件对照

配套原软件命令见[样条选项与 FSL 参照](../README.md)。本次使用相同输入的 `fnirt --interp=spline --fout=warp` 和 `applywarp --rel --interp=spline` 独立结果。FSL 本身使用 scaled-mm，没有直接导出该 RAS 拉回场的同名参数。比较前按上式用双精度转换其坐标。

## 5. 十人配对结果

OpenNeuro ds000114 v1.0.2 十人，冻结同一轮 FNIT 样条估场输出。每人固定 1,827,243 个 MNI152 脑内体素。每例计算后等权平均。独立检查的双精度参照使用相同的源体素坐标直接变换。重新加载的系数经过 float32 存储，旧算法回放相对旧版落盘 RAS 场的平均距离为 0.0000131 mm。

| 指标 | 修复前 | 修复后 | 改善人数 |
|---|---:|---:|---:|
| 与双精度坐标参照的平均距离，mm | 0.0541725 | 0.00000099 | 10/10 |
| 与同一份 FNIT 稠密场的平均距离，mm | 0.0541727 | 0.00001053 | 10/10 |
| 与 FSL 位移场的平均距离，mm | 0.073788 | 0.039939 | 10/10 |
| 与 FSL 位移场的第 95 百分位距离，mm | 0.156591 | 0.125772 | 10/10 |
| 重采样 T1 对 FSL 的灰度相关 r | 0.999335 | 0.999597 | 10/10 |
| 重采样 T1 对 FSL 的平均绝对误差 | 4.04335 | 2.03250 | 10/10 |
| 重采样 T1 对 FSL 的均方根误差 | 7.35963 | 5.48891 | 10/10 |
| RAS 场脑内出现非正 Jacobian 的人数 | 5/10 | 0/10 | 5/10 |
| RAS 场全网格出现非正 Jacobian 的人数 | 6/10 | 0/10 | 6/10 |

两版都对交付的 RAS 场做双精度有限差分，包含仿射。旧版脑内合计 14 个非正点，全网格合计 39 个。修复后两处均为零，十人全网格最小行列式为 0.01758。由同一系数导出的 FSL 格式稠密场没有改动。本次仅重放最后的 RAS 换算和后续 T1 重采样，未重新估场。

复测后可在本地绘图。运行 `python plot.py results`，其中 `results` 是含 cases.json 的验证输出目录。图形保存在 results/paired.png。

图中的蓝灰细线是每个配对，绿色为十人均值。第一和第四列使用对数轴。原始量纲见[汇总记录](summary.json)，[绘图脚本](plot.py) 直接读取本地配对结果。

| 计时范围 | 修复前 | 修复后 |
|---|---:|---:|
| 已加载坐标的 RAS 换算，毫秒/例 | 8.640 | 0.180 |
| 接续的样条重采样，秒/例 | 0.980 | 0.922 |

设备为 NVIDIA H100 PCIe，PyTorch 2.5.1，保留 TF32。验证进程峰值分配 1.71 GB。换算计时包含构建小矩阵、设备操作和结果张量分配，排除首次编译、系数展开和磁盘读写。合并内核减少了整幅网格临时张量和主机向设备传递小矩阵时的等待。该步骤十人均加快。接续重采样在共享 GPU 下各执行一次，交换先后顺序，仅 5/10 例更快。该单步计时无法用来推断重新估场或完整预处理的加速比例。

## 6. 更新记录

2026-12-17 的样条插值新增了估场选项，原有世界坐标输出沿用 FP32 矩阵乘法。本次独立修复 RAS 输出精度，既有默认插值、CLI 参数和样条优化器保持不变。原样条配对中的位移距离取自 FSL 格式稠密场。原样条文档中的灰度指标使用修复前的 RAS 场，最新灰度对照以上表为准。

## 7. 参考资料

[FNIT 变换约定](../../../../docs/fnirt/README.md)、[FNIRT 2203.0](https://git.fmrib.ox.ac.uk/fsl/fnirt/-/tree/27f514a182b5972094e30d8ea79f4fad89cbf03d)、[Andersson 等的非线性配准技术报告](https://www.fmrib.ox.ac.uk/datasets/techrep/tr07ja2/tr07ja2.pdf) 和 [OpenNeuro ds000114 v1.0.2](https://openneuro.org/datasets/ds000114/versions/1.0.2)。影像、模板与原软件按原作者授权获取。
