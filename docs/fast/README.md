# FNIT_fslfast

> 统一 Python 入口：[`FNIT_fslfast`](../API_REFERENCE.md)，从 `fnit` 导入。下文配置、结果类型和细分算子保留高级兼容接口。

[返回首页](../../README.md) · [完整旧文档与更早证据](../../validation/fast/readme_archive_20261005.md)

| 项目 | 内容 |
|---|---|
| 输入 | 已脑提取单通道T1w，可选同网格mask |
| 输出 | CSF/GM/WM PVE、分类、bias与restore共8图 |
| 对应原软件 | FSL FAST4（T1三分类无先验） |
| Python / CLI | fnit.fast.TorchFAST；fnit fast |
| CPU / GPU | CPU（Numba）或CUDA（Torch/Triton）；读写用nibabel |

## 1. 功能简介

输入脑提取后的单帧 T1w，输出 CSF、GM、WM 三张部分体积图、三种分类图、乘性偏置场和校正图。计算使用 PyTorch；CUDA 的顺序扫描使用 Triton，CPU 的顺序扫描、随机流、卷积和 PVE 使用 Numba 编译内核。运行时不调用 FSL，不需要权重。

Python 和命令行都使用同一入口。CUDA 和 Triton 可用时，程序在脑内体素上按 FAST4 顺序更新。CPU 或缺少 Triton 的设备使用同步张量计算。底层函数 `segment_t1` 接收张量，在 CPU 和 GPU 上都保留同步更新。GEMS 预处理只取同步偏置校正图。fMRI 和 VBM 流程固定使用各自对照中验证过的原序扫描。

紧凑计算按原顺序生成随机数并建立 18 邻域。每轮先固定尚未访问的邻居，再并行传播已访问邻居的更新，直到逐值不变或到达依赖图的最大深度。混合标签和部分体积积分直接在前景上计算，偏置卷积和最终输出使用三维网格。在 CUDA 模式下，Numba 和系统数学库负责精度敏感的单精度指数和对数，小型强度直方图在 CPU 上更新。空间计算保留在 GPU。单个不超过 128 MiB 的未压缩 .nii 按顺序读取，八张输出按 NIfTI 的 x 方向连续存储并统一同步。

<a id="单被试-python-调用"></a>
<a id="输入输出合同"></a>
<a id="参数"></a>
<a id="既有官方精度-benchmark不同输入与环境"></a>
<a id="张量接口与代码结构"></a>

## 2. Python 调用

```python
from fnit import FNIT_fslfast

tissue_segmentation_model = FNIT_fslfast(
    device="cuda:0",  # 第一张可见 CUDA GPU；也可用 "cpu"
    threads=1,  # PyTorch CPU 线程数
)
tissue_segmentation_result = tissue_segmentation_model(
    image="T1_brain.nii.gz",  # 脑提取后的单帧 T1w：路径或 nibabel 影像
    mask=None,  # 可选同网格脑掩膜；省略时使用 image > 0
)
tissue_segmentation_result.pve_csf.save(path="T1_brain_pve_0.nii.gz")  # CSF 部分体积，0–1
tissue_segmentation_result.pve_gm.save(path="T1_brain_pve_1.nii.gz")  # GM 部分体积，0–1
tissue_segmentation_result.pve_wm.save(path="T1_brain_pve_2.nii.gz")  # WM 部分体积，0–1
tissue_segmentation_result.hard_segmentation.save(path="T1_brain_seg.nii.gz")  # HMRF 最大后验分类
tissue_segmentation_result.pve_segmentation.save(path="T1_brain_pveseg.nii.gz")  # 最大 PVE 分类
tissue_segmentation_result.mixel_type.save(path="T1_brain_mixeltype.nii.gz")  # 纯组织/两组织混合类型
tissue_segmentation_result.bias_field.save(path="T1_brain_bias.nii.gz")  # acquired image 的乘性偏置场
tissue_segmentation_result.restored.save(path="T1_brain_restore.nii.gz")  # 脑内 image / bias_field
```

### 输入数据格式

- `image`：脑提取后的单通道T1w，路径或nibabel SpatialImage，3D `(X,Y,Z)`或只有一帧的4D。有限值、有效affine与header pixdim；保持原生空间和方向。强度无固定物理单位。
- `mask`：同shape、同affine的3D非空掩膜，正值视为脑内；与image>0取交集，None使用image>0。未去颅骨图应先用[SynthStrip](../synthstrip/README.md)。
- 内部按FSL存储手性处理X轴方向；写出后仍与输入网格相同，不需用户手动翻转。CPU原序使用Numba，首次编译与缓存状态影响时间。

### 算法构造

| 参数 | 必需 | 类型 | 默认值 | 含义 |
|---|---|---|---|---|
| `device` | 否 | `str` | `'cpu'` | 计算设备，cpu 或 cuda:N；编号遵循 CUDA_VISIBLE_DEVICES |
| `threads` | 否 | `int 或 None` | `None` | PyTorch CPU 线程预算；None 保留当前值，CLI 默认另见下节 |
| `init_iterations` | 否 | `int` | `15` | 初始 GMM 更新次数；实际初始总数另含 fixed_iterations |
| `bias_iterations` | 否 | `int` | `4` | 组织分割与 bias 联合更新次数 |
| `fixed_iterations` | 否 | `int` | `4` | 固定 bias 后的组织更新次数 |
| `bias_fwhm_mm` | 否 | `float` | `20.0` | bias 平滑尺度，mm；0 关闭 bias 更新 |
| `init_mrf` | 否 | `float` | `0.02` | bias 阶段和首轮固定阶段的组织空间权重 |
| `mrf` | 否 | `float` | `0.1` | 后续固定阶段的组织空间权重 |
| `mixel_mrf` | 否 | `float` | `0.3` | 纯组织/混合类型空间权重 |
| `pve_steps` | 否 | `int` | `100` | 最终 PVE 比例网格步数；默认100 |
| `mean_field_iterations` | 否 | `int` | `5` | 每个 HMRF 外循环扫描遍数；原版默认5 |
| `pve_chunk_size` | 否 | `int` | `8` | tensor 和显式 fsl CUDA 的候选分块大小。紧凑 CUDA 内核及 CPU 原序路径忽略此项 |

### 单次调用

| 参数 | 必需 | 类型 | 默认值 | 含义 |
|---|---|---|---|---|
| `image` | 是 | `str 或 Path 或 nibabel SpatialImage` | `—` | 输入影像，格式、维数与预处理约束见输入数据格式 |
| `mask` | 否 | `str 或 Path 或 nibabel SpatialImage 或 None` | `None` | 可选同网格脑掩膜，与正输入取交集；None 使用 image>0 |

### 输出

```text
results/
├── T1_brain_pve_0.nii.gz / _pve_1.nii.gz / _pve_2.nii.gz
├── T1_brain_seg.nii.gz / _pveseg.nii.gz / _mixeltype.nii.gz
└── T1_brain_bias.nii.gz / _restore.nii.gz
```

八张`FASTResult`影像均为nibabel兼容、输入原生网格，shape/affine与输入同；Python需逐图save，CLI按前缀自动写默认6图，-b/-B另写bias/restore。

| 返回字段 | 定义 |
|---|---|
| pve_csf / pve_gm / pve_wm | float32；脑内CSF/GM/WM比例，0–1；三者和1，脑外0 |
| hard_segmentation / pve_segmentation | int32；背景0，1CSF、2GM、3WM |
| mixel_type | int32；0/1/2纯CSF/GM/WM，3/4/5为CSF-GM/CSF-WM/GM-WM，脑外0 |
| bias_field | float32乘性bias，脑外1，无量纲 |
| restored | float32，脑内input/bias，脑外0；单位同输入 |
| tissue_means / tissue_variances | 校正线性强度的三组织均值/方差；Python内存返回 |

<a id="单被试命令行"></a>

## 3. 命令行调用

```bash
fnit fast -i T1_brain.nii.gz -o results/T1_brain \
  --device cuda:0 --threads 1 -b -B
```

### fnit fast

| CLI 参数 | Python 参数 / 输出 | 含义 |
|---|---|---|
| `-i` / `--image` | `image` | 输入影像，格式、维数与预处理约束见输入数据格式 |
| `-o` / `--output-prefix` | `影像保存前缀` | 输出文件名前缀 |
| `--mask` | `mask` | 可选同网格脑掩膜，与正输入取交集；None 使用 image>0 |
| `--device` | `device` | 计算设备，cpu 或 cuda:N；编号遵循 CUDA_VISIBLE_DEVICES |
| `--threads` | `threads` | PyTorch CPU 线程预算；None 保留当前值，CLI 默认另见下节 |
| `-W` / `--init-iterations` | `init_iterations` | 初始 GMM 更新次数；实际初始总数另含 fixed_iterations |
| `-I` / `--bias-iterations` | `bias_iterations` | 组织分割与 bias 联合更新次数 |
| `-O` / `--fixed-iterations` | `fixed_iterations` | 固定 bias 后的组织更新次数 |
| `-l` / `--bias-fwhm-mm` | `bias_fwhm_mm` | bias 平滑尺度，mm；0 关闭 bias 更新 |
| `-f` / `--init-mrf` | `init_mrf` | bias 阶段和首轮固定阶段的组织空间权重 |
| `-H` / `--mrf` | `mrf` | 后续固定阶段的组织空间权重 |
| `-R` / `--mixel-mrf` | `mixel_mrf` | 纯组织/混合类型空间权重 |
| `--pve-steps` | `pve_steps` | 最终 PVE 比例网格步数；默认100 |
| `-N` / `--no-bias` | `bias_fwhm_mm=0` | 关闭偏置校正 |
| `-b` / `--save-bias` | `bias_field.save` | 保存乘性bias图 |
| `-B` / `--save-restored` | `restored.save` | 保存校正图 |
| `--overwrite` | `overwrite` | 已有任何同名结果时是否覆盖 |

Python 的 threads 默认为 None，CLI 为 1。

## 4. 原软件调用

以下命令用于独立原软件参考环境；FNIT生产入口不执行它。

```bash
fast -t 1 -n 3 -I 4 -W 15 -O 4 -f 0.02 -l 20 -H 0.1 -R 0.3 \
  -b -B -o reference/T1_brain T1_brain.nii.gz
```

| FNIT参数 / 产物 | 原软件参数 / 产物 |
|---|---|
| init_iterations / bias_iterations / fixed_iterations | -W / -I / -O |
| bias_fwhm_mm / init_mrf / mrf / mixel_mrf | -l / -f / -H / -R |
| bias_fwhm_mm=0 | -N |
| pve_steps / mean_field_iterations | 原内部iterationspve / 原固定5 |
| image / output-prefix / bias/restore保存 | 最后位置输入 / -o / -b / -B |

固定T1三组织、无先验。T2/PD、多通道、其他类别数、先验、手工均值和nopve未覆盖。tensor 的同步更新和 FAST4 的原位更新存在差异。

<a id="本轮修复"></a>
<a id="2026-10-04-最新-cpu-精度修复与-gpu-回归"></a>

## 5. 最新精度和运行时间

### 2026-12-13 统一影像入口复测

[最新逐人结果](../../validation/fast_precision_1213/one.json)使用 ds000114 的 10 份脱颅 T1、同机 FSL FAST4 原版输出及计时。每人先运行一次再计时一次，写出 8 张未压缩 NIfTI，两次输出摘要相同。全部 80 张图与原版的体素值相同。以第二次计时计算，4 线程 H200 调用中位 0.1418 秒，保存中位 0.1561 秒，端到端中位 0.2958 秒。原软件 CPU 中位 130.7468 秒，逐人比中位 445.12×。首次调用的端到端中位 0.2883 秒，机器共享且复用已有编译缓存。首次和第二次计时的区别不能用来估计独占条件下的速度变化。

### 2026-12-13 · 修正 FAST 初始化与偏置场

[标准队列](../../validation/standard/README.md)的 10 人均使用各自固定的脱颅 T1w。旧版为 [d1b40d2f](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/commit/d1b40d2f536af70671d20a2c20986d97f33d9a43)。独立 FSL FAST4 2111.3 与 FNIT 各写 8 张未压缩 NIfTI。全体 11,789,610 个正值体素及脑外区域一起核查，**80/80 张图的体素值与 FSL 相同**。这项结论限于本组软件、机器和输入，未比较不同软件的文件头字节。

| 相对 FSL 的指标，10 人中位数 | d1b40d2f | 新版 |
|---|---:|---:|
| 混合标签 Dice，标准非零类 | 0.999959 | 1 |
| 混合标签 Dice，脑内含纯 CSF | 0.999960 | 1 |
| 最大部分体积分类 Dice | 0.999989 | 1 |
| HMRF 硬分类 Dice | 0.999977 | 1 |
| 脑内 CSF / GM / WM 比例 MAE | 8.05 / 13.18 / 7.05 × 10⁻⁶ | 0 / 0 / 0 |
| 脑内偏置场 MAE | 4.45 × 10⁻⁶ | 0 |
| 脑内校正图 MAE，原强度单位 | 0.002097 | 0 |

在第 6 人的初始组织估计中，旧版把能量转为双精度求指数再转回 float32。FSL 在此处使用单精度的 `expf`。初始概率末位的差异通过重复更新均值、方差和偏置场放大。新版按不同的实际对数强度计数，不合并相近值。只在空间更新前复用同强度体素的计算。校正图和部分体积估计中需要单精度指数、对数的步骤也使用系统数学库对应的标量函数。

| 端到端和分步时间，H200 | [旧版独立运行](../../validation/fast_invwarp_20261213/fast-new.json) | [新版独立运行](../../validation/fast_precision_1213/results.json) |
|---|---:|---:|
| FNIT 调用，含读取、计算与回传 | 0.5533 s | 0.1634 s |
| FNIT 保存八张图 | 0.1979 s | 0.1985 s |
| FNIT 含写盘总时间 | 0.7517 s | 0.3719 s |
| FSL 完整进程 | 130.7468 s | 130.7468 s |
| FSL / FNIT | 175.81× | 338.36× |
| PyTorch 峰值分配 | 1.031 GB | 0.998 GB |

共享 H200 的负载随时间变化。另做[同卡交替测试](../../validation/fast_precision_1213/alternate.json)，旧版与新版分别为 0.4847 和 0.4310 秒，逐人提速中位数为 1.036×，7/10 人更快。新版在首个进程的第一人耗时 3.287 秒，包含编译和缓存开销。两轮均包含 CUDA 同步与保存，不含 FNIT 的 Python 进程启动和导入。FSL 沿用同机独立命令每人一次的回执，包含启动和写盘，没有拆分内部时间。独立运行在每人首次调用后再测 3 次，交替测试再测 2 次。每人先汇总后续重复，再对人或逐人比值取中位数。

![第6人的偏置场和校正图，左右误差列使用相同色标](../../validation/fast_precision_1213/fast.png)

第 6 人同一轴位。右列脑内黑色表示误差为零。完整逐例结果、诊断命令和计时边界见[复测说明](../../validation/fast_precision_1213/README.md)。

<a id="最近版本记录"></a>

## 6. 最近版本和 benchmark

| 日期 | commit / version | 变化 | benchmark |
|---|---|---|---|
| 2026-12-15 | 邻域计算 | 删除未调用的邻域索引函数，保留现有 CPU 和 CUDA 的有序更新。 | [邻域顺序单元测试](../../tests/fast/test_fsl_scan.py) |
| 2026-12-13 | 初始化与校正精度 | 对齐单精度标量运算、精确强度计数及合并回传 | [80 张图逐体素相同](../../validation/fast_precision_1213/README.md) |
| 2026-12-13 | 紧凑顺序 CUDA | 自动选择有序更新、融合积分和连续写盘 | [10 人配对复测](../../validation/fast_invwarp_20261213/README.md) |
| 2026-10-08 | 原序 CPU | 统一测试 | [历史基准](../BENCHMARK_INDEX.md) |
| 2026-10-04 | cpu_math_source_v2 | 系统libm标量数学、延迟CPU编译器导入 | [默认单次 105.840 s，全部 8 图同参考](../../validation/smri_cpu/fast_fixes_20261004/README.md) |
| 2026-10-04 | cpu_math_source_v1 | 修复指数/对数末位引起PVE选点变化 | 默认/非默认完整CLI与官方八图同 |
| 2026-10-04 | f1cbdab1 | CPU原序Numba内核 | [历史CPU记录](../../validation/smri_cpu_20261004/task04/README.md) |
| 较早版本 | FAST报告源码SHA | GPU原位波前、存储手性与随机流 | [历史固定脑对照](../../validation/fast/report.public.json) |

每条记录保留真实冻结源码、输入与时间边界；逐例、debug/profiling和更早脑图见[完整归档](../../validation/fast/readme_archive_20261005.md)。

<a id="原实现与文献"></a>

## 7. 参考文献、原软件和资源

- [FAST 官方说明](https://fsl.fmrib.ox.ac.uk/fsl/docs/structural/fast.html)；[FAST4 官方代码库](https://git.fmrib.ox.ac.uk/fsl/fast4)。
- Zhang, Brady & Smith, *Segmentation of brain MR images through a hidden Markov random field model and the expectation-maximization algorithm*, IEEE TMI (2001), [doi:10.1109/42.906424](https://doi.org/10.1109/42.906424)。
- 改写及已有上游参考受 [FSL 6.0 非商业许可](../../licenses/FSL-6.0.txt)约束；源码不会在运行时编译或调用原 FAST。

无模型权重、外部图谱或模板要求。标准脑图由用户提供，算法不联网。Numba/Triton等已在主页Conda环境；原代码及本移植适用[FSL 6.0许可](../../licenses/FSL-6.0.txt)。
