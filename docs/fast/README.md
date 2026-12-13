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

独立影像接口和 CLI 默认使用 `execution="auto"`。CUDA 加 Triton 环境在脑内体素上保留 FAST4 的顺序更新。CPU 或缺少 Triton 时使用同步张量计算。显式 `tensor` 保留原来的同步更新，`fsl` 保留原有的顺序参考实现。低层 `FASTConfig()` 仍默认 `tensor`。fMRI volume、FAST VBM 和 GEMS 的既有计算模式保持不变。

紧凑计算按原顺序生成随机数并建立 18 邻域。每轮先固定尚未访问的邻居，再并行传播已访问邻居的更新，直到逐值不变或到达依赖图的最大深度。混合标签和部分体积积分直接在前景上计算，偏置卷积和最终输出使用三维网格。输出按 NIfTI 的 x 方向连续存储，以减少 CPU 重排。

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
    execution="auto",  # CUDA 和 Triton 可用时按 FAST4 顺序更新组织后验与混合标签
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
| `execution` | 否 | `str` | `'auto'` | CUDA 与 Triton 同时可用时用紧凑顺序计算，否则用 tensor。fsl 为原顺序参考实现 |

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
  --execution auto --device cuda:0 --threads 1 -b -B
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
| `--execution` | `execution` | auto 自动选择紧凑顺序计算或 tensor。可显式指定 tensor 或 fsl |
| `-N` / `--no-bias` | `bias_fwhm_mm=0` | 关闭偏置校正 |
| `-b` / `--save-bias` | `bias_field.save` | 保存乘性bias图 |
| `-B` / `--save-restored` | `restored.save` | 保存校正图 |
| `--overwrite` | `overwrite` | 已有任何同名结果时是否覆盖 |

Python 的 threads 默认为 None，CLI 为 1。两端的 execution 均默认 auto。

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

固定T1三组织、无先验。T2/PD、多通道、其他类别数、先验、手工均值和nopve未覆盖。tensor 的同步更新和 FAST4 的原位更新存在差异。CPU 需要顺序计算时选 `execution="fsl"`。

<a id="本轮修复"></a>
<a id="2026-10-04-最新-cpu-精度修复与-gpu-回归"></a>

## 5. 最新精度和运行时间

### 2026-12-13 · H200 与独立 FSL FAST4

[标准队列](../../validation/standard/README.md)的 10 名参与者均使用各自固定的脱颅 T1w，比较旧版 `760d6eea` 的默认 tensor 和新版 auto。两版各写 8 张未压缩 NIfTI。每人先运行一次，再取 3 次重复计时的中位数，最后在 10 人间取中位数。比值先按人计算。读入、计算、GPU 同步、回传和保存均计时，FNIT 不含 Python 进程启动及导入。原软件以独立 CPU 命令计一次，含进程启动和保存。

| 端到端与分步骤 | [旧版](../../validation/fast_invwarp_20261213/fast-old.json) | [新版](../../validation/fast_invwarp_20261213/fast-new.json) |
|---|---:|---:|
| FNIT API，含读取与回传 | 1.0820 s | 0.5533 s |
| FNIT 保存八图 | 0.6357 s | 0.1979 s |
| FNIT 含写盘总时间 | 1.7034 s | 0.7517 s |
| FSL 完整进程 | 130.7468 s | 130.7468 s |
| FSL 时间 / FNIT 时间 | 75.35× | 175.81× |
| PyTorch 峰值分配量 | 2.113 GB | 1.031 GB |

同一进程内首位参与者的第一次调用含写盘分别为 2.040 s 和 1.670 s。首次调用会受内核编译、缓存和共享 GPU 负载影响。各分段单独汇总，无需相加。原软件没有可比的内部阶段计时。[分批运行、同卡交替和逐例结果](../../validation/fast_invwarp_20261213/README.md)保留了不同负载下的完整数据。

| 相对 FSL 的指标，10 人中位数 | 旧版 | 新版 |
|---|---:|---:|
| HMRF 硬分类 Dice | 0.999944 | 0.999977 |
| 最大部分体积分类 Dice | 0.986430 | 0.999989 |
| 混合组织标签 Dice，标准非零类 | 0.847194 | 0.999959 |
| 混合组织标签 Dice，脑内含纯 CSF | 0.865335 | 0.999960 |
| 脑内 CSF 部分体积 MAE | 0.011248 | 0.00000805 |
| 脑内 GM 部分体积 MAE | 0.018299 | 0.00001318 |
| 脑内 WM 部分体积 MAE | 0.006666 | 0.00000705 |
| 脑内乘性偏置场 MAE | 0.00000230 | 0.00000445 |
| 脑内校正图 MAE，原强度单位 | 0.000988 | 0.002097 |

10 人共有 11,789,610 个正值体素。与 FSL 不同的混合标签从 756,652 个减至 493 个，最大部分体积分类差异从 160,094 个减至 195 个，硬分类差异从 669 个减至 293 个。仍有局部体素的组织比例差达到 1。偏置场和校正图各有 6 人的 MAE 上升。末次指数运算的双精度试验未消除偏差，保留了原有估计和校正公式。这里衡量软件一致性，未使用人工分割标签。

![第6人灰质部分体积图、混合组织差异及10人脑内六类Dice](../../validation/fast_invwarp_20261213/fast-compare.png)

第 6 人在该轴位上的混合标签差异从 1,141 个降到 0 个，全脑仍有 61 个。右下角按人连线，含纯 CSF。图片来自[同一组真实输出](../../validation/fast_invwarp_20261213/REPRODUCE.md)。

<a id="最近版本记录"></a>

## 6. 最近版本和 benchmark

| 日期 | commit / version | 变化 | benchmark |
|---|---|---|---|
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
