# FNIT_bedpostx

**2026-12-14 更新**　保留全部后验与采样次序，将互不依赖的合并样本按文件并发写出。最多三个线程，受 PyTorch 线程数和稠密体积内存限制。ds000114 第 1 人六份后验文件压缩均时从 4.218 秒降至 2.712 秒，四次写出逐字节一致。该项没有改变第二纤维的估计。[实测范围、用时与复验命令](../../validation/opt1628/dwi/README.md)

> 统一 Python 入口：[`FNIT_bedpostx`](../API_REFERENCE.md)，从 `fnit` 导入。下文配置、结果类型和细分算子保留高级兼容接口。

| 项目 | 内容 |
|---|---|
| 输入 | 单被试DWI/mask/bvals/bvecs目录 |
| 输出 | 每纤维方向、分数后验及均值图 |
| 对应原软件 | FSL BEDPOSTX/xfibres |
| Python / CLI | TorchBEDPOSTX / fnit-bedpostx |
| CPU / GPU | CPU/CUDA；float32、CUDA允许TF32 |

## 1. 功能简介

`TorchBEDPOSTX` 为每个diffusion体素估计最多三条交叉纤维的方向轴、体积分数及后验不确定性，输出可被概率追踪读取的BEDPOSTX目录。默认model2使用Gamma分布描述多shell扩散率，model1使用单扩散率。

算法采用 ball-and-stick 信号、Gaussian 残差、次要纤维 ARD 先验和 Metropolis 采样。FNIT 用 PyTorch 拟合、nibabel 读写，运行时不调用 FSL。CPU 和 CUDA 都使用 float32，CUDA 允许 TF32。

CUDA 在每个体素批次的第 1 跳执行原有逐算子计算。总跳数至少为 16 且设备支持[独立随机数生成器注册](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/csrc/cuda/Graph.cpp#L56)时，从第 2 跳起复用单跳 CUDA 图。每次回放消耗新的随机数，沿用原提案顺序。每 40 跳调整步长，按 `sample_every` 保留样本。不同批次只复用捕获流，图与状态独立。短于 16 跳或缺少注册接口时沿用逐算子计算。

## 2. Python 调用

```python
from fnit import FNIT_bedpostx

posterior_model = FNIT_bedpostx(
    device="cuda:0",  # 指定GPU设备
    threads=1,  # 辅助CPU计算线程数
    chunk_size=4096,  # 每批脑体素数；小于默认以减少工作区
    seed=8665904,  # 固定MCMC随机种子
)
posterior_result = posterior_model(
    subject_dir="/data/dwi/subject",  # 四个必需输入文件的目录
    output_dir="/data/results/subject.bedpostX",  # 方向后验输出目录
    overwrite=False,  # 已有非空目录时报错
)
posterior_sample_count = posterior_result.nsamples  # 每体素后验样本数
fitted_voxel_count = posterior_result.nvoxels  # 参与拟合体素数
```
### 输入数据格式

- DWI：单被试 NIfTI，shape 为 `[X,Y,Z,N]`，至少含 b0 和扩散方向；信号强度沿用输入单位。读入转 float32，不在此入口做运动、涡流或磁敏感校正。
- mask：NIfTI `[X,Y,Z]`，须与 DWI 的 affine、orientation、体素尺寸和原生 diffusion 空间一致。不自动配准或重排梯度；mask 外结果为零。
- bval：纯文本 N 个有限 b-value，单位 s/mm²，顺序与第四维一致。
- bvec：纯文本 `3×N` 或 `N×3`，每个非 b0方向对应同一 volume；已完成 EDDY 时用旋转后的 bvec。
- 路径接受字符串或 PathLike。示例使用用户自己的真实文件；多被试调度由调用方组织。
本入口从固定文件名读取：

```text
subject/
├── data.nii.gz                 # 校正DWI [X,Y,Z,N]
├── nodif_brain_mask.nii.gz      # 同shape/affine的3D脑mask
├── bvals                       # N个b-value
└── bvecs                       # 3×N或N×3方向
```

mask值>0才参与拟合；mask非空、masked DWI与梯度必须有限。至少一个b≤50的b0和六个b>50方向，程序单位化bvec。默认1250跳、每25跳保存，得到50个后验样本。

保存全部后验会占用主机内存和磁盘。`chunk_size` 只限制拟合批工作区，不限制所有输出数组驻留。首次执行含 CUDA 初始化开销，张量初始化时每组最多对 4096 个 3×3 矩阵进行特征分解。

**`TorchBEDPOSTX.__init__` 参数**

| 参数 | 必需 | 类型 | 默认值 | 含义 |
|---|---|---|---|---|
| `device` | 否 | `str/torch.device` | `'cpu'` | PyTorch 设备。使用 GPU 需指定 `cuda` 或 `cuda:0` 等可见设备。 |
| `threads` | 否 | `int或None` | `None` | 正整数 CPU 线程数；None 保留 PyTorch 设置。 |
| `nfibres` | 否 | `int` | `3` | 每体素最大纤维数，支持1–3。 |
| `model` | 否 | `int` | `2` | 1为单扩散率；2为 Gamma 多壳层扩散率。 |
| `burnin` | 否 | `int` | `1000` | 丢弃的 MCMC 预热跳数。 |
| `njumps` | 否 | `int` | `1250` | 预热后 MCMC 总跳数。 |
| `sample_every` | 否 | `int` | `25` | 保存后验的跳数间隔；样本数为 njumps//sample_every。 |
| `ard_weight` | 否 | `float` | `1.0` | 次要纤维的 ARD 稀疏先验权重。 |
| `chunk_size` | 否 | `int` | `16384` | 每批并行拟合的脑内体素数，必须为正整数。 |
| `seed` | 否 | `int` | `8665904` | 随机种子；固定并不保证不同软件随机轨迹相同。 |

**`TorchBEDPOSTX.__call__` 参数**

| 参数 | 必需 | 类型 | 默认值 | 含义 |
|---|---|---|---|---|
| `subject_dir` | 是 | `路径` | `—` | 一名被试的输入目录，文件结构见下文。 |
| `output_dir` | 否 | `路径` | `None` | 本次结果目录；路径按当前工作目录解析。 |
| `overwrite` | 否 | `bool` | `False` | 是否允许覆盖已有结果；默认已有结果时报错。 |

### 输出

```text
subject.bedpostX/
├── merged_th1samples.nii.gz
├── merged_ph1samples.nii.gz
├── merged_f1samples.nii.gz
├── mean_f1samples.nii.gz
├── dyads1.nii.gz
├── ...                         # 按nfibres重复上述文件
├── mean_dsamples.nii.gz
├── mean_d_stdsamples.nii.gz     # 仅model2
├── mean_S0samples.nii.gz
├── nodif_brain_mask.nii.gz
└── run.json
```

| 文件 | 格式、单位与含义 |
|---|---|
| merged_th/ph | `[X,Y,Z,Nsample]` float32；球坐标角，弧度。 |
| merged_f | `[X,Y,Z,Nsample]` float32；纤维分数，无量纲。 |
| mean_f | 3D float32；后验平均分数。 |
| dyads | `[X,Y,Z,3]` float32；后验平均方向轴，正负号等价。 |
| mean_d / mean_d_std | 3D float32；平均扩散率/标准差，mm²/s。 |
| mean_S0 | 3D float32；平均基线信号，输入强度单位。 |
| run.json | 参数、体素/样本计数和完整调用时间。 |

全部NIfTI保留输入DWI原生网格、affine和orientation；mask外为零。纤维按每体素后验平均分数降序重排。`BedpostXResult`返回目录、nvoxels、nsamples和elapsed_seconds；时间包含输入读取、采样、后处理和写出。

文件命名与FSL追踪后验接口相同，但随机数、初始化及归约顺序不同，不声明全部后验逐值相等。

## 3. 命令行调用

```bash
fnit-bedpostx --subject-dir /data/dwi/subject    --output-dir /data/results/subject.bedpostX --device cuda:0    --threads 1 --nfibres 3 --model 2 --burnin 1000 --njumps 1250    --sample-every 25 --ard-weight 1 --chunk-size 4096 --seed 8665904
```

统一入口 `fnit bedpostx`接受同一组参数。

| CLI | Python参数 | 含义 |
|---|---|---|
| `--subject-dir`、`--output-dir` | 调用参数同名下划线形式 | 输入及结果目录 |
| `--device`、`--threads` | 构造参数同名 | 设备和线程 |
| `--nfibres`、`--model` | 同名 | 最大纤维数和模型 |
| `--burnin`、`--njumps`、`--sample-every` | `burnin/njumps/sample_every` | MCMC设置 |
| `--ard-weight` | `ard_weight` | ARD权重 |
| `--chunk-size`、`--seed` | `chunk_size/seed` | 批大小与随机种子 |
| `--overwrite` | `overwrite=True` | 覆盖非空目录 |

CLI和Python的device均默认cpu；使用CUDA必须明确指定。批大小影响吞吐/显存，也可能通过随机样本组织影响MCMC结果。

## 4. 原软件调用

原软件在独立参考环境读取同一subject目录：

```bash
bedpostx /data/dwi/subject --nf=3 --model=2 --fudge=1    --bi=1000 --nj=1250 --se=25
bedpostx_gpu /data/dwi/subject -NJOBS 1 -n 3 -model 2 -w 1    -b 1000 -j 1250 -s 25
```

| FNIT | 原BEDPOSTX |
|---|---|
| nfibres / model / ard_weight | --nf / --model / --fudge；GPU为-n/-model/-w |
| burnin / njumps / sample_every | --bi/--nj/--se；GPU为-b/-j/-s |
| subject_dir | wrapper位置参数 |
| device、chunk_size、threads、output_dir | FNIT运行选项，wrapper调度语义不同 |

当前不覆盖FSL的全部模型和采样扩展，支持model1/2、Gaussian残差、最多三纤维。FSL的拆分、调度与合并成本必须与核心xfibres计时分开。

## 5. 最新精度和运行时间

### 2026-12-13 · 完整 SynthStrip 脑掩膜

用 [d1b40d2f](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/commit/d1b40d2f536af70671d20a2c20986d97f33d9a43) 的 FNIT 在 11 人、2,603,873 个体素上验证。主分析从每人平均 b0 提取完整脑掩膜，在相同网格、信号、梯度和掩膜上重新拟合两端。双壳输入经过 EDDY 校正，单壳沿用标准基准的原始信号。

| 完整脑掩膜 | 人数 | 掩膜体素合计 | FNIT 秒 | FSL CPU 秒 | 配对提速 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 双壳 52 帧，模型 2，三纤维默认长链 | 1 | 169,140 | 167.28 | 511.81 | 3.06× |
| 单壳 71 帧，模型 1，双纤维短链 | 10 | 2,434,733 | 22.18 | 67.05 | 2.80× |

FNIT 使用一张共享 H200，计入读取、建模和压缩写盘。FSL 使用 64 个单线程 xfibres 进程，计入分块拟合、回填和未压缩写盘。两端均不计上游 EDDY、脑掩膜准备、输入校验和评分。单壳耗时和精度取逐人中位数，速度比先逐人相除再取中位数。

| 阶段，秒 | 双壳单例 | 单壳 10 人中位数 |
| --- | ---: | ---: |
| FNIT 初始化 / 采样 / 读写与后处理 | 0.488 / 145.323 / 21.466 | 0.500 / 12.601 / 9.760 |
| FSL 读取与规划 / 分块拟合 / 合并写盘 | 1.431 / 494.713 / 15.664 | 2.013 / 56.134 / 9.075 |

FNIT 的 PyTorch 分配与保留峰值，双壳为 1.239 / 2.997 GB，单壳为 1.207 / 4.968 GB。

| 全脑指标 | 双壳单例 | 单壳 10 人 |
| --- | ---: | ---: |
| 第一纤维分数 r / MAE | 0.98666 / 0.00990926 | 0.95560 / 0.0314848 |
| 第二纤维分数 r / MAE | 0.85002 / 0.0126432 | 0.47951 / 0.030427 |
| 第三纤维分数 r / MAE | 0.34789 / 0.00198173 | 未拟合 |
| 总纤维分数 r / MAE | 0.97703 / 0.0159149 | 0.92891 / 0.0439529 |
| 扩散率 d 的 r / MAE | 0.92337 / 0.000103171 | 0.98220 / 6.54431e-05 |
| 扩散率标准差 d_std 的 r / MAE | 0.57553 / 0.000172773 | 未拟合 |
| 基线信号 S0 的 r / MAE | 0.99992 / 0.702721 | 0.99979 / 10.8936 |

| 方向轴 | 双壳共同体素 / 中位角 / P95 | 单壳共同体素合计 / 中位角 / P95 |
| --- | ---: | ---: |
| 第一纤维 | 84,262 / 1.58° / 21.51° | 1,348,465 / 6.12° / 42.65° |
| 第二纤维 | 17,227 / 3.26° / 73.06° | 95,815 / 15.28° / 84.21° |
| 第三纤维 | 163 / 15.33° / 68.37° | 未拟合 |

分数按全部掩膜体素评价。方向按同序号比较，取单位方向点积绝对值的反余弦，正负方向等价。上表只统计两端分数都 ≥0.10 的有效方向。单壳体素数按人求和，角度分别取逐人中位角和逐人第 95 百分位数的中位数。

以平均纤维分数总和大于 1.00001 为超界。FNIT 在两组均未出现此情况。FSL 双壳有 17 个超界体素，单壳合计 1,384 个。全部有限原值均进入主分析，未截断。仅在参考值未超界的体素上复算时，双壳 f2 相关系数由 0.850022 变为 0.850021，单壳中位数由 0.479511 变为 0.479621。

[逐人指标、分块复核、原版命令和一键复测](../../validation/bedpostx/whole_brain/README.md) · [原标准前景与双随机种子复核](../../validation/bedpostx/whole_brain/foreground.md)

![双壳三纤维全脑结果](../../validation/bedpostx/whole_brain/brain_dual.png)

### 2026-12-13 · 历史中央 8³ 体素复测

在每人 DWI 中央 8×8×8 个体素上比较两个 CUDA 实现和 FSL CPU 的 `xfibres`。单壳使用 ds000114 同一次访视的 71 帧，模型 1，双纤维。另用 ds003138 一人的 52 帧双壳数据，模型 2，三纤维，双方共用已校正信号及旋转后的梯度。[复现方法、原软件命令、输入及全部参数](../../validation/bedpostx/optimizations/20261213_h200/README.md)

**修复的运行问题。** 在本次 H200 环境，旧默认路径的 Inductor 编译因 Triton 元数据缺少 `cluster_dims` 而中断。旧版耗时采用同一份旧源码的逐算子 CUDA 路径，失败调用未计时。新版不依赖 `torch.compile`。同一输入、种子、分批和步数下，279/279 份 NIfTI 与旧版逐算子结果的 SHA-256 相同。此项核验不涵盖其他环境中旧版编译器融合的不同浮点轨迹。

| 协议 | 旧 FNIT 秒 | 新 FNIT 秒 | xfibres 秒 | 旧版 / 新版 | xfibres / 新版 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [单壳短链，10 人](../../validation/bedpostx/optimizations/20261213_h200/short.json) | 2.050 | 0.438 | 7.725 | 4.70× | 17.56× |
| [单壳长链，10 人](../../validation/bedpostx/optimizations/20261213_h200/long.json) | 11.184 | 4.506 | 56.475 | 2.48× | 12.52× |
| [双壳长链，1 人](../../validation/bedpostx/optimizations/20261213_h200/multishell.json) | 21.837 | 4.712 | 79.691 | 4.63× | 16.91× |

短链为 200 步预热加 200 步采样，每 10 步保存。长链为 1000 加 1250，每 25 步保存。时间包含数据读取、拟合、后处理和写盘，FNIT 计已启动进程中的完整 API 调用，含本次图捕获。原版包含独立程序启动，未计 BEDPOSTX 作业拆分、调度和合并。按人计算比值后取中位数。共享设备负载有波动，例如单壳长链的新版逐人用时为 2.326 至 4.588 秒。报告不能外推至全脑。

| 协议 | FNIT 张量初始化秒，旧 → 新 | FNIT 采样秒，旧 → 新 | 其余读写和后处理秒，旧 → 新 |
| --- | ---: | ---: | ---: |
| 单壳短链 | 0.0016 → 0.0016 | 2.004 → 0.393 | 0.047 → 0.044 |
| 单壳长链 | 0.0096 → 0.0095 | 11.104 → 4.427 | 0.070 → 0.068 |
| 双壳长链 | 0.0014 → 0.0019 | 21.749 → 4.617 | 0.087 → 0.093 |

原版没有可直接配对的内部阶段时钟。各阶段分别取中位数。新版在三组裁剪中的 PyTorch 分配峰值最高 0.207 GB，保留峰值最高 0.237 GB。

| 协议 | f1 相关 | f2 相关 | f2 平均绝对误差 | 原版两种子 f2 相关 / 平均绝对误差 | d 相关 | S0 相关 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 单壳短链 | 0.9430 | 0.3105 | 0.02168 | 0.2934 / 0.02234 | 0.9913 | 0.99981 |
| 单壳长链 | 0.9894 | 0.4329 | 0.00341 | 0.4160 / 0.00309 | 0.9981 | 0.99995 |
| 双壳长链 | 0.9885 | 0.7630 | 0.01525 | 0.7118 / 0.01690 | 0.9262 | 0.99984 |

表中比较所有 512 个体素。单壳长链 f2 的误差减小，但强度也明显降低。以第 6 人为例，f2 相关仅 0.0036，原版两个种子的相关也只有 0.0153。双壳第三纤维分数的相关为 0.7646，平均绝对误差为 0.00078。两端均没有 f3 ≥ 0.1 的体素，因此不能据此认定第三纤维方向可靠。

[方向核查](../../validation/bedpostx/optimizations/20261213_h200/directions.json)用主轴点积绝对值计算夹角。按同编号纤维比较，单壳长链 f2 的全 5120 体素夹角中位数为 60.74°，两端同时达到分数 0.1 的仅 24 个体素，夹角中位数 21.70°。该条件下原版两种子为 19 个体素、23.25°。双壳单例 f2 的共同支持体素为 50/512，夹角中位数 8.77°。不同筛选条件的样本量差异较大，不能单凭角度推断收敛。

![两种链长的第二纤维分数及逐例平均绝对误差](../../validation/bedpostx/optimizations/20261213_h200/f2.png)

左侧为第 1 人中央轴位切片，按同一颜色范围显示 f2。右侧为十人的逐例绝对误差，实线比较 FNIT 与首个 FSL 种子，虚线比较两个 FSL 种子。

### 第二纤维重复性 · 10 人单壳

对上述相同的 10 份 71 帧输入，FNIT 补跑与 FSL 对应的第二个种子。下表每格依次为 **体素间 Pearson r、MAE、双方 f2 同时 ≥ 0.1 的体素数**。先对每人全部 512 个体素计算相关和误差，再取 10 人中位数。计数合计分母为 5,120。各组 5,120 个体素上的 f2 都大于零，达到 0.1 的仅占一小部分。阈值只用于计数。

| 对照 | 短链 | 长链 |
|---|---:|---:|
| FNIT 与 FSL 首条链 | 0.3105 / 0.02168 / 72 | 0.4329 / 0.00341 / 24 |
| FSL 两条链 | 0.2934 / 0.02234 / 52 | 0.4160 / 0.00309 / 19 |
| FNIT 两条链 | 0.3881 / 0.02204 / 95 | 0.4225 / 0.00353 / 23 |
| FNIT 双链均值与 FSL 首条链 | 0.4067 / 0.02022 / 65 | 0.3662 / 0.00342 / 22 |
| FNIT 双链均值与 FSL 双链均值 | 0.5261 / 0.01766 / 78 | 0.5592 / 0.00286 / 28 |

两边各取两条链的逐体素均值后，长链有 8/10 人的相关上升、8/10 人的 MAE 降低。若保持 FSL 首条链不变，只平均 FNIT 两条链，长链相关中位数降到 0.3662。使用均值时应同时注明两端的链数。FNIT 拟合器和默认单链口径保持不变。

在共享 H200 上，短链两次 FNIT 调用累计耗时中位数 1.100 秒，同机 CPU xfibres 为 15.406 秒。长链分别为 6.923 和 112.928 秒。逐人配对时间比中位数分别为 13.78 倍和 16.30 倍。两次独立调用的计时相加，不含对已有结果图求均值的时间。[复现命令和分步计时](../../validation/bedpostx_precision_1213/README.md)列出了数据来源、链长和每人分数。

![单壳长链十人第二纤维分数重复性和第六人真实后验图](../../validation/bedpostx_precision_1213/repeatability.png)

图 A、B 为十人长链结果。图 C 为第 6 人第一条链和八条链均值图沿第三维的最大值投影。图 D 展示该例全部种子配对。第 6 人的 8 条 FSL 链各有 1–3 个体素达到 0.1，28 对相关的中位数仅 0.0098。两边八链均值相关为 0.9194，唯一共同达到 0.1 的体素贡献了其中的 0.7497。其余 511 个体素合计贡献 0.1697。该例的高相关主要由单个体素决定，无法据此认定裁剪区域内存在稳定的第二纤维方向。

### 历史对照 · H100

[2026-09-29 报告](../../validation/bedpostx/report.public.json)以 core.py SHA `a1b2f8fd…` 绑定。真实 DWI 同一例的 14 个弱纤维体素和 64 个交叉纤维富集体素，后者按 FSL 后验筛选，不能代表无偏全脑。参照 FSL 6.0.7.22，H100 共享 GPU，CPU 14 体素控制为 1 线程。本轮未重跑该历史数据集。

| 14体素完整进程 | 时间 |
|---|---:|
| FSL CPU | 10.99 s |
| FNIT CPU | 22.54 s |
| FNIT GPU优化前→后 | 39.32→18.89 s |
| FSL GPU xfibres核心 | 2.20 s，仅核心，非完整wrapper |

FNIT进程内14/64体素优化后调用为15.98/21.65 s，峰值allocated为0.27 GiB。FNIT完整进程含载入、CUDA/编译、采样和写盘；原GPU核心不含调度/合并，不能直接计算端到端比。float32、CUDA允许TF32，测试前后GPU非空闲。

| 真实精度 | 对FSL CPU结果 |
|---|---|
| 14体素f1 MAE / r / 主轴角中位数 | 0.01088 / 0.99918 / 0.66° |
| 64体素共同f≥0.1的f2/f3 r | 0.727 / 0.714；61/26体素 |
| 64体素f2/f3轴角中位数 | 5.39° / 7.97° |

14体素优化前后19张图逐值相同；64体素融合引起MCMC链分叉，已重新对FSL统计。此处仅为 9 月的局部测试，12 月的全脑结果见本节首表。

![64真实诊断体素的FSL/FNIT第二和第三纤维方向轴](figures/bedpostx_real_ukb_direction_axes.png)

图只显示共同分数支持的体素，报告保留筛选定义。合成示例仅用于功能回归，不计作科学benchmark。

## 6. 最近版本和 benchmark

| 日期 | commit/version | 变化 | benchmark |
|---|---|---|---|
| 2026-12-13 | 复核 `d1b40d2f` | 补齐 FNIT 独立重复，检查张量初始化差异 | 10 人双种子、两种链长，第 6 人扩展至 8 种子。不同初始化未稳定改善相关，保留原拟合器 |
| 2026-12-13 | d1b40d2f | 全脑对照和独立随机种子复测 | [10 人单壳与 1 人双壳](../../validation/bedpostx/whole_brain/README.md) |
| 2026-12-13 | core.py SHA-256 `f69fde97…` | 单跳 CUDA 图、独立随机流和分批张量特征分解 | 10 人单双链长、1 人双壳默认模型，279 份输出与逐算子 CUDA 完全一致 |
| 2026-09-29 | 6f379535 | 融合重复似然计算 | 14/64真实诊断体素精度和时间 |
| 2026-09-28 | 2ad53c5b | 刷新真实数据与来源审计 | 独立FSLCPU/GPU核心边界 |
| 2026-09-26 | 12555da | 加入BEDPOSTX与后验文件合同 | 最早发布验证；不是当前全脑验收 |

更早的debug、profiling和长表保留在[旧README归档](../../validation/bedpostx/readme_archive_20261005.md)。归档已修复相对链接；旧科学报告与原始产物不修改。

<a id="输入"></a>
<a id="python-单被试调用"></a>
<a id="命令行与原软件对应"></a>
<a id="输出与结构"></a>
<a id="与-fsl-的真实数据对照"></a>
<a id="合成回归示例"></a>
<a id="来源与限制"></a>
<a id="reference"></a>

## 7. 参考文献、原软件和资源

- 官方：[FSL BEDPOSTX](https://fsl.fmrib.ox.ac.uk/fsl/docs/diffusion/bedpostx.html)、[FDT代码](https://git.fmrib.ox.ac.uk/fsl/fdt)中的`xfibres`、`CUDA/xfibres_gpu`与wrapper。
- Behrens等，2007，[Probabilistic diffusion tractography with multiple fibre orientations](https://doi.org/10.1016/j.neuroimage.2006.09.018)；Jbabdi等，2012，[Model-based analysis of multishell diffusion MR data](https://doi.org/10.1002/mrm.24204)。
- FNIT：[core.py](../../src/fnit/bedpostx/core.py)、[验证索引](../../validation/bedpostx/README.md)。

### 外部资源

本功能不需要预训练权重、图谱或模板，也不自动下载真实输入数据。用户输入与参考软件的许可由各自来源决定。

| 资源 | 用途 | 官方来源 | 大小 | SHA-256 | 是否允许 FNIT 再分发 |
|---|---|---|---|---|---|
| 无额外模型资源 | — | — | 不适用 | 不适用 | 不适用 |
