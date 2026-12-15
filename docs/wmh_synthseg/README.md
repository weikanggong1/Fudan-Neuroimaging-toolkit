# FNIT_WMHSynthSeg

> 统一 Python 入口：[`FNIT_WMHSynthSeg`](../API_REFERENCE.md)，从 `fnit` 导入。下文配置、结果类型和细分算子保留高级兼容接口。

[返回首页](../../README.md) · [完整旧文档与更早证据](../../validation/wmh_synthseg/readme_archive_20261005.md)

| 项目 | 内容 |
|---|---|
| 输入 | 单幅3D T1w或FLAIR |
| 输出 | 脑结构/WMH标签、可选WMH概率和软体积 |
| 对应原软件 | FreeSurfer mri_WMHsynthseg |
| Python / CLI | fnit.WMHSynthSeg；fnit wmh-synthseg |
| CPU / GPU | CPU 或 CUDA。CUDA 全视野推理固定分块 |

## 1. 功能简介

WMH-SynthSeg 同时分割脑结构和白质高信号（WMH，FreeSurfer 标签 **77**），支持 T1w、FLAIR 等对比度。**FreeSurfer 原版已使用 PyTorch**。本包基于已验证的源码与官方 `WMH-SynthSeg_v10_231110.pth`，提供独立安装、单被试 Python 和单被试命令行调用；推理不调用 FreeSurfer 程序。

输入按 RAS 方向重排并重采样至 1 mm。默认 `crop=False` 保留完整视野，CUDA 推理按组归一化并分块执行末级卷积。`crop=True` 会先定位再裁剪，可能移除视野边缘。输出使用处理后的网格，形状可能与输入不同。

<a id="原版源码流程与输出几何"></a>

## 2. Python 调用

```python
from fnit import FNIT_WMHSynthSeg

wmh_segmentation_model = FNIT_WMHSynthSeg(
    weights=None,  # 权重：按 FNIT 配置顺序查找官方 checkpoint
    device="cuda:0",  # 设备：第一张可见 CUDA GPU
    threads=4,  # CPU 线程数
    full_view_blocks=True,  # 旧脚本可保留此参数，省略时行为相同
    cudnn_tf32=False,  # 本次与原版对齐，使用 FP32 卷积。默认 True 允许 TF32
)
wmh_segmentation_result = wmh_segmentation_model(
    image="case_FLAIR.nii.gz",  # 输入：单幅 3D FLAIR/T1w
    crop=False,  # 保留完整视野
    save_lesion_probabilities=True,  # 输出：同时返回标签 77 的概率图
)
wmh_segmentation_result.segmentation.save(path="case_seg.nii.gz")  # 输出路径：脑结构与 WMH 硬分割
wmh_segmentation_result.lesion_probability.save(path="case_seg.lesion_probs.nii.gz")  # 输出路径：WMH 概率图
print(wmh_segmentation_result.volumes_mm3)
```

### 输入数据格式

- `image`：单幅3D `(X,Y,Z)` `.nii`、`.nii.gz`、`.mgz`路径或nibabel SpatialImage；T1w、FLAIR等对比度，强度无固定单位。4D均值/时间序列不在接口内。
- 有效affine、体素间距和orientation；无需先生成脑mask。内部按最大值归一化、RAS重排和1mm等方重采样。
- `crop=True`正式CNN视野不超过192×224×192，输出affine记录裁剪后物理坐标；不能把处理后概率图直接叠加原数组。

### 模型构造

| 参数 | 必需 | 类型 | 默认值 | 含义 |
|---|---|---|---|---|
| `weights` | 否 | `str 或 Path 或 None` | `None` | 官方 checkpoint 文件或目录；省略时按显式配置、FNIT_WEIGHTS 和缓存查找 |
| `device` | 否 | `str` | `'cpu'` | 计算设备，cpu 或 cuda:N；编号遵循 CUDA_VISIBLE_DEVICES |
| `full_view_blocks` | 否 | `bool` | `True` | 兼容参数，仅接受 `True`。传入 `False` 时构造函数在加载权重前报错。CUDA 全视野推理的每组统计覆盖全部空间，CPU 和裁剪流程保持原有调度。 |
| `cudnn_tf32` | 否 | `bool 或 None` | `True` | True 允许 TF32，False 使用 FP32 卷积，None 继承当前 cuDNN 设置。执行后恢复。不同精度策略应串行调用。 |
| `threads` | 否 | `int 或 None` | `None` | PyTorch CPU 线程预算；None 保留当前值，CLI 默认另见下节 |

### 单次调用

| 参数 | 必需 | 类型 | 默认值 | 含义 |
|---|---|---|---|---|
| `image` | 是 | `str 或 Path 或 nibabel SpatialImage` | `—` | 输入影像，格式、维数与预处理约束见输入数据格式 |
| `crop` | 否 | `bool` | `False` | 两遍定位并限制正式推理视野，默认关闭 |
| `save_lesion_probabilities` | 否 | `bool` | `False` | 另返回/保存 WMH 标签77的后验概率图 |

### 输出

```text
case_seg.nii.gz              # float32存储的33类整数标签
case_seg.lesion_probs.nii.gz # 请求时WMH后验，float32
case_volumes.csv             # CLI可选软体积表，mm³
```

返回`WMHResult`：`segmentation`与可选`lesion_probability`为nibabel兼容3D图，shape/affine为RAS/1mm处理网格，qform/sform code0/2，新的输出header不继承扫描XML扩展。标签77为WMH，其他编号是官方33类FreeSurfer编码；概率值0–1。

### 返回字段与保存行为

| 字段 | 类型 / 网格 | 含义 |
|---|---|---|
| `segmentation` | 3D float32影像，值为整数编码 | 33类硬标签；77为WMH |
| `lesion_probability` | 同shape/affine的float32影像或None | 标签77的后验概率，范围0–1；按参数请求 |
| `volumes_mm3` | `dict[int,float]` | 33个标签的后验求和，处理网格为1mm，单位mm³ |

以下仅从已经返回的对象读取结果，不增加MRI计算：

```python
import numpy as np

segmentation_image = wmh_segmentation_result.segmentation  # 已返回的处理网格影像
segmentation_data = np.asanyarray(segmentation_image.dataobj)  # 3D float32存储标签
wmh_mask = segmentation_data == 77  # 同shape的布尔WMH掩膜
wmh_soft_volume_mm3 = wmh_segmentation_result.volumes_mm3[77]  # 后验积分软体积
wmh_hard_volume_mm3 = float(wmh_mask.sum())  # 1mm网格上的硬标签体积，mm³
print(segmentation_image.affine, wmh_soft_volume_mm3, wmh_hard_volume_mm3)
```

软硬体积分别来自概率和赢家标签，不要求逐值相等。若需要在原T1网格使用mask，应根据两幅影像affine以最近邻重采样标签；概率图使用连续插值并保留概率含义。

`volumes_mm3`含背景0在内的软体积字典；非背景和为Intracranial-volume，不能用硬体素计数替代。Python只返回内存对象，需显式save；CSV由CLI生成。与原版一致，CSV第一列名Input-file但内容为输出分割路径。

<a id="本包单例-python-与命令行"></a>

## 3. 命令行调用

```bash
fnit wmh-synthseg --i case_FLAIR.nii.gz --o case_seg.nii.gz \
  --device cuda:0 --threads 4 --full-view-blocks --no-cudnn-tf32 --save_lesion_probabilities --csv_vols case_volumes.csv
```

### fnit wmh-synthseg

| CLI 参数 | Python 参数 / 输出 | 含义 |
|---|---|---|
| `--i` / `-i` | `image` | 输入影像路径 |
| `--o` / `-o` | `segmentation.save` | 脑结构/WMH硬标签影像保存路径 |
| `--csv_vols` / `--csv-vols` | `CLI CSV写出` | 写出软体积 CSV，mm³ |
| `--device` | `device` | 计算设备，cpu 或 cuda:N；编号遵循 CUDA_VISIBLE_DEVICES |
| `--threads` | `threads` | PyTorch CPU 线程预算；None 保留当前值，CLI 默认另见下节 |
| `--full-view-blocks` | `full_view_blocks` | 兼容旧命令，可省略。已移除关闭分块的选项。 |
| `--no-cudnn-tf32` | `cudnn_tf32=False` | 关闭卷积 TF32 |
| `--crop` | `crop` | 两遍定位并限制正式推理视野，默认关闭 |
| `--save_lesion_probabilities` / `--save-lesion-probabilities` | `save_lesion_probabilities` | 另返回/保存 WMH 标签77的后验概率图 |
| `--weights` | `weights` | 官方 checkpoint 文件或目录；省略时按显式配置、FNIT_WEIGHTS 和缓存查找 |

CLI与Python默认差异：Python threads=None，CLI为1；两者 crop 默认 False，本例通过全视野分块控制显存。

## 4. 原软件调用

以下命令用于独立原软件参考环境；FNIT生产入口不执行它。

```bash
mri_WMHsynthseg --i case_FLAIR.nii.gz --o reference/case_seg.nii.gz \
  --device cuda --threads 4 --save_lesion_probabilities --csv_vols reference/case_volumes.csv
```

| FNIT参数 / 产物 | 原软件参数 / 产物 |
|---|---|
| image / segmentation.save | --i / --o |
| crop / save_lesion_probabilities | 同名开关 |
| volumes_mm3 | --csv_vols |
| device / threads | --device / --threads |
| weights | 官方固定WMH-SynthSeg_v10_231110.pth |

正式硬标签对照仅保存分割，去掉上述两端的概率图和 CSV 选项。对应原版单文件3D路径；原版目录批量与4D均值分支不作为本接口覆盖。推理沿用官方PyTorch模型，未用33类SynthSeg2.0的H5替代WMH checkpoint。

<a id="2026-10-04生命周期修复与完整-gpu-裁剪回归"></a>
<a id="2026-10-04-cpu-对照"></a>
<a id="2026-09-27-历史验证"></a>
<a id="原版与当前实现示意图"></a>

## 5. 最新精度和运行时间

### 2026-12-14 全视野双向推理

在 [OpenNeuro ds000114 v1.0.2](https://openneuro.org/datasets/ds000114/versions/1.0.2) 十人的 ses-test T1w 上，同卡逐人交替运行[前版](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/tree/a896bbeb4c1af5ab80112ed558a058c1f37eaf7c)和本版。每人每版使用新进程。奇数例先跑本版，偶数例先跑前版。固定单张 H200、四线程、FP32 卷积、完整视野、两次前向和相同权重。每例均对照同机已验收的 [FreeSurfer 8.2.0 GPU 分割](../../validation/fsgpu_1213/README.md)。官方运行用时来自 12 月 13 日的归档，未在本轮重测。

**同轮 API 加速比中位数 1.952×，10/10 人用时缩短。** 133,038,080 个体素的硬标签均与官方一致，全部 10 人非零标签宏 Dice 和 WMH 标签 77 Dice 都为 1。两版 FNIT 的 33 类软体积逐项相同。官方归档只含硬标签。得分衡量软件之间的一致性，未使用人工病灶金标准。

| 计时范围 | 同轮前版中位秒 | 同轮本版中位秒 | 逐人前版 / 本版中位数 |
|---|---:|---:|---:|
| API 至保存 | 16.413 | 8.358 | 1.952× |
| 进程启动至退出 | 18.893 | 10.903 | 1.728× |
| 模型构造和加载 | 0.723 | 0.664 | 1.100× |
| 读图、重采样、双向推理及后处理 | 15.511 | 7.514 | 2.062× |
| 写出分割 | 0.194 | 0.193 | 1.008× |

每次 API 计时包含模型构造、推理和写盘，分段边界同步 CUDA，完整进程另含 Python 启动、模块导入和退出。各行中位数分别计算。共享节点存在其他负载，前版历史 API 时间为 7.651 秒，本轮同一前版为 16.413 秒。归档原版进程用时中位数 9.077 秒，按以往口径除以本版 API 时间后逐人取中位数为 1.089×。两端都按完整进程计算为 0.833×。跨轮比值受负载影响，衡量代码变化优先参考同轮结果。

本次 FNIT 分配和预留峰值分别为 18.248 和 19.392 GB，前版为 13.550 和 17.127 GB。PyTorch 分配器上限 20,000,000,000 字节，不含 CUDA 上下文。原版分配器上限为 48 GiB。本批最大填充网格为 256 × 224 × 256 或相应轴置换，其他尺寸需独立检查。

### 按步骤定位与修改

1. **加载模型。** CUDA 上先建立不分配参数数据的网络结构。对 ZIP 格式的官方权重采用内存映射和严格键名检查，仅将推理网络迁移至 GPU。非 ZIP 存档按常规方式读取。
2. **重采样。** 依次按三个轴并行索引，保留半体素网格、边界截断、第一轴双精度计算和逐轴 FP32 舍入。另修正 `myzoom_torch(..., aff=...)` 对非等距斜切图像的仿射更新，改为按体素轴逐列缩放。主流程使用独立的逐列更新，历史十人分割未受影响。
3. **末级解码。** 前版逐个执行八个独立 GroupNorm 组。本版每次最多四组，依据完整张量大小和已经分配的显存减小批量。低分辨率特征直接扩展写入组缓冲区。每个组始终覆盖整幅空间，组的均值、方差和仿射参数彼此独立。仅在尚未写回时重试更小的批量。标准网格按深度 32 层卷积，两侧各保留 2 层边界，横截面较大时改用 16 层。
4. **镜像输出。** 先按填充后的深度确定反向坐标，再取有效视野和交换后的 33 个通道。保留两个方向各自的 softmax、0.5 权重、硬标签和软体积。测试覆盖非对称填充和跨组边界。

开发试验中一次展开八组超过 20 GB，放弃该方案。临时队列脚本与标准库重名曾导致导入失败，修复后重启，失败过程没有可评分分割。第 1 人试验 16、32、48、64 层时分割、病灶概率、软体积一致。该结果只覆盖此例。

### 复用模型的十人测试

同一进程内每种设置只初始化一次，逐人处理和保存。对应的原版硬标签固定为禁用 TF32 的 FP32 结果。每人用时列不含初始化，总时间列包含一次初始化。该组与上述逐人新进程的运行时负载不同。

| 卷积 | 十人总秒 | 每人中位秒 | 宏 Dice 中位数 | 标签 77 最低 Dice | 不同体素总数 | 预留峰值 GB |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 74.796 | 7.491 | 1.00000000 | 1.00000000 | 0 | 19.329 |
| 允许 TF32 | 61.346 | 6.517 | 0.99996410 | 0.99950568 | 994 | 19.262 |

![第 10 人单个 WMH 体素的差异](../../validation/wmh_synthseg/labels.png)

第 10 人在允许 TF32 时的 WMH Dice 为本组最低，标签 77 与原版仅相差一个体素。图中青色为该标签，橙圈标出所在位置。完整 FP32 输出与官方标签相同。选取该轴位切面用于显示差异，评分覆盖全体积。

正式精度对照使用 `cudnn_tf32=False`。复用模型时在循环外构造一次，循环内传入单幅影像并分别保存分割。详见[逐人数据和可复现命令](../../validation/wmh_synthseg/README.md)。[前一轮历史 CPU 与 GPU 分步记录](../../validation/gpu3_1213/README.md)单独保留。

### 历史真实数据与脑图

下表的 37.997 GB 来自已移除的未分块实现。现行全视野分块路径的十人记录见本节前半部分。

历史 2026-10-04 生命周期修复基于f1cbdab1，最终冻结source_v10，model/pipeline源码SHA见[完整报告](../../validation/smri_cpu/synth_fixes_20261004/README.md)。输入为公开CC0 ds003138 v1.0.1一例原始T1，原224×288×288，crop输出179×224×178。原版FreeSurfer8.2.0-1；CPU评测节点 Xeon Gold6418H同8物理核/8线程、CPUfloat32。H100 GPU为float32、原TF32策略、无autocast。

### 端到端 benchmark

| 指标 | FNIT | 原软件 / 旧实现 | 差异 |
|---|---|---|---|
| CPU crop完整进程两次 | 77.134 / 83.876 s | 172.064 / 107.942 s | 标签、WMH概率、33CSV数值、完整header/affine逐值同 |
| CPU采样RSS | 约16.778 GB | 约29.992 GB | 不同于GPUallocator峰值 |
| GPU crop allocated / reserved | 18.374 / 18.438 GB | 旧GPU32.634 /45.267 GB（不限额） | 三输出文件SHA同，57卷积kernel同 |
| GPU full allocated / reserved | 37.997 /43.136 GB | 旧GPU同范围数值参考 | full未通过20GB预算 |

### 分步骤 benchmark

| 阶段 | FNIT | 原软件 / 旧实现 |
|---|---|---|
| GPU crop API旧两次 / 新两次 | 新5.199 /5.375 s | 旧FNIT4.842 /5.364 s |
| GPU crop完整worker旧/新 | 新13.21 /13.18 s | 旧FNIT12.85 /13.32 s |
| 构造 / API / 保存 | 分项实测见原JSON | 没有同边界官方GPU阶段表 |

CPU时钟属于冻结v5算术路径；最终v10修改GPU缓存/模式调度，没有重跑官方CPU。GPU worker含导入、核验和报告，不是CLI专属时钟；旧参考超20GB，不能称同预算速度比较。默认full优化原型出现1个硬标签差已撤回。数据无人工WMH真值，上述衡量参考一致性。[CPU ABBA](../../validation/smri_cpu/synth_fixes_20261004/reports/wmh_cpu_node7_abba.public.json)、[最终GPU门](../../validation/smri_cpu/synth_fixes_20261004/reports/wmh_final_gpu_acceptance.public.json)。

![真实FLAIR官方与FNIT CPU标签；本图属已记录输出头修复矩阵](../../validation/smri_cpu_20261004/t2_seg/wmh_raw_flair_labels.png)

<a id="真实数据验证与更新记录"></a>

## 6. 最近版本和 benchmark

| 日期 | commit / version | 变化 | benchmark |
|---|---|---|---|
| 2026-12-15 | CUDA 全视野 | 移除未分块推理，保留整组归一化和分块卷积 | [CPU 调度与状态测试](../../tests/wmh_synthseg/test_memory_lifetime.py)，未重跑影像基准 |
| 2026-12-14 | H200 全视野 | 整组并行归一化、重采样与加载优化 | 同轮 1.952×，十人硬标签逐体素一致 |
| 2026-12-13 | H200 | 全视野末级分块及可控卷积精度 | 10/10 人全视野完成 |
| 2026-10-04 | source_v10 | GPU crop缓冲生命周期与full原路径分派 | 20GB crop三文件SHA及实际kernel同，full超预算 |
| 2026-10-04 | t2_seg保存修复 | 新RAS网格输出header与XML扩展修复 | [FLAIR full/T1 crop逐值对照](../../validation/smri_cpu_20261004/t2_seg/wmh_output_header.public.json) |
| 2026-09-27 | WMH报告源码SHA | 独立公开三例完整对照 | [历史报告](../../validation/wmh/report.public.json) |

每条记录保留真实冻结源码、输入与时间边界；逐例、debug/profiling和更早脑图见[完整归档](../../validation/wmh_synthseg/readme_archive_20261005.md)。文档整理不重跑MRI，不把执行成功或--help核验作为精度benchmark。

<a id="reference"></a>

## 7. 参考文献、原软件和资源

- 参考文献：Laso et al., *Quantifying white matter hyperintensity and brain volumes in heterogeneous clinical and low-field portable MRI*, ISBI (2024), [doi:10.1109/ISBI56570.2024.10635502](https://doi.org/10.1109/ISBI56570.2024.10635502)。
- 原实现代码库：[FreeSurfer WMH-SynthSeg](https://github.com/freesurfer/freesurfer/tree/dev/mri_WMHsynthseg/WMHSynthSeg)。

模型使用下列官方原始文件，Git/wheel不包含。固定[assets-v1 Release](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/releases/tag/assets-v1)及公开asset-manifest与当前weights.py逐项大小/SHA记录一致；本轮未重新下载所有大文件。安装器先Release再原站；完整清单见[资源文件清单](../RESOURCE_MANIFEST.md)。

```bash
fnit-setup-weights --model wmh-synthseg --dest /data/fnit-weights
fnit-setup-weights --model wmh-synthseg --dest /data/fnit-weights --verify-only
```

离线运行先下载此checkpoint并通过verify-only，再显式指定`weights="/data/fnit-weights"`。该模型不同于普通SynthSeg的H5权重；文件名、大小和SHA都应匹配下表。构造在CPU加载checkpoint后只转移一次设备，重复处理被试可以复用同一模型对象。

Python `threads=None`保留Torch线程设置；负数使用CPU核心数。输入需有正的最大强度以完成归一化。crop=True输出视野和affine会改变，批量汇总前分别保留每例几何。

| 资源 | 用途 | 官方来源 | 大小 | SHA-256 | 是否允许 FNIT 再分发 |
|---|---|---|---|---|---|
| `WMH-SynthSeg_v10_231110.pth` | 官方推理权重 / 标签数组 | [原站](https://ftp.nmr.mgh.harvard.edu/pub/dist/lcnpublic/dist/WMH-SynthSeg/WMH-SynthSeg_v10_231110.pth) | 790,531,383 B | `0ece39dd651357aa95222fc4d45fa32d00f11e763d2583cae3f869989ce35988` | 允许；FreeSurfer许可，保留条款与归属 |

本页列出的模型/数组共1个，790,531,383 B。原始文件许可及归属见[统一资源规则](../WEIGHTS.md#权重许可与归属)。模型推理从本地加载已准备资源。
