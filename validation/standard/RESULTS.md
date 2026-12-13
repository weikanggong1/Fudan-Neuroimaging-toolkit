# 三模态基准实测结果 · 2026-12-13

[运行与复核方法](README.md) · [39 项覆盖清单](coverage.csv) · [汇总 CSV](results.csv) · [230 组计时](timings.csv) · [2,720 个逐输出指标](scores.csv) · [补充扩散](advanced_dwi.md) · [全部扩展条件](extensions.md)

[FAST 逐体素复测](../fast_precision_1213/README.md) · [InvWarp 非线性反场](../invwarp_precision_1213/README.md) · [ApplyWarp 三线性插值](../applywarp_precision_1213/README.md) · [BEDPOSTX 第二纤维重复性](../bedpostx_precision_1213/README.md)

> 上述复测和[上一轮 FAST 与 InvWarp 对照](../fast_invwarp_20261213/README.md)使用同一标准队列。下表保留初测版本和时钟，复测不重复计入人数或组数。

**主队列 10 人，23 项各 10/10，共 230 组。** 每人同一次访视有 T1w、71 帧 DWI 和 184 帧任务态 BOLD。逐组检查两个独立输出的 SHA-256 后重算指标，未缺失配对。每项以一轮有效测量为准，未挑选最快轮次。

**39 个公开入口中，26 个有本次配对测量。** 其中 3 个来自独立双壳单例。其余 13 个缺少完整的派生数据、标准空间模板、群体目标或匹配的原软件流程。部分实测只覆盖特定模式或缩减输入。配对成功表示双方产生了可以比较的输出。精度衡量软件一致性，数据没有人工金标准。

该轮 FNIRT 数据保留作历史基线。[第二轮 H200 非线性配准](../nonlinear_registration/README.md)复测同 10 人的两个 BOLD 时间窗，另有 GM 和 T1 各 8 对、FA 5 对。

扩散软件的新版结果另列。原始 230 组计时保持冻结。[BEDPOSTX 全脑对照](../bedpostx/whole_brain/README.md)包含原 10 人单壳短链和 1 人双壳三纤维长链。下表仍为先前的中央 8³ 体素基线。[EDDY](../eddy/optimizations/20261213_h200/README.md) 补齐原先超时的 52 帧 FSL CPU 参考，另测裁切视野对精度的影响。

## 主队列

16 个同机任务中，13 个的逐人耗时比中位数大于 1，160 次同机比较有 131 次 FNIT 用时较短。比值为每人原版耗时除以 FNIT 耗时后取中位数。7 项 FreeSurfer 参考在另一主机执行，表中以横线标示。设备列指 FNIT，所有原软件运行在 CPU。下表每个终点都先在每人内汇总，再跨 10 人统计。

| FNIT 入口（省略 FNIT_） | 设备 | 原软件 | FNIT 秒 | 原版秒 | 配对比 | 指标 | 中位数 | 最小至最大 |
|---|---|---|---:|---:|---:|---|---:|---:|
| fslmaths | GPU | fslmaths | 0.433 | 0.415 | 0.977× | 时间均值和平滑 MAE | 6.5277376e-05 | 3.621505e-05 – 0.00012716182 |
| flirt | GPU | flirt | 1.783 | 10.631 | 5.943× | 刚体重采样 r | 0.99972354 | 0.99901011 – 0.99998039 |
| fnirt | GPU | fnirt | 37.738 | 83.057 | 2.551× | 同序列 Jacobian r | 0.84273125 | 0.68372992 – 0.9092442 |
| applywarp | GPU | applywarp | 0.137 | 0.214 | 1.496× | T1w 插值 MAE | 0.00048889155 | 0.00042906455 – 0.00066219563 |
| convertwarp | GPU | convertwarp | 0.025 | 0.115 | 5.414× | 组合位移 平均距离 mm | 1.0053633e-05 | 9.6724253e-06 – 1.1062513e-05 |
| invwarp | GPU | invwarp | 0.089 | 4.596 | 51.116× | 反场全网格 平均距离 mm | 0.20629914 | 0.044800234 – 0.63304199 |
| mmorf | GPU | mmorf_cpu | 2.287 | 23.057 | 10.255× | 4 mm 前景位移 平均距离 mm | 0.019762037 | 0.011780876 – 0.038724474 |
| SynthStrip | GPU | mri_synthstrip | 1.567 | 68.010 | — | 脑掩膜 Dice | 0.99998796 | 0.99998368 – 0.99999298 |
| SynthMorph | GPU | mri_synthmorph | 1.863 | 39.807 | — | 仿射重采样 r | 0.99955729 | 0.99684452 – 0.99987402 |
| SynthSeg | GPU | mri_synthseg | 3.923 | 188.449 | — | 分割 Dice | 0.99993087 | 0.99989457 – 0.99995165 |
| SynthSegPlus | GPU | mri_synthseg | 3.515 | 230.679 | — | 分割及分区 Dice | 0.99968334 | 0.99959789 – 0.99974521 |
| SynthSR | GPU | mri_synthsr | 6.398 | 82.714 | — | 重建强度 MAE | 0.018855816 | 0.012674591 – 0.032665404 |
| WMHSynthSeg | CPU | mri_WMHsynthseg | 129.018 | 305.137 | — | 合并标签 Dice | 1 | 1 – 1 |
| fslfast | GPU | fast | 1.887 | 134.969 | 71.082× | 部分体积标签 Dice | 0.9864305 | 0.98404937 – 0.98951991 |
| mri_robust_register | CPU | mri_robust_register | 17.302 | 47.415 | — | 粗层 125 点 平均距离 mm | 2.2226201e-05 | 7.6293945e-06 – 0.0010013318 |
| mcflirt | GPU | mcflirt | 0.261 | 1.166 | 4.584× | 前 10 帧 r | 0.99999988 | 0.9999996 – 0.99999997 |
| melodic | GPU | melodic | 6.576 | 8.257 | 1.199× | 10 成分 平均绝对 r | 1 | 1 – 1 |
| dtifit | GPU | dtifit | 2.348 | 2.820 | 1.124× | FA MAE | 1.0216656e-08 | 1.0092809e-08 – 1.0614089e-08 |
| bedpostx | GPU | xfibres | 2.354 | 7.803 | 3.335× | 局部短链 f2 r | 0.31047946 | 0.077361058 – 0.44052671 |
| probtrackx2 | GPU | probtrackx2 | 0.097 | 0.139 | 1.185× | 局部路径计数 r | 0.99910576 | 0.99849218 – 0.99935965 |
| melodic_bids | GPU | melodic | 6.963 | 8.330 | 1.132× | 10 成分及 BIDS 写出 平均绝对 r | 1 | 1 – 1 |
| dictionary_learning | CPU | sklearn | 0.312 | 0.310 | 0.998× | 8 个原子 平均绝对 r | 1 | 1 – 1 |
| dictionary_learning_streaming | GPU | sklearn | 1.775 | 0.317 | 0.165× | 小矩阵 8 个原子 平均绝对 r | 1 | 1 – 1 |

### 如何解读差异

- **结构像。** FAST 的硬分割 Dice 为 0.999944，部分体积标签为 0.986430，混合类型为 0.847194。灰质比例图的 MAE 为 0.001960。WMHSynthSeg 的合并标签在 10 人中逐体素一致，此处没有单独衡量病灶检出率。
- **功能像。** MCFLIRT 前 10 帧的平移 MAE 为 0.001261 mm，旋转 MAE 为 0.00002984 rad。两种 MELODIC 入口各有 10/10 例报告收敛。成分经过一一配对并允许符号翻转，相关取绝对值。小矩阵上的流式字典学习为 1.775 秒，CPU 参考为 0.317 秒。普通字典学习两侧均调用 scikit-learn。fslmaths 和普通字典学习的中位比接近 1。
- **变形场。** FNIRT 重采样图 r 为 0.997042，Jacobian r 只有 0.842731。全网格 1,228,800 个位置中，FNIT 有 28 个非正 Jacobian，分布于 6 人，FSL 有 34 个，分布于 8 人，双方重叠 9 个。invwarp 在原场覆盖内的合并平均距离为 0.00000473 mm，在覆盖外为 0.94208 mm，后者占距离总和的 99.9984%。[分区定义](warp_checks.md)及[逐例核查](warp_checks.json)保留了两端的外推差异。
- **扩散。** DTIFIT 的 FA 平均绝对误差中位数为 1.02×10⁻⁸，全部 10 人最大绝对差为 3.58×10⁻⁷。BEDPOSTX 在中央 8×8×8 体素保留 20 个样本，第二纤维分数相关仅 0.310。FSL 两个种子间的同一指标为 0.293，第一纤维分数对应为 0.943 与 0.947。短链本身重复性有限。[第二种子复测](seed_repeat.json)和[局部追踪协议](tracking.md)均不支持全脑连接组结论。

![同一次访视的 FAST 灰质比例、DTIFIT FA 和 MCFLIRT 第 1 帧](brain.png)

图为 ds000114 第 1 人各原生网格的中央轴位。每行前两列共用强度范围，第三列的色条单独显示该切面从零至最大绝对差。

## 独立补充测量

[ds003138 一次双壳扫描](advanced_dwi.md)的三项测量均各做一次。完整精度、空间范围、比较图和超时记录见[结构化结果](advanced_dwi.public.json)。

| 入口 | FNIT 秒 | 原软件秒 | 实际输入与指标 |
| --- | ---: | ---: | --- |
| TOPUP | 18.113 | 63.554 | 反向编码 b0 对，场图 r = 0.991224，校正信号 r = 0.998369 |
| EDDY | 61.207 | 303.728 | 22 帧裁切，校正 DWI r = 0.988467，平移 MAE = 0.039885 mm。裁切边界贡献 55.48% 绝对差 |
| NODDI | 3.815 | 21.406 | 双方共用 FNIT EDDY 校正的 52 帧和旋转后梯度，149,071 个体素，NDI MAE = 5.35×10⁻¹⁰ |

首轮完整 52 帧 EDDY 的 FNIT 用时 90.524 秒。原版在 720 秒时超时。后续以 8 线程独立重跑，FSL CPU 用时 1,636.09 秒，校正影像的前景 r 为 0.998278，平移 MAE 为 0.04638 mm。[新版配对记录](../eddy/optimizations/20261213_h200/full52.json)使用同轮复测的 FNIT 时间。NODDI 的时间不含共同校正步骤。

另对[原版 BWAS 相关和 Fisher 变换](extra_group.md)单独复测。10 人共 1,308,160 条连接，CPU 单线程每人时间中位数为 FNIT 2.102 ms、原版 4.587 ms，MAE 为 2.14×10⁻⁷。[记录](bwas_kernel.json)只覆盖该计算步骤。皮层重建的[独立双例扩展实验](../../docs/recon_all/MESH_EXTENDED.md)也不计入 230 组。

## 运行版本与时间口径

- FNIT 0.17.0，以 [76673145](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/commit/766731453e15d0aac08d378add8a5f58969620ef) 加本次 [DTIFIT 分批修正](../../docs/dtifit/README.md)开展首轮。期间 [7c407815](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/commit/7c407815889b13314496997bdbcbcbf9303c2b9b) 更新了皮层重建和 SynthMorph。逐文件核对后，使用更新版本重测 10 例 SynthMorph，并替换其首轮记录。其余实测模块没有源码变化。首轮与合并后的 Python 源码指纹分别为 `640ec7a73de70f551dbd1f336b74f7027aa894b1b4fe969a098ddd1354fc5954`、`909add7b89e0d17742360a4a3232d05fa013cdb6edfe6b66c0265ff785cff110`，计算见 `run.provenance`。
- NVIDIA H200、Xeon Platinum 8558、Python 3.12.3、PyTorch 2.10.0a0+b558c986e8.nv25.11、NumPy 1.26.4、nibabel 5.4.2、scikit-learn 1.7.2。主队列 OMP、MKL 各 4 线程，OpenBLAS 1 线程。CUDA 允许 TF32，未改成半精度。PyTorch 分配峰值最高 18.096 GB，保留峰值最高 19.988 GB，均为 SynthSegPlus。显存单位采用十进制。
- [FSL](https://fsl.fmrib.ox.ac.uk/fsl/docs/) 参考使用 6.0.7.22 发行对应组件，含 avwutils 2209.6、fast4 2111.3、fdt 2603.0、flirt 2111.4、fnirt 2203.2、melodic 2601.1 和 mmorf_cpu 1.0.1。[FreeSurfer](https://surfer.nmr.mgh.harvard.edu/) 的参考回执记录版本 8.2.0-20260314-d932c45。验证用 9 份 FNIT 模型及标签文件的名称、字节数和 SHA-256 见[清单](weights.txt)，文件按[资源说明](../../docs/WEIGHTS.md)获取。
- 受试者分批执行。GPU 计算使用同一卡的排他文件锁，CPU 对照与其他批次可并行。共享主机和文件缓存会影响计时。FNIT 按 Python 调用、CUDA 同步和写盘计时，外部命令包含进程启动与写盘，字典学习双方均为进程内调用。输入准备与评分不计时。各函数的计时边界见[协议](README.md#3-任务与计时范围)。
- 首次 BEDPOSTX 的 10 次调用在 Inductor 读取 Triton 的 `cluster_dims` 元数据时失败。关闭编译后，10 人分别重跑，两端配对成功，失败计时未混入。另在开发阶段发现 DTIFIT 一次特征分解申请 66.28 GiB 工作区，改用每组至多 4096 个张量。SynthSegPlus 对照显式选择原软件工作网格，早期网格不符的结果未计入。
