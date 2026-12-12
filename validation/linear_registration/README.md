# H200 线性配准实测

2026 年 12 月 12 日在单张共享 H200 上比较 [FLIRT](../../docs/flirt/README.md)、[MCFLIRT](../../docs/mcflirt/README.md) 和 [BBR](../../docs/fmri/bbr.md)。在同一 Python 进程连续处理数据时，6 项任务各 2 例，**12/12 项预热计时超过 10 倍**，范围为 13.53–127.00×。A 组每次重启 Python 的 6 项测试均未达到 10 倍。两组用于检验速度和数值一致性，样本量不足以推断人群差异或临床准确率。

[原始计时、精度、文件哈希与环境](h200.json) · [配对测试脚本](../../tools/benchmark_linear_registration.py) · [下载脑图](comparison.png)

## 相同输入、相同输出的端到端计时

| 任务 | 组 | FSL 秒 | FNIT 秒 | 加速比 | RMS₈₀ mm | Pearson r | 相对 RMSE |
|---|:---:|---:|---:|---:|---:|---:|---:|
| T1 仿射 | A | 46.897 | 0.846 | 55.44× | 0.0167 | 0.9999948 | 0.305% |
| T1 仿射 | B | 49.342 | 0.846 | 58.33× | 0.0418 | 0.9999427 | 1.008% |
| 平均 b0 → T1 | A | 20.857 | 0.834 | 25.01× | 0.1145 | 0.9997257 | 2.079% |
| 平均 b0 → T1 | B | 21.240 | 0.855 | 24.83× | 0.3470 | 0.9980262 | 5.627% |
| 平均 EPI → T1 | A | 8.416 | 0.622 | 13.53× | 0.5559 | 0.9991960 | 3.731% |
| 平均 EPI → T1 | B | 9.376 | 0.676 | 13.87× | 0.1864 | 0.9998047 | 1.870% |
| MCFLIRT 单遍 | A | 23.178 | 0.801 | 28.94× | 0.0130 | 0.9999996 | 0.077% |
| MCFLIRT 单遍 | B | 23.060 | 0.772 | 29.87× | 0.0177 | 0.9999995 | 0.094% |
| 固定初值 BBR | A | 35.729 | 0.281 | 127.00× | 0.0025 | 0.9999980 | 0.186% |
| 固定初值 BBR | B | 37.637 | 0.352 | 107.05× | 0.0332 | 0.9999819 | 0.569% |
| FLIRT → BBR | A | 43.638 | 0.888 | 49.16× | 0.0524 | 0.9999756 | 0.650% |
| FLIRT → BBR | B | 45.859 | 1.009 | 45.45× | 0.0221 | 0.9999851 | 0.517% |

FSL 和 FNIT 各计时三次，表中为各自的中位数，加速比按未舍入值计算。两端均读写未压缩 float32 NIfTI，并保存矩阵。MCFLIRT 同时写出每帧的六个运动参数。FSL 计完整原生命令，FNIT 计已加载的 Python API，计时前后同步 CUDA。数据准备和结果比较在计时外。各项分开运行，未在同一 GPU 上并发压测。B 组 T1 共用 A 组已预热的进程，换输入后的第一次用时 2.343 秒，三次值均保留在 JSON 中。

* RMS₈₀ 衡量两套变换的空间差异。以参考网格中心为 c，取 `FNIT @ inv(FSL) − I` 的前三行为 [L, t]，计算半径 80 mm 均匀实心球内的均方根位移 `sqrt(‖Lc + t‖² + 80²/5 × ‖L‖²_F)`。运动校正列出逐帧均值。
* 影像相关和相对 RMSE 使用所有体素，4D 数据包含全部帧。相对 RMSE 为 `‖FNIT − FSL‖₂ / ‖FSL‖₂`。FSL 是实现对照，指标不代表解剖真值。
* 所有输出的形状、体素大小和 affine 均与 FSL 匹配。每个主例三次 FNIT 的影像与矩阵 SHA-256 相同，A 组新进程也一致。哈希检查不包括 `.par`，其旋转和平移最大差异另见 JSON。
* A 组 EPI 初值差异最大，为 0.556 mm。各自完成 BBR 后，A、B 两组分别为 0.052 和 0.022 mm。B 组平均 b0 影像相对 RMSE 达 5.63%，跨模态配准仍需个例质控。

![A 组六项匹配轴位切片，依次为 FSL、FNIT 与绝对差值](comparison.png)

同列使用相同灰度范围。下排绝对差值的上限为该列 FSL 切片第 99.7 百分位强度的 3%。运动校正展示第一帧，统计覆盖全部 184 帧。

## 旧版 FNIT 与新进程开销

| A 组 | 旧版 API 秒 | 新版 API 秒 | 旧版 / 新版 | 旧版 RMS₈₀ mm | 新进程秒 | FSL / 新进程 |
|---|---:|---:|---:|---:|---:|---:|
| T1 仿射 | 4.080 | 0.846 | 4.82× | 0.0168 | 7.787 | 6.02× |
| 平均 b0 → T1 | 2.472 | 0.834 | 2.96× | 0.1145 | 4.794 | 4.35× |
| 平均 EPI → T1 | 2.076 | 0.622 | 3.34× | 0.5559 | 4.485 | 1.88× |
| MCFLIRT 单遍 | 6.872 | 0.801 | 8.58× | 0.0143 | 3.618 | 6.41× |
| 固定初值 BBR | 0.856 | 0.281 | 3.04× | 0.0025 | 3.702 | 9.65× |
| FLIRT → BBR | 2.836 | 0.888 | 3.19× | 0.0524 | 4.970 | 8.78× |

旧版来自 [c709e82](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/commit/c709e82da08fb8517d13fbd3acd222c43df896c4)，每项在已加载的进程内测一次。旧 MCFLIRT 默认强制 gzip，因此计时脚本将校正结果、矩阵和参数按相同未压缩格式落盘。新进程列每项另起一次 Python，含模块导入、CUDA 初始化、读写和退出，保留磁盘编译缓存。频繁启动短进程会明显降低加速比。

## 哪一步提速

FLIRT 保留完整角度搜索及 8/4/2/1 mm 调度，使用批量仿射构造、融合采样和直方图计算。高分辨率 CorRatio 分块求和改变了浮点加法顺序，输出可能与原实现有小差异。小批量重复搜索重放 CUDA Graph，大图和大批量直接分块，限制图缓存占用。BBR 在 GPU 上平滑白质掩膜，保留边界点顺序，并减少单个刚体候选的构造开销。

| A 组 | 阶段 | 旧版秒 | 新版秒 |
|---|---|---:|---:|
| T1 仿射 | 角度搜索 | 0.5004 | 0.1512 |
| T1 仿射 | 4 mm 局部优化 | 0.8072 | 0.2702 |
| T1 仿射 | 2 mm 局部优化 | 0.4016 | 0.0541 |
| T1 仿射 | 1 mm 局部优化 | 1.1723 | 0.1328 |
| T1 仿射 | 重采样 | 0.1005 | 0.0297 |
| 平均 b0 → T1 | 角度搜索 | 0.6153 | 0.1813 |
| 平均 b0 → T1 | 4 mm 局部优化 | 0.6516 | 0.3022 |
| 平均 b0 → T1 | 2 mm 局部优化 | 0.1750 | 0.0439 |
| 平均 b0 → T1 | 1 mm 局部优化 | 0.2485 | 0.0789 |
| 平均 b0 → T1 | 重采样 | 0.0336 | 0.0243 |
| 平均 EPI → T1 | 角度搜索 | 0.5380 | 0.1677 |
| 平均 EPI → T1 | 4 mm 局部优化 | 0.6516 | 0.2261 |
| 平均 EPI → T1 | 2 mm 局部优化 | 0.0924 | 0.0176 |
| 平均 EPI → T1 | 1 mm 局部优化 | 0.1330 | 0.0294 |
| 平均 EPI → T1 | 重采样 | 0.0310 | 0.0236 |
| 固定初值 BBR | FLIRT 初值或读取初值 | 0.0003 | 0.0003 |
| 固定初值 BBR | 白质边界准备 | 0.1114 | 0.0223 |
| 固定初值 BBR | 粗搜 | 0.2482 | 0.0598 |
| 固定初值 BBR | 局部优化 | 0.3812 | 0.0796 |
| 固定初值 BBR | 重采样 | 0.0299 | 0.0283 |
| FLIRT → BBR | FLIRT 初值或读取初值 | 1.9856 | 0.6071 |
| FLIRT → BBR | 白质边界准备 | 0.1133 | 0.0238 |
| FLIRT → BBR | 粗搜 | 0.3530 | 0.0782 |
| FLIRT → BBR | 局部优化 | 0.2661 | 0.0590 |
| FLIRT → BBR | 重采样 | 0.0290 | 0.0283 |

上表为 FNIT 主机计时，旧版一次，新版为三次的阶段中位数。异步操作可跨阶段结束，表中也省略了读写和部分准备工作。FSL 单条命令未提供可比的内部阶段计时。可独立计时的 A 组两步串联在配对脚本中实测为 FSL 初配准 7.740 秒、BBR 35.899 秒，合计 43.638 秒。该次 FNIT 初配准为 0.643 秒，完整串联 0.929 秒，加速 46.99×。此单次配对与主表三次中位数分开记录。串联的 `cost_evaluations` 只计 BBR。

MCFLIRT 在 8 mm 层从中间帧向两端传递初值，两个 4 mm 层按帧并行。A 组另一次插入 CUDA 同步的单遍计时中，上传及准备为 0.013 秒，运动估计 0.537 秒，最终三线性重采样 0.102 秒，全程含 I/O 为 0.820 秒。双遍的两次估计中位数分别为 0.537 和 0.875 秒。

单遍逐帧 RMS₈₀ 的第 95 百分位和最大值在 A 组为 0.0228 和 0.0396 mm，在 B 组为 0.0314 和 0.0750 mm。

A 组另做双遍均值参考测试（`meanvol=True` / `-meanvol`）。FSL 一次用时 45.707 秒，FNIT 三次中位数为 1.719 秒，加速 26.59×。184 帧的 RMS₈₀ 均值、第 95 百分位和最大值分别为 0.0193、0.0273 和 0.2186 mm。整段影像相对 RMSE 为 0.130%，第二遍所用均值参考图为 0.0056%。

## 输入和计时条件

数据出自 Gorgolewski 等的 [OpenNeuro ds000114](https://doi.org/10.18112/openneuro.ds000114.v1.0.2)（[CC0 许可](https://raw.githubusercontent.com/OpenNeuroDatasets/ds000114/1.0.2/dataset_description.json)，[数据论文](https://doi.org/10.1186/2047-217X-2-6)）。

* 独立 T1 测试采用[仓库中的去面部衍生图](../../examples/data/SOURCES.json)。A 组为 sub-02 → sub-01，B 组为 sub-03 → sub-01，均做 12 自由度 CorRatio 仿射配准。
* 其余测试用同一被试、同一 ses-test 的配对数据。A 组为 sub-06，B 组为 sub-07。每例 DWI 为 128×128×72×71，按 bval 取 7 帧 b=0 的均值。任务态 fingerfootlips BOLD 为 64×64×30×184，TR 为 2.5 秒。刚体初配准分别使用平均 b0 和原始 BOLD 的时间均值，6 自由度 NormMI。未计入 eddy、畸变校正或完整预处理。
* 已有解剖标签按最近邻映射到 T1。用非零标签保留脑区，标签 2 和 41 生成白质掩膜。固定初值 BBR 共用 FSL 的初值矩阵。串联测试中各自估计初值，原生第一步只输出矩阵。两边都使用同一白质掩膜，不把生成分割的时间算作 BBR。生产函数不调用原软件。
* 单张 NVIDIA H200，Intel Xeon Platinum 8558。Python 3.12、PyTorch 2.10.0a0+b558c986e8.nv25.11、CUDA 13.0、Triton 3.6.0、Numba 0.61.2、NumPy 1.26.4、NiBabel 5.4.2。启用 TF32，影像计算保留 FP32，变换组合及 NormMI 直方图使用 FP64。主表 PyTorch 峰值分配 1.989 GB，峰值保留 5.622 GB，未计驱动及其他任务。没有改动 [Conda 环境](../../environment.yml)，本次 H200 数字仅对应实测环境。
* FSL 采用独立的 [官方 Linux 软件包](https://fsl.fmrib.ox.ac.uk/fsldownloads/fslconda/public/linux-64/)，FLIRT 2111.2、MCFLIRT 2111.0、NEWIMAGE 2203.11 和原版 `bbr.sch`。单个原生命令串行运行。主测试 OMP、MKL 和 Numba 上限 4 线程，OpenBLAS 1 线程。额外两轮 B 组及串联原生复测将 OMP 和 MKL 也限制为 1。A 组单次配对脚本统一设为 4 线程。
* 共享节点存在透明大页分配等待。FNIT 测试进程和 A 组串联原生进程使用 Linux `PR_SET_THP_DISABLE`，其余主表原生命令使用主机默认设置。未改系统配置。A 组单独用普通页复测原生 T1、b0、EPI、单遍 MCFLIRT、固定初值 BBR 各一次，分别为 48.334、20.912、8.509、23.050、35.853 秒。共享负载、文件压缩、编译缓存及分辨率均会影响加速比。
* 本次覆盖 FLIRT、MCFLIRT、BBR 和部分 fast_vbm 接口测试，456 项通过，2 项多卡测试因仅暴露单卡而跳过。测试支持软件回归判断，影像精度单独由上述真实数据检验。

## 复测方法

先激活 FNIT 环境并在仓库根目录运行。`FSLDIR` 指向独立的原版 FSL 安装。使用已准备的同网格白质掩膜和 3D 均值图。`init.mat` 是输入 EPI 到参考 T1 的 scaled-mm 正向矩阵。若没有初值，可先执行下列第一条原生命令。每次调用在 `bench` 下新建目录，不覆盖先前的对照。

```bash
"$FSLDIR/bin/flirt" -in mean_epi.nii -ref T1_brain.nii -dof 6 -cost normmi -omat init.mat

compare_registration() {
    python tools/benchmark_linear_registration.py "$@" --fsl-dir "$FSLDIR" \
        --output-dir ./bench --device cuda:0 --threads 4 --repeats 3
}
compare_registration t1    --input moving_T1.nii --reference reference_T1.nii
compare_registration dwi   --input mean_b0.nii --reference T1_brain.nii
compare_registration epi   --input mean_epi.nii --reference T1_brain.nii
compare_registration mc    --input bold.nii
compare_registration bbr   --input mean_epi.nii --reference T1_brain.nii --wmseg white_matter.nii --init init.mat
compare_registration chain --input mean_epi.nii --reference T1_brain.nii --wmseg white_matter.nii
```

`--input` 为待配准的三维体积或 MCFLIRT 的四维序列，`--reference` 定义参考网格，`--wmseg` 是该网格的白质掩膜。`--device` 选择 CUDA 设备，`--threads` 设置线程预算，`--repeats` 指定完整计时轮数。`--execution` 默认为 `cuda_fast`，FLIRT 和 BBR 还可用 `batched` 或 `reference`。脚本先分别预热，再交替调用，输出 `report.json`、两边的影像和矩阵，运动校正另含 `.par`。公开脚本按统一条件重测单个任务，不改变大页设置。主表保存不同轮次及单独新进程的实际计时。

## 调用范围

`FNIT_flirt(..., execution="cuda_fast")` 用于单次刚体或仿射配准。`register_bbr(..., init=None, execution="cuda_fast")` 自动使用快速 FLIRT 初值。体积 fMRI 流程通过 `bbr_execution="cuda_fast"` 选择该路径。独立运动校正使用 `FNIT_mcflirt(device="cuda:0").run(..., fast_cuda=True)`。保留原默认策略，以便复现实验。

这次没有切换 dMRI、TBSS、FAST-VBM、连接组、MMORF 或 fMRI 归一化等其他调用方的默认执行方式。主表的加速比只适用于表中列出的配准步骤。各功能页列出原软件命令、原始实现和参考文献。
