# 三项 GPU 评测与原软件同机对照

2026-12-13 在一台配有 NVIDIA H200 的主机上，使用[标准队列](../standard/README.md)的全部 10 人。每人、每项、每种设置各测一次。三项默认 CUDA 均完成 10/10，对照为独立执行的原软件。另测 WMH 的 FP32 卷积和刚体配准的混合求解，两者不增加接口数。

| 接口及设置 | FNIT 中位秒 | CPU 原版中位秒 | 逐人倍率中位数 | FNIT 较快人数 | 逐人精度中位数 | CUDA 分配 / 预留峰值 GB |
|---|---:|---:|---:|---:|---|---:|
| [普通字典学习](dictionary.json) | 0.1313 | 0.2879 | 2.05× | 9/10 | 原子平均绝对相关 > 0.99999999 | 0.44 / 0.47 |
| [WMH 全视野，允许 TF32](wmh-10.json) | 6.537 | 125.770 | 18.96× | 10/10 | 非背景标签平均 Dice 0.999969 | 17.31 / 19.04 |
| [WMH 全视野，FP32 卷积](wmh-fp32-10.json) | 7.651 | 125.770 | 16.39× | 10/10 | 非背景标签平均 Dice 0.999980 | 13.55 / 17.13 |
| [粗层刚体，CUDA QR](rigid-10.json) | 2.426 | 18.340 | 7.59× | 10/10 | 变换平均距离 0.000614 mm | 1.45 / 1.84 |
| [粗层刚体，CUDA 图像与 CPU 保序回归](hybrid-10.json) | 1.909 | 18.340 | 9.63× | 10/10 | 变换平均距离 0.0000222 mm | 0.92 / 1.27 |

时间包含 FNIT 函数与文件写出，CUDA 在计时起止处同步。WMH 每次都含权重加载和两次前向。CPU 原版为 FreeSurfer 8.2.0 Ubuntu 24 命令（含启动）或 scikit-learn 1.7.2 函数（含保存）。共享输入准备、排队和评分时间单列在计时外。每人以原软件 CPU 时间除以 FNIT 时间，再取 10 人中位数。显存为 PyTorch 进程内分配器统计，按十进制 GB，限额 20 GB，未用半精度。

每个进程使用 4 个 PyTorch / OpenMP 线程，OpenBLAS 为 1。GPU 与原版分开运行，机器有其他任务。FreeSurfer 首例 WMH 与刚体任务启动阶段同另一项 CPU 作业共享部分逻辑核，后续已分开。保留首例，全表呈现实际耗时。排除首例后，WMH 两种策略分别为 19.16× / 16.45×，刚体两种为 7.41× / 9.95×。不从单次测量推断稳定的策略间速度差。

## 输入、输出与误差

- [字典学习](../../docs/dictionary_learning/README.md)直接读取每人从 BOLD 前景无放回抽取的 512 × 184 矩阵，8 个原子、批量 32、最多 3 轮、种子 0。CPU 做按行顺序的双精度统计与随机索引，CUDA 执行标准化、随机 SVD、稀疏编码和有序原子更新，沿用 float64。小字典支持直接兼容 LARS 求解。两端各自写出 8 × 184 矩阵，按绝对相关最大的一一匹配计分。全部 80 个相关绝对值均大于 0.99999999。首例 FNIT 0.923 秒，较原版慢，包含首次求解启动开销。本项没有调用流式 HDF5 入口。详见[字典协议](../standard/group.md)。
- [WMH](../../docs/wmh_synthseg/README.md)输入原始 T1w，全视野保留。最后一级解码按完整空间逐组归一化，再以深度 16 平面、每侧 2 平面重叠执行第一层卷积。输出网格和标签体系不变。对输出与原版中出现的每个非零标签计算 Dice，每人取算术平均。TF32 下 133,038,080 个体素中有 1,049 个标签不同，WMH 标签 77 有 7/10 人完全相同，最低 Dice 0.999506。关闭 cuDNN 卷积 TF32 后总差异降至 297 个，标签 77 全部一致。其余差异涉及其他结构，不据此推断临床准确率。该显存结果限本组图像尺寸。
- [刚体配准](../../docs/robust_register/README.md)同一人的 T1w 为移动图，第 1 人为固定图，第 1 人自身配准到第 2 人。按[原软件粗层参数](../standard/robust.md)生成 LTA，覆盖最大维度小于 96 的金字塔层。源图沿三个体素轴各取 5 点，比较 125 个位置在两种变换后的欧氏距离。默认 CUDA 完成图像、插值、方程和 QR，几何小矩阵保留 CPU 双精度。第 6 例平均距离最大，为 0.07172 mm，单点最大 0.13080 mm。显式混合模式中，仅额外把每次迭代的紧凑回归系统送到 CPU 保序求解，十例最大平均距离 0.001001 mm，单点最大 0.001924 mm。本对照只衡量粗层变换差异，不涉及最终全分辨率重采样或解剖标志点。

![第 6 例 WMH 全视野切片、刚体误差和字典原子对照](comparison.png)

第 6 例采用出现最多标签差异的轴位切片，红圈标出 7 个变化点。下排依次为 125 点按距离排序后的刚体误差、配对的第一个字典原子以及 8 个原子的逐帧最大绝对差。图用独立存档原版生成，同机复核的 WMH 参考文件 SHA-256 相同，刚体 LTA 文件哈希不同，四项距离指标逐例一致。

## 分步复跑

在最终代码上用同一例单独插入同步计时。下表单位为秒，[五条路径的重复输出](steps.json)与上表对应 FNIT 输出的文件 SHA-256 全部一致。运行时负载与首调用缓存状态不同，分步计时不并入 10 人统计。FreeSurfer 原命令日志没有等价的逐步时钟，表中只列实测 FNIT 分步。

| WMH | 权重及模型 | 预处理 | 正向 | 两次之间 | 翻转前向 | 后处理 | 保存 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 允许 TF32 | 0.572 | 0.387 | 5.000 | 0.038 | 4.911 | 0.085 | 0.194 |
| FP32 卷积 | 0.484 | 0.264 | 5.810 | 0.012 | 5.841 | 0.043 | 0.187 |

| 刚体 | 头信息 | 图像准备 | 金字塔 | 采样 | 构建方程 | IRLS / QR | 其他 API 步骤 | 保存 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CUDA QR | 0.003 | 0.805 | 0.144 | 0.062 | 0.150 | 0.284 | 0.485 | 0.002 |
| CPU 保序回归 | 0.002 | 0.792 | 0.063 | 0.065 | 0.196 | 1.433 | 0.454 | 0.001 |

其他 API 步骤包括体素读入、数据传输和变换更新等未单独计时部分。字典学习在本进程首次拟合与归一化用时 1.625 秒，保存 0.001 秒。字典只对照端到端拟合，未单独测量原版内部的 LARS 迭代。

## 复现与核验

从仓库根目录执行，先按[标准协议](../standard/README.md)校验数据、准备项目 Conda 环境和官方权重。原软件步骤在单独的已授权 FreeSurfer 环境执行一次，使用同一数据。如果已存在核验通过的回执，可直接从 CUDA 测试开始。

```bash
export PYTHONPATH="$PWD/src:$PWD"
export DATA=/data/fnit/ds000114
export FS_REFERENCE=/data/fnit/fs_reference
export RUN=/data/fnit/gpu3
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
mkdir -p "$RUN"
python -m validation.standard.anatomy --data "$DATA" --out "$FS_REFERENCE" --function FNIT_WMHSynthSeg
python -m validation.standard.robust --data "$DATA" --out "$FS_REFERENCE"

# 使用项目环境。只测单人可在相应命令后加 --subject sub-06
options=(--data "$DATA" --inputs "$RUN/inputs" --fs-reference "$FS_REFERENCE" --device cuda:0)
python -m validation.standard.run "${options[@]}" --out "$RUN/dictionary" --function FNIT_dictionary_learning
python -m validation.standard.run "${options[@]}" --out "$RUN/wmh" --function FNIT_WMHSynthSeg
python -m validation.standard.run "${options[@]}" --out "$RUN/wmh-fp32" --function FNIT_WMHSynthSeg --wmh-fp32
python -m validation.standard.run "${options[@]}" --out "$RUN/rigid" --function FNIT_mri_robust_register
python -m validation.standard.run "${options[@]}" --out "$RUN/hybrid" --function FNIT_mri_robust_register --ordered-cpu-irls
```

`--device cpu` 保留三个原 CPU 入口，两个额外选项仅支持单独指定相应 CUDA 函数。传给 `--out` 的目录须为新目录。Python 接口与对应原软件命令在上方各功能链接中。脚本使用 `validation.standard.run`，其输出包括 `environment.json`、逐项 `record.json`、两端产物及 `summary.json`。

```bash
# 复算分数。只测一人时各条 verify 命令加 --subjects sub-06
python -m validation.gpu3_1213.verify --task dictionary --candidate "$RUN/dictionary" --data "$DATA" --out "$RUN/dictionary.json"
for arm in rigid hybrid wmh wmh-fp32; do
    python -m validation.gpu3_1213.verify --task "${arm%-fp32}" --candidate "$RUN/$arm" --data "$DATA" --reference "$FS_REFERENCE" --out "$RUN/$arm.json"
done
paths=(--wmh "$RUN/wmh" --rigid "$RUN/rigid" --hybrid "$RUN/hybrid" --dictionary "$RUN/dictionary")
python -m validation.gpu3_1213.plot "${paths[@]}" --out "$RUN/comparison.png"
python -m validation.gpu3_1213.steps "${paths[@]}" --wmh-fp32 "$RUN/wmh-fp32" --data "$DATA" --inputs "$RUN/inputs" --out "$RUN/steps"
```

[核验器](verify.py)读取每人的首次测量，检查原始数据、参考命令和哈希、候选设备、显存上限与输出文件，随后重新计分。早期导出未在环境中写入主机名，使用 `--host-log` 指定原有启动日志，首行为实际主机名。缺少同机证据的 FreeSurfer 记录不计算倍率。

[源码和权重校验表](source_manifest.json)对应基于 `9b02ad2e` 的五份分阶段冻结源码。v1 开通刚体 CUDA，v2 增加 WMH 全视野分块，v3 完成普通字典小矩阵 CUDA 优化，v4 加入混合回归，v5 提供 WMH 卷积精度开关并复核五路输出。各次测量的全源码树与标准脚本哈希由实际导出复验。v5 的 CUDA 测试 185 项通过，纯 CPU 环境 109 项通过、76 项跳过。

跨机初测保留 [WMH TF32](wmh-cross.json)、[WMH FP32](wmh-fp32-cross.json)、[刚体 CUDA](rigid-cross.json) 和 [刚体混合](hybrid-cross.json)。存档 FreeSurfer 8.2.0 CentOS 7 CPU 的中位时间为 WMH 305.137 秒、刚体 47.415 秒。这些结果与同机表共享同一批 FNIT 输出和时钟，两批独立 CPU 参考的各项数值评分逐例相同。
