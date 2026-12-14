# 扩散成像的同输入复验

本次从 `d230979a` 开始。先固定原始输入、模型参数、线程和产物，再分别运行当时的 main 与本次实现。完整函数计时从已加载模块开始，包含读取、计算、写出和 CUDA 同步，首次 JIT 也在计时内。单次配对使用同一块 H200，四个 CPU 核，PyTorch 允许 TF32，CUDA 分配器限制为 20,000,000,000 字节。首人先测基线，次人反向。原版 GPU 数值来自此前在另一台 H200 上保存的同输入独立回执，仅用于核对精度。原版秒数保留为历史记录，不计算跨机加速比。

## 实测范围

* BEDPOSTX 使用 ds000114 的 71 帧单壳数据、固定脑掩膜、两个纤维、模型 1、200 步预热加 200 步采样，每 10 步保留一个样本，随机种子 8665904。比较两份输出的 13 个 NIfTI 的 SHA-256，另在同一掩膜上对照官方 `xfibres_gpu` 的 f1、f2 和阈值 0.1 的支持区域。该优化只覆盖大体积后验文件写入。短链第二纤维精度仍然有限。
* dMRI 使用 ds003138 首人的 117 帧归档 FNIT 流程结果。TBSS 共 22 份 NIfTI，包含四个配准相关产物、标准空间九图和骨架九图。MMORF 只计算标准空间九图的写出。基线和新实现都从同一组已载入的 NIfTI 数据开始，读取及 SHA-256 校验在计时之外。该测试不重新配准，不改变此前两分支的原版精度结论。

### BEDPOSTX 整个函数

| ds000114 被试 | 体素数 | 基线秒 | 新版秒 | 官方 GPU 归档秒 | f1 r | f2 r | f2 MAE | f2 支持 Dice |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 01 | 159,592 | 104.87 | 24.32 | 28.55 | 0.94375 | 0.44724 | 0.02560 | 0.37412 |
| 02 | 182,742 | 169.11 | 182.77 | 22.44 | 0.95908 | 0.61729 | 0.03189 | 0.55313 |

两人各 13 个 NIfTI 的字节哈希全部保持一致，表中精度同时适用于这两版 FNIT。官方参考使用同一组输入，单独运行拆分、GPU 拟合和合并。两次整例在共享服务器上用时变化方向相反，第二人还慢了 13.66 秒，因此只把压缩单项的收益归于本次改动。

### 单独验证压缩开销

在同一台服务器上，用四个可用 CPU 核按串行、并发、并发、串行的顺序复测。BEDPOSTX 从本次第 1 人全脑后验还原脑内样本，再按原网格回填。dMRI 保持原有九图顺序和头信息。每轮都生成新文件并逐个核对，所有压缩文件均与同一试验的串行输出逐字节一致。下表为两次的平均值。

| 阶段 | 文件数 | 串行秒 | 并发秒 | 阶段加速比 |
| --- | ---: | ---: | ---: | ---: |
| BEDPOSTX 全部合并样本 | 6 | 4.218 | 2.712 | 1.56× |
| TBSS 压缩写出 | 22 | 5.017 | 2.264 | 2.22× |
| MMORF 标准图压缩写出 | 9 | 2.428 | 0.836 | 2.90× |

压缩试验的时间不能代表整个链路。每个写入线程持有独立影像。BEDPOSTX 最多使用三个线程，合并后验所需的稠密数组超过 512 MiB 预算时自动减少并发，单个文件超过预算时串行。dMRI 最多用四个线程，共享头对象时串行。两项都尊重 PyTorch 线程数上限，失败会传递给调用者。

## 复验

以下路径由实验者提供。两个源码目录必须对应独立快照的 `src`。官方参考仅供离线评分，保留原始输入清单及参考回执。输出路径必须为空的新目录。所有脚本从仓库根目录执行。

```bash
tools=validation/opt1628/dwi
# 在已预约的单块 H200 上，测量双纤维全脑短链
python "$tools/measure.py" bedpostx "$bedpostx_input" "$new_output/bed" \
  --base "$baseline_src" --edited "$candidate_src"
# 参考目录含 paired.json 与 native/，输入的上一级含 inputs.json
python "$tools/score.py" "$new_output/bed" "$bedpostx_reference" "$bedpostx_input" \
  > "$new_output/bed/paired.json"
python "$tools/write_posterior.py" "$new_output/bed" "$new_output/posterior"
# 分别传入 TBSS 和 MMORF 的 registration 目录
PYTHONPATH="$candidate_src" python "$tools/write_maps.py" \
  "$tbss_registration" "$mmorf_registration" "$new_output/maps"
```

`measure.py` 用 `--reverse` 交换候选和基线的启动次序。`score.py` 检查输入、输出 SHA-256 及网格，并报告回执之外的差异文件。结果见[脱敏实测记录](results.json)，其中 `seconds` 为秒，`allocated` 与 `reserved` 为 PyTorch 报告的峰值字节数。

## EDDY 的壳间配准

保留原有双向采样、有效点顺序、互信息量化及单纯形搜索。CUDA 上对连续 float32 输入融合 256×256 直方图的分箱、双线性权重和四个相邻箱的累加。各点权重仍分步计算，关闭乘加融合，使用 float64 原子累加。原子加的顺序可能变化，不能据此保证任意新数据逐比特相同。缺少 Triton、启用严格确定性模式或不满足输入条件时，沿用原有 PyTorch 直方图。

采用 ds003138 另四人组中的前两人作为开发复验，数据为双壳 52 帧，固定两轮、平滑宽度 4 和 0 毫米、无 TOPUP、初始随机种子 12345，对照此前同输入的官方 GPU 结果。每人核对九份文件，包含校正图、运动和梯度文件及所有异常图与报告。带有时间的 QC 元数据单独留档。

| 编号 | 基线秒 | 新版秒 | 官方 GPU 归档秒 | SHA 相同 | 脑内 r | MAE | TP / FP / FN | 阳性 Dice |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 23.180 | 21.008 | 885.216 | 9/9 | 0.996195 | 1.799674 | 11 / 8 / 0 | 0.73333 |
| 2 | 118.446 | 57.985 | 667.617 | 9/9 | 0.999746 | 0.605606 | 3 / 8 / 0 | 0.42857 |

两人共 7,072 个帧与切片组合。读取双方带符号的标准化残差 Z 值，逐项用 Z < −4 重建判定，两端均与各自的异常表完全一致。以官方为准，两人的 16 个误检有 15 个出现在 b≈1000 壳，分别为 7 个和 8 个。对应官方 Z 范围为 -3.689 至 -2.264，FNIT 为 -10.154 至 -6.664。剩余一例在 b≈2000 壳，官方约 −3.80，FNIT 约 −4.22。前 15 个误检的残差差异较大。当前证据无法确定源于预测、有效掩膜还是统计尺度。原版归档记录了二值异常表的哈希，本次另外记录 Z 值文件哈希并核验二值重建。脱敏实测记录中的 slice1、slice2 逐项给出从零起算的帧号、切片号、b 值和双方 Z 值。

优化没有改变原有的异常判定。这里的复验未覆盖有 TOPUP 的 117 帧整链。GPU 为共享资源，个别调用受其他负载和首次编译影响，不能从两次整例计时外推到整个队列。

另取第 1 人掩膜内的 162,517 个实际体素，用原始 b0 均值与 b≈1000 壳均值配对，单位权重，单独复验直方图。预热后按基线、新版、新版、基线顺序各构建 100 次。平均每次从 0.5299 毫秒变为 0.0272 毫秒，首轮直方图最大绝对差 0。该计时不包含重采样或整轮优化。

```bash
# 输入目录内含 dwi.nii、mask.nii、acqparams.txt、index.txt、bvec 与 bval
python "$tools/measure.py" eddy "$eddy_input" "$new_output/eddy" --base "$baseline_src" --edited "$candidate_src"
# 参考目录含 reference.json 和 native.*，在测量完成后离线核验
python "$tools/score.py" "$new_output/eddy" "$eddy_reference" "$eddy_input" > "$new_output/eddy/paired.json"
python "$tools/disagreements.py" "$new_output/eddy" "$eddy_reference" "$eddy_input" > "$new_output/eddy/disagreements.json"
PYTHONPATH="$candidate_src" python "$tools/histogram.py" "$eddy_input" "$new_output/histogram.json"
```
