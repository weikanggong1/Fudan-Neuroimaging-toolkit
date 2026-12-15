# 怎样比较 iFOD2/ACT 的速度和精度

[追踪接口](TRACKING_OPERATORS.md) · [完整连接组流程](README.md) · [独立追踪的十人结果](../../validation/standard/expanded/connectome117/independent/README.md)

## 1. 计算路径

FNIT 的 PyTorch 追踪直接读取内存中的白质 FOD、五组织概率图和灰白质交界权重。批量采样时，已找到有效方向的点无需继续尝试。接受的流线与对应播种点一起返回。后续步骤直接读取路径、实际步长和端点，省去为追踪器暂存三张影像和读回轨迹的开销。

主要优化集中在三个位置。

- 每步只为仍在传播的流线校准方向概率。已终止的路径不再参与下一步的校准。
- 只有尚未接受候选方向的流线进入下一轮拒绝采样。每步最多尝试 1,000 个方向，仍选首个满足条件的方向。
- 对只需单向追踪的皮层播种点跳过反向传播。需要双向追踪时，只对前向有效的路径继续计算。

```mermaid
flowchart LR
    INPUT[相同的校正 DWI 和解剖输入] --> FN[FNIT 建模]
    INPUT --> REF[MRtrix3 独立建模]
    FN --> PT[PyTorch iFOD2 与 ACT]
    REF --> OFF[tckgen]
    PT --> A[FNIT 自有流线和四类矩阵]
    OFF --> B[原版流线和四类矩阵]
    A --> CMP[逐人比较速度与连接边]
    B --> CMP
```

### 体素拟合与追踪的实现

MSMT-CSD 的每个体素独立求解 47 个系数。优化前，内层循环即使只剩几个体素要移除负乘子，仍会为整批体素求解。现在程序保留未完成体素的有序索引，每次只为这些行构造约束矩阵、求解和回填。矩阵、投影、乘子和线性求解仍为 float64，输出系数为 float32。参数 `batch_size=None` 时，显存总量至少 20 GB 的 CUDA 设备每批最多处理 16,384 个体素，较小的 GPU 与 CPU 使用 4,096。直接调用 `fit_mrtrix_msmt_csd` 时可以显式传入正整数控制批量。

每个追踪批次最多接受 16,384 个播种尝试。方向取自归一化的三维标准正态向量，在单位球面上均匀分布。仅对仍在生长的轨迹估计方向采样上界，已终止的行不再求值。拒绝采样保留每行第一个通过的方向，未通过时扩大下一组候选，每段累计不超过 1,000 次尝试。单向轨迹和前向已失败的轨迹不做反向传播。随后按种子顺序压紧有效顶点，再交给 SIFT2 和精准 FA 采样。

## 2. 在 Python 中单独测量追踪时间

设三张输入图像已在同一 RAS 毫米坐标系。以下例子将影像读入、设备传输和流线生成一起计时。计时前后都同步 CUDA。若在完整流程内部计时，上游已生成张量，输入准备开销不同。

```python
from time import perf_counter
import torch
from fnit.connectome import probabilistic_tractography

tracking_device = torch.device("cuda:0")
torch.cuda.synchronize(tracking_device)
torch.cuda.reset_peak_memory_stats(tracking_device)
start_seconds = perf_counter()
tracking_result = probabilistic_tractography(
    wm_sh="wm_norm.nii",              # 白质 FOD，形状 [Xf,Yf,Zf,45]
    five_tissue="five_dwi.nii",       # 组织概率，形状 [Xa,Ya,Za,5]
    gmwmi="gmwmi_dwi.nii",            # 播种权重，形状 [Xa,Ya,Za]
    device=tracking_device,            # 指定追踪设备
    n_seeds=10_000,                    # 以尝试次数固定工作量
    seed=0,                            # 固定本次追踪的随机种子
)
torch.cuda.synchronize(tracking_device)
elapsed_seconds = perf_counter() - start_seconds
peak_allocated_gb = torch.cuda.max_memory_allocated(tracking_device) / 1e9
print(elapsed_seconds, peak_allocated_gb, len(tracking_result.paths))
```

完整参数、张量版本与输出字段见[组件手册](TRACKING_OPERATORS.md#2-python-调用输入与输出)。`max_memory_allocated` 只统计 PyTorch 分配器记录的张量峰值。统计整条流程时，在进入连接组处理前重置计数器。

## 3. 命令行与整条流程

```bash
FNIT_UKBconnectomePipeline \
  --dwi corrected_dwi.nii.gz --bvals dwi.bval --bvecs rotated.bvec \
  --t1 brain.nii --t1-segmentation parc.nii --atlas-dwi atlas.nii \
  --dwi-to-t1-world dwi_to_t1_ras.txt \
  --brain-mask brain_mask.nii.gz --response-mask brain_mask.nii.gz \
  --n-seeds 10000 --seed 0 --device cuda:0 --output-dir results/sub-01
```

该命令从已校正 DWI 和已有 T1 分区开始，生成计数、SIFT2 权重和、加权平均长度、加权平均 FA 四种矩阵。用空的输出目录测试完整计算，换图谱时的[缓存复用耗时](checkpoints.md)单列。命令行启动还会引入 Python 解释器、模块加载和文件写出的开销。

## 4. 独立原软件对照

下面的命令在独立的 MRtrix3 环境中使用参考端计算的图像。完整建模及矩阵命令见[参考脚本](../../validation/standard/expanded/connectome117/reference.py)。

```bash
MRTRIX_RNG_SEED=0 MRTRIX_CONFIGFILE=/dev/null \
  tckgen wm_norm.nii reference_tracks.tck \
  -algorithm iFOD2 -seed_gmwmi gmwmi_dwi.nii -act five_dwi.nii \
  -seeds 10000 -select 0 -maxlength 250 -angle 45 \
  -cutoff 0.1 -samples 3 -power 0.5 -nthreads 1 \
  -config RealignTransform false -config NIfTIUseSform true \
  -config NIfTIAutoLoadJSON false -config TckgenEarlyExit false
```

两端均以 10,000 次播种为预算，保留全部接受流线。PyTorch 与原版随机数序列不同，接受数和轨迹往往会有差异。改变参考端的种子并保持其余输入不变，可观察原版本身的抽样波动。

## 5. 如何读十人结果

[本版报告](../../validation/standard/expanded/connectome117/independent/README.md)使用 ds003138 的 10 人数据，每人有 117 帧和 84 个节点。查看速度时，先区分整条流程与追踪阶段。每人的加速比为原版秒数除以 FNIT 秒数，再取十人的中位数。总时间已含追踪阶段。[FNIT 计时脚本](../../validation/standard/expanded/connectome117/independent/run.py)在 GPU 同步后记录每个阶段的起止时间，API 调用和四张矩阵的 CSV 写出共同计入总时间。参考端单项计时还包含命令启动和中间文件读写。

| 指标 | 解释 |
|---|---|
| 接受流线数 | 观察相同播种预算下的实际产出。只统计两端都分配成功的流线时，数量还会受图谱覆盖和搜索半径影响。 |
| 连接边支持集 Dice | 计算两端共同存在的边数的两倍，除以两端各自存在的边数之和。计数按正计数定义，加权矩阵按正 SIFT2 权重和定义。 |
| 非对角上三角相关系数 | 每人 3,486 个可能的无向连接。两端共同为零的连接也参与，因此还需看至少一端有连接的边。 |
| 共同连接的绝对误差 | 只在两端都有连接的边上比较。平均长度的单位为毫米，平均 FA 无量纲。这项误差需结合支持集 Dice 判断。 |

![十人独立追踪结果](../../validation/standard/expanded/connectome117/independent/agreement.png)

若要将随机追踪的影响和下游数值误差分开，可查阅[固定同一批流线的对照](../../validation/standard/expanded/connectome117/README.md)。该测试中，3,211 条非零非对角连接的流线数完全一致，FBC 相关系数中位数为 0.9999944。这一数值只适用于共用流线的下游计算。

## 6. 版本变化

| 日期 | 变化与结果 |
|---|---|
| 2026-12-15 | 当前 PyTorch iFOD2/ACT 版本独立生成轨迹并保留播种点。[十人连续计算](../../validation/standard/expanded/connectome117/independent/README.md) |
| 2026-12-15 | 校正响应函数中扩散壳均值及阈值舍入，九类掩膜的计数一致项从 83/90 提高到 90/90。[复验](../../validation/standard/expanded/connectome117/THRESHOLD_RECHECK.md) |
| 2026-10-09 | 旧版 CPU 追踪的输入、设备、实现与本次不同。[历史记录](../../validation/connectome/native_tracking_20261009/README.md) |

## 7. 参考资料

- [FNIT 追踪源码](../../src/fnit/connectome/tracking.py)与[矩阵构建源码](../../src/fnit/connectome/assignment.py)。
- [MRtrix3 3.0.4 的 tckgen](https://github.com/MRtrix3/mrtrix3/blob/3.0.4/cmd/tckgen.cpp)、[iFOD2 算法及 ACT 和 SIFT2 论文](TRACKING_OPERATORS.md#7-原实现与参考文献)。
