# 117 帧三壳 EDDY 的离群检测与壳间配准

[函数说明](../../../docs/eddy/README.md) · [逐人结果和校验摘要](paired.json) · [固定十人原始队列](../../standard/pipeline117/README.md) · [原版命令](../../../docs/eddy/README.md#4-原软件调用)

2026 年 12 月 14 日在共享 H200 上对照 [0335bcab](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/tree/0335bcabd9c45fe3df6dda20474d081866424977)，使用 OpenNeuro [ds003138 v1.0.1](https://doi.org/10.18112/openneuro.ds003138.v1.0.1) 的 ses-1。第 6、7 人用于定位问题，第 2、8 人用[修正后的 b0 选择](../../topup/b0_h200.md)复核。全部来自已有队列。结果衡量对 FSL EDDY-CUDA 2602.0 的一致性。每人固定上游输入，仅重跑 EDDY，未重测张量、NODDI、TBSS 或 MMORF。

## 结果

左值为旧版，右值为修复版。在 FSL 的脑掩膜内汇总所有 117 帧。TP、FP、FN 按帧与切片组合计数。末列按影像原始信号单位统计绝对值大于 1000 的采样点，仅用于诊断本组数据。算法未设置该强度阈值。

| 编号 | 脑内体素 | Pearson r | MAE | TP/FP/FN | 超过 1000 |
|---|---:|---:|---:|---:|---:|
| 02 | 218,247 | 0.999124 → 0.998672 | 0.7256 → 1.0064 | 7/36/0 → 7/0/0 | 0 → 0 |
| 06 | 168,656 | 0.998538 → 0.998907 | 0.9120 → 0.7256 | 4/30/2 → 5/1/1 | 0 → 0 |
| 07 | 203,372 | 0.655494 → 0.999343 | 3.0205 → 0.7068 | 13/83/2 → 14/2/1 | 877 → 0 |
| 08 | 169,301 | 0.998176 → 0.997876 | 1.1381 → 1.2551 | 19/57/1 → 20/1/0 | 0 → 0 |

合并四人后，切片误报从 206 降至 4，漏报从 5 降至 2，按 TP、FP、FN 计算的阳性 Dice 从 0.2896 提高到 0.9388。逐人等权平均 MAE 从 1.4490 降至 0.9235。**并非每项指标都改善**。第 2、8 人误报减少，最大绝对误差也更小，但两人的脑内 MAE 都增加，相关系数略降。逐人结果保留了这项差异。

![同一帧同一层的 FSL、新旧 FNIT 和误差](case07.png)

第 7 人原版脑掩膜内，旧版误差最大值位于第 5 帧、第 16 层，编号从零开始。该点绝对误差从 53,195.37 降至 23.59。前三列共用显示窗，后两列按 log(1 + 绝对误差) 显示。新图在全掩膜内的最大绝对误差为 157.60。

## 改动的选择依据

- 在迭代判异、最终复核和替换三处统一排除逆位移场 Jacobian 小于等于 0 或大于 3 的预测。旧版会把局部放大的预测值写回被标记的切片。第 7 人仅加此限制时，异常信号点从 877 减至 299，仍然异常。
- 有 TOPUP 时，按扩散壳分别估计残差分布，减少同一位置跨多帧被反复替换的现象。使用原先的 1 mm、1° 初始步长时，第 7 人恢复，但第 6 人在早期试验中的 MAE 为 1.658。对壳间均值的局部刚体配准改用 0.5 mm、0.5° 初始单纯形，保留六自由度、目标函数、迭代上限和停止条件。
- 无 TOPUP 时保留运动拟合期间合并统计、末轮分壳、壳间配准初始步长 1 mm 和 1°。额外检查[独立四人组](../independent_1213/README.md)的第 3、4 人，各 52 帧、两轮。与该组已归档的 FNIT 输出逐文件比较，两份校正图和 16 份数值或文本文件内容均相同，QC 元数据单列。

## 分步计时

| 编号 | 旧版 API 秒 | 修复版 API 秒 | 旧 / 新 | 旧版求解秒 | 修复版求解秒 |
|---|---:|---:|---:|---:|---:|
| 02 | 201.15 | 213.81 | 0.941× | 181.77 | 194.09 |
| 06 | 119.44 | 116.06 | 1.029× | 99.80 | 96.44 |
| 07 | 238.16 | 204.83 | 1.163× | 217.75 | 183.90 |
| 08 | 193.55 | 185.61 | 1.043× | 173.37 | 165.95 |

API 中位用时分别为 197.35 和 195.22 秒。逐人时间比的中位数为 1.036×，3/4 次用时缩短。每人两个版本在同一张卡上依次运行。第 2、6 人先跑旧版，第 7、8 人先跑新版。每版独立 Python 进程，无预热，计首次 API 调用至结果写盘并同步，不含 Python 进程启动、准备上游、排队及评分。求解时间由 QC 的 `elapsed_seconds` 记录。第 2 人多用 12.66 秒。共享机器负载会影响单次结果，不能据此保证提速。第 6、7 人另有不同卡或不同环境的初测，均与同卡复测的校正图 SHA-256 相同，初测耗时只在 JSON 中记录。

## 复现

按[三壳流程](../../standard/pipeline117/README.md)取得同一人的原始输入、FNIT 上游产物和独立原版参考。每个版本使用相同输入和独立空目录。复测在 Linux 使用 4 个主机线程、PyTorch 2.10、TF32 和单进程 20 GB 显存上限，按进程禁用透明大页。第 2、8 人用 AP 索引 21，第 6、7 人用 0。示例使用第 7 人。

```python
from pathlib import Path
from time import perf_counter
import torch
from fnit import FNIT_eddy

raw_directory = Path("/data/case07/raw")  # AP 影像与方向表
preprocessing = Path("/data/case07/result")  # 两个版本共用的 TOPUP 和脑掩膜
output_directory = Path("/data/retest/candidate")  # 旧版改用 baseline
output_directory.mkdir(parents=True, exist_ok=False)
torch.set_num_threads(4)
torch.cuda.set_device(0)
torch.cuda.set_per_process_memory_fraction(20e9 / torch.cuda.get_device_properties(0).total_memory)
torch.cuda.synchronize()
started = perf_counter()
result = FNIT_eddy(device="cuda:0").run(
    imain=raw_directory / "AP.nii.gz",
    bvals=raw_directory / "AP.bval",
    bvecs=raw_directory / "AP.bvec",
    mask=preprocessing / "eddy/nodif_brain_mask.nii.gz",
    acqp=preprocessing / "topup/acqparams.txt",
    index=preprocessing / "eddy/eddy_index.txt",
    topup=preprocessing / "topup/fieldmap_out",  # 系数与运动文件的共同前缀
    ref_scan_no=0, gp_seed=12345,
    out=output_directory / "data",
)
torch.cuda.synchronize()
print(perf_counter() - started, result.qc["outlier_check"])
```

在本版仓库根目录下用项目 Conda 环境（Python 3.11 或更新）评分。三个目录均应有 `data.nii.gz` 和 `data.eddy_outlier_map`。参考目录还需原版 `nodif_brain_mask.nii.gz`。

```bash
script_directory=validation/eddy/topup117
reference_directory=/data/case07/reference/eddy
baseline_directory=/data/retest/baseline
candidate_directory=/data/retest/candidate
python "$script_directory/score.py" --reference "$reference_directory" --baseline "$baseline_directory" --candidate "$candidate_directory"
python "$script_directory/compare_figure.py" --reference "$reference_directory" --baseline "$baseline_directory" --candidate "$candidate_directory" --out /data/retest/case07.png
```
