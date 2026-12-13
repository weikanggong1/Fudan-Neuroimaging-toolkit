# FNIT_invwarp

> 统一 Python 入口：[`FNIT_invwarp`](../API_REFERENCE.md)，从 `fnit` 导入。下文配置、结果类型和细分算子保留高级兼容接口。

| 项目 | 内容 |
|---|---|
| 输入 | 3D反场参考网格、前向dense场或FNIRT系数 |
| 输出 | 定义在原始网格、指向标准空间的三通道反场 |
| 对应原软件 | FSL invwarp；absolute输出另加convertwarp |
| Python / CLI | TorchInvWarp / fnit invwarp、fnit-invwarp |
| CPU / GPU | CPU或CUDA；FP64几何/求逆、FP32保存 |

## 1. 功能简介

`TorchInvWarp` 将一个 FSL pull 场求逆，并在指定原始影像网格上保存反场。例如，DWI→MNI 的场定义在 MNI 网格、指向 DWI；求逆后的 MNI→DWI 场定义在 DWI 网格、指向 MNI。反场可交给 `TorchApplyWarp`，将标准空间掩膜或标量图重采样到个体空间。

支持 FSL dense 相对/绝对场及 intent-2007 FNIRT 三次样条系数。计算使用 PyTorch；生产 API 不启动 FSL。先估计全局仿射。对于稠密场，程序在完整网格上核对输入是否与一个仿射变换一致。满足条件时直接计算反矩阵，其他情况继续用固定点法，包括所有 FNIRT 三次样条系数。几何和拟合使用 float64，稠密输入与保存的 NIfTI 保留 float32 存储精度。

## 2. Python 调用

```python
from fnit import TorchInvWarp

native_reference_path = "/absolute/path/native_T1w.nii.gz"  # 输入：决定反场的完整 3D 网格
forward_warp_path = "/absolute/path/T1w_to_MNI_coeff.nii.gz"  # 输入：MNI 网格上的前向 pull 场/系数
inverse_warp_path = "/absolute/path/MNI_to_T1w_warp.nii.gz"  # 输出：native 网格上的反场

inverse_result = TorchInvWarp(device="cuda:0").run(
    reference=native_reference_path,
    warp=forward_warp_path,
    output=inverse_warp_path,
    warp_convention="auto",  # FNIRT 系数自动解释为相对位移；dense 场建议显式指定
    output_convention="relative",  # 保存相对位移，单位为 FSL scaled-mm
    iterations=30,  # 固定点修正的最大次数
    tolerance_mm=0.01,  # 全网格修正分量的最大绝对值小于该值时提前停止
)
print(inverse_result.image.shape, inverse_result.valid_fraction, inverse_result.qc)
```

仅计算、不保存时调用 `TorchInvWarp(...)(reference, warp, ...)`；也可 `from fnit.invwarp import invwarp`，再用 `invwarp(reference, warp, device="cpu", ...)` 调用同样的函数接口。

### 输入参数

| 参数 | 必需 | 类型 | 默认值 | 含义 |
|---|---|---|---|---|
| `device` | 否 | str / torch.device / None | `'cpu'` | 计算设备；显式 CUDA 不可用时报错。 |
| `reference` | 是 | 路径 / NIfTI / None | 无 | 参考图；决定输出空间、shape、affine。 |
| `warp` | 是 | 路径 / NIfTI | 无 | FSL dense 场或 intent-2007 FNIRT 系数。 |
| `warp_convention` | 否 | str | `'auto'` | auto/relative/absolute；系数由 intent 解释。 |
| `output_convention` | 否 | str | `'relative'` | relative位移或absolute pull坐标，单位 FSL scaled-mm。 |
| `iterations` | 否 | int | `30` | 固定点修正最大次数，正整数。 |
| `tolerance_mm` | 否 | float | `0.01` | 最大修正分量停止阈值，正有限数，mm。 |
| `output` | 是 | 路径 / None | 无 | 输出文件或前缀；父目录按接口创建。 |

### 输出

```text
/data/
└── MNI_to_T1w_warp.nii.gz
```

结果为 `WarpFieldResult`：

| 字段 | 输出结构与含义 |
|---|---|
| `image` | float32 NIfTI，shape=`reference.shape + (3,)`；affine、qform、sform 沿用 reference。相对场 intent=2006，绝对场 intent=0。 |
| `valid_fraction` | 全输出网格中，最终采样坐标落在前向场有效网格内的比例。 |
| `qc` | 设备、输入和输出约定、最大次数 `iterations`、实际次数 `iterations_used`、收敛标记 `converged`、停止阈值及场内残差中位数。解析路径另含 `solver` 和 `max_affine_fit_error_mm`。 |

### 求逆方法和场外行为

- **仿射稠密场。** 稀疏采样只能排除候选。随后用三个体素轴的中心化边际均值，在所有体素上拟合三分量位移或绝对坐标。按分量核对最大残差不超过该分量的最大绝对值乘以 float32 机器精度。还要求拟合矩阵的行列式大于 10⁻⁸，逆坐标修正上界小于 `min(tolerance_mm, 0.0001)` mm，且依据残差上界和体素大小计算的局部变化界小于 1。三个空间轴都须至少有两个采样点。
- **通过核对时**，用反矩阵计算参考网格上的每个输出点，包括原场以外的位置。`qc["solver"]` 为 `"analytic_affine"`，`iterations_used` 为 0，`converged` 为真。`max_affine_fit_error_mm` 是原场所有体素、三个分量的最大拟合绝对差。仍从原始场插值以计算场内残差。无有效采样点时，`median_residual_mm_in_field` 为 `None`。
- **其余输入**使用原固定点法，场外采样仍取边界值。全局仿射奇异时保留原报错。大形变或局部折叠可能使修正量达不到停止阈值。场外外推只表示几何延伸，不能作为有效解剖覆盖。

### 输入数据格式

reference为3D原始空间影像；warp为目标网格上的(X,Y,Z,3)场或intent-2007系数。两个输入可为路径或nibabel对象。矩阵/场使用FSL scaled-mm；反场定义在reference网格，指向前向场的目标空间。

### 只计算及绝对输出

```python
from fnit.invwarp import invwarp

native_reference_path = "/data/native_T1w.nii.gz"  # 反场目标网格
forward_coefficient_path = "/data/T1w_to_MNI_coeff.nii.gz"  # 前向FNIRT系数
absolute_inverse_output_path = "/data/MNI_to_T1w_absolute.nii.gz"  # 绝对pull坐标
absolute_inverse_result = invwarp(
    reference=native_reference_path, warp=forward_coefficient_path,
    device="cpu", output_convention="absolute",  # 只计算，不自动保存
    iterations=30, tolerance_mm=0.01,
)
absolute_inverse_result.save(absolute_inverse_output_path)  # 明确保存请求
```

对系数输入，warp_convention不改变其相对位移解释；只有输出约定改变保存值。absolute仍是FSL scaled-mm，不是scanner RAS。

### 检查求逆结果

固定点路径的 `converged` 表示修正步达到停止阈值，`valid_fraction` 反映前向场的有效覆盖。两者都不能替代解剖配准评估。

- 对标准掩膜回个体空间，下一步以native参考网格调用ApplyWarp并使用nearest。
- 对连续图，选择与实际分析一致的插值并保留同一反场。
- 大变形或折叠输入可能不收敛；iterations_used、场内残差和有效覆盖应一起保留。
- Python保存会替换同名文件；命令行默认保护已有文件。

## 3. 命令行调用

```bash
# --ref：反场的完整 native 输出网格；--warp：前向 pull 场或 FNIRT 系数。
# --rel：dense 输入及输出均使用相对位移；--out：保存 4D 反场。
# --niter：FNIT 固定点修正最大次数；--device：运行设备。
fnit invwarp --ref /absolute/path/native_T1w.nii.gz \
  --warp /absolute/path/T1w_to_MNI_coeff.nii.gz \
  --out /absolute/path/MNI_to_T1w_warp.nii.gz \
  --rel --niter 30 --device cpu
```

独立入口 `fnit-invwarp` 接受相同参数。省略 `--rel/--abs` 时输入约定为 `auto`、输出为 relative；`--abs` 选择 absolute dense 输入和输出，系数输入仍按 relative 解释。`--overwrite` 允许替换已有输出；CLI 只暴露默认 `tolerance_mm=0.01`，需要更改阈值或混合输入/输出约定时用 Python。

| CLI 参数 | Python 参数 | 含义 |
|---|---|---|
| `--ref / --warp / --out` | `reference / warp / output` | 参考/前向场/保存路径 |
| `--rel / --abs` | `warp_convention / output_convention` | dense输入和输出同约定 |
| `--niter` | `iterations` | 最大修正次数；CLI不暴露tolerance_mm |
| `--device / --overwrite` | `device / 写盘策略` | 设备与覆盖 |

## 4. 原软件调用

```bash
# FSL 仅用于独立 benchmark：保持相同前向场及输出网格。
invwarp --ref=/absolute/path/native_T1w.nii.gz \
  --warp=/absolute/path/T1w_to_MNI_coeff.nii.gz \
  --out=/absolute/path/fsl_MNI_to_T1w_warp.nii.gz --rel
```

2026-10-04 在 CPU评测节点 实测的 FSL 6.0.7.4 `invwarp` 不接受 `--niter`，也没有显式 CPU 线程选项；FNIT 的 `--niter` 只控制自己的固定点求解。官方 benchmark 保留原程序内部默认停止设置。双方使用相同 CPU 亲和性和线程上限，实际 CPU 利用率另列；不能称原程序实际使用了 8 线程。

FSL 使用其原生求逆算法和 Jacobian 约束；FNIT 尚未提供 `regularise/jmin/jmax/noconstraint` 对应选项。现场 FSL 6.0.7.4 的 `--rel/--abs` 指定 dense 输入约定，保存的反场始终为 relative；系数输入忽略 dense 约定。部分官方网页将这些 flag 描述为输入与输出约定，本页采用实际源码和输出验证的行为。

需要 absolute 输出时，原版参照追加以下转换，两个完整进程及读写均计时；absolute 输入、relative 输出直接使用 `invwarp --abs`。相同输入和输出契约不表示两套求解器数值等价。

```bash
# invwarp 先保存 relative 反场；明确转换为 absolute 输出。
convertwarp --ref=/absolute/path/native_T1w.nii.gz \
  --warp1=/absolute/path/fsl_MNI_to_T1w_warp.nii.gz \
  --out=/absolute/path/fsl_MNI_to_T1w_absolute.nii.gz --rel --absout
```

## 5. 最新精度和运行时间

### 2026-12-13　H200 与 FSL 对照

[标准队列](../../validation/standard/README.md)取 OpenNeuro ds000114 v1.0.2 中的 10 人。原先的迭代求逆在场外沿用边缘位移，而 FSL 默认按仿射延伸。两种算法在原始场覆盖范围内的平均差为 0.00000473 mm，约 99.9984% 的累计位移差来自场外。此次修正只在逐体素确认仿射关系后启用，同时调整写出前的内存布局，使连续存储方向与 NIfTI 的 x 轴一致。

完整命令和逐版计时方式见[配对复测说明](../../validation/fast_invwarp_20261213/REPRODUCE.md)。只测 InvWarp 时，先准备数据和原版回执，再运行下列命令。

```bash
# BENCH 是验证脚本目录，DATA 是标准运行的分批视图。
# REFERENCE 是独立 FSL 回执目录，OUT 是评估父目录。
# 首次调用后再测三次。追加 --subjects 6 可单独评估第 6 人。
python "$BENCH/bench_pair.py" --data "$DATA" --reference "$REFERENCE" \
    --task inv --device cuda:0 --repeat 3 --out "$OUT/inverse"
```

各人的 b0 和 BOLD 均取自同一次访视。将两者 NIfTI 头定义的几何关系写为 BOLD 网格上的相对位移场，以 b0 为反场输出网格。FNIT 与 FSL 均写未压缩 NIfTI。每人首轮单独报告，之后三次取中位数，再汇总 10 人。FSL 为单次命令行计时，含启动、计算和保存。FNIT 计时包括 Python 调用和写盘，CUDA 在计时边界同步。速度比先按每人 FSL 秒数除以 FNIT 秒数，再取中位数。

| 10 人中位数 | [改动前](../../validation/fast_invwarp_20261213/inv-old.json) | [改动后](../../validation/fast_invwarp_20261213/inv-new.json) |
|---|---:|---:|
| FSL 完整命令 | 4.221 s | 4.221 s |
| FNIT 首轮完整调用 | 38.95 ms | 23.49 ms |
| FNIT 预热后调用，含读取和质控 | 13.70 ms | 15.13 ms |
| FNIT 预热后保存 | 25.06 ms | 8.03 ms |
| FNIT 预热后含保存 | 39.11 ms | 22.78 ms |
| FSL / FNIT，预热后含保存 | 106.01× | 204.54× |
| 全网格平均向量距离 | 0.206299 mm | 0.00000445 mm |
| 全网格向量距离 P99 | 2.109808 mm | 0.00000959 mm |
| 场外平均距离，汇总所有体素 | 0.942082 mm | 0.00000409 mm |
| 场内平均距离，汇总所有体素 | 0.00000473 mm | 0.00000455 mm |
| 10 人中最大的 PyTorch 分配峰值 | 0.894 GB | 0.549 GB |

仿射反场按 NIfTI 的顺序生成。写出前直接复用新分配的 float32 结果，并在同一次设备同步中读取有效比例和实测残差。本轮保存时间缩短了 68%，包含读取和质控的调用时间增加了 1.42 ms，完整调用速度为旧版的 1.72 倍。分步与完整时间分别取中位数，分步之和与完整时间略有差异。场内和场外分别有 11,624,891 和 3,710,533 个体素。以上数值只描述真实扫描的仿射几何转换。

### 同一进程交替复测仿射场

共享 H200 的实际耗时随负载波动。[前一轮仿射版本](../../validation/fast_invwarp_20261213/inv-initial.json)完整调用为 14.00 ms，配对加速比为 318.97×，与本轮全网格平均距离一致。为减少分开运行两版造成的影响，另在同一进程中对每个人交替运行两版 InvWarp。每轮调换先后顺序，每版首轮后保留三次，完整时间包含读取、计算、质控和保存。此轮只比较两个版本，沿用标准运行的 FSL 参考文件，不把其早期时钟与上表重新测量的时钟混用。

| 人员编号 | 旧版 ms | 新版 ms | 旧版 / 新版 |
|---|---:|---:|---:|
| 01 | 43.677 | 13.953 | 3.130× |
| 02 | 36.694 | 13.116 | 2.798× |
| 03 | 38.071 | 13.905 | 2.738× |
| 04 | 39.933 | 13.603 | 2.936× |
| 05 | 39.666 | 13.061 | 3.037× |
| 06 | 38.235 | 13.376 | 2.858× |
| 07 | 39.486 | 13.957 | 2.829× |
| 08 | 43.081 | 13.253 | 3.251× |
| 09 | 39.372 | 13.905 | 2.831× |
| 10 | 186.296 | 36.172 | 5.150× |
| 中位数 | 39.576 | 13.754 | 2.897× |

[逐例时间、评分、哈希及质控](assets/paired_affine_20261213.json)保留每次测量。第 10 人网格较大，保留在汇总中。可用[交替复测脚本](assets/paired_affine_20261213.py)独立复测。两版共享当前采样辅助函数，旧版 InvWarp 保留其原调用参数。完整检出对照使用上节的独立进程。

```bash
# 在当前候选版根目录运行。OLD 为可信的 760d6eea 检出根目录。
# DATA、OUT 沿用上节的输入视图和评估父目录。追加 --subjects 6 可单独测第 6 人。
export PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=4
python docs/invwarp/assets/paired_affine_20261213.py \
    --data "$DATA" --baseline "$OLD" --out "$OUT/paired"
```

### 独立非线性回归

另取上述 10 人的真实 BOLD，使用 FSL FNIRT 将第 1 帧配准到第 2–10 帧的均值。把原版输出的 10 份三次样条系数作为两端的共同输入，反场网格取第 1 帧。参考端命令为 `invwarp --ref=first.nii --warp=native_coeff.nii --out=native.nii`。FNIT 使用默认 30 次和 0.01 mm 阈值。CPU 和 GPU 各自交替运行两版 FNIT，首次调用后保留三次。下表用相同输入和设备逐人配对后汇总。

可通过[标准配准任务](../../validation/standard/registration.py)重建非线性输入。下例展示第 1 人，其他人替换为各自目录。参考端与 FNIT 分开运行，`native_coeff.nii` 和 `first.nii` 在两端共享。

```bash
# BIDS 为公开原始数据目录，OUT 为评估父目录。
python -m validation.standard.run --data "$BIDS" --out "$OUT/fnirt" \
    --function FNIT_fnirt --device cuda:0
case_dir="$OUT/fnirt/sub-01/FNIT_fnirt/1"
FSLOUTPUTTYPE=NIFTI invwarp --ref="$case_dir/first.nii" \
    --warp="$case_dir/native_coeff.nii" --out="$case_dir/fsl_inverse.nii"
fnit invwarp --ref "$case_dir/first.nii" --warp "$case_dir/native_coeff.nii" \
    --rel --device cuda:0 --out "$case_dir/fnit_inverse.nii"
```

| 10 份系数反场，中位数 | 改动前 | 改动后 |
|---|---:|---:|
| FSL 完整命令 | 793.17 ms | 793.17 ms |
| FNIT 4 线程 CPU，含保存 | 165.50 ms | 163.47 ms |
| FNIT H200，含读取和质控 | 14.17 ms | 11.07 ms |
| FNIT H200，保存 | 2.96 ms | 1.70 ms |
| FNIT H200，含保存 | 17.18 ms | 12.77 ms |
| FSL / FNIT H200，含保存 | 46.30× | 61.96× |

CUDA 迭代复用同一份采样输入。中间步骤只需要修正坐标，因此只在迭代结束后检查全部输出点的有效性，计算场内残差。反场以 float32 按 NIfTI 存储顺序传回 CPU，减少了数据传输和复制。H200 上完整调用速度为旧版的 1.35 倍。CPU 继续用原来的迭代和写盘方式。

[逐例输入和输出哈希、质控与计时](assets/coefficient_regression_20261213.json)显示，CPU 和 H200 各自的 10/10 份输出文件及质控值与改动前完全一致。对 FSL 的全网格平均向量距离中位数为 0.04596 mm，逐例 P99 的中位数为 0.31577 mm。全部体素中的最大差为 17.605 mm。10 例均达到 30 次上限，未满足全网格停止阈值。这里核对的是改动有无影响既有非线性输出，仍需单独处理局部大变形和折叠。

![第 1 人真实 b0 和 BOLD 参考图，以及反场与 FSL 的向量距离](assets/inverse_measured_20261213.png)

第 1 人的中央冠状面。第一行按 b0 网格显示仿射稠密场误差，旧版和新版色条上限分别为 3 mm 和 0.00001 mm。第二行按 BOLD 网格显示独立非线性系数回归，两版色条上限均为 0.30 mm。

### 历史 CPU 与 H100 对照

CPU prepared FP64 系数取样使用 fresh-base 两步加法，停止检查减少整卷临时数组；公开参数和 CUDA 运算保持既有路径。[实现范围、CPU评测节点 完整 1/8 核门槛及独立阶段时钟](CPU_ALLOCATION_20261004.md)记录全部文件、QC 和 30 次实际停止一致。CPU评测节点 新官方配对的完整进程中位数为 35.878/50.899 s（原版/FNIT，1 核）与 36.679/21.661 s（8 核）；单核目标仍未达到。

下表使用当时的 Inv/Convert/Apply/normalizer 源码。CPU 完整进程包含启动、导入和全量读写；完整 pair warmup 后保留三次交替配对，API 另做完整 warmup 和三次全量求逆及保存。

| CPU 上限 | FSL 完整进程中位数 | FNIT 完整进程中位数 | FNIT 热 API 中位数（含读写） |
|---|---:|---:|---:|
| 1 | 35.878 s | 50.899 s | 48.571 s |
| 8 | 36.679 s | 21.661 s | 18.441 s |

原版实际平均约一核，8 表示双方的资源上限；CPU1 仍慢于官方，CPU8 达本病例速度目标。脑掩膜内向量差 mean/median/p95/max 为 0.01723/0.01008/0.03361/7.31428 mm，全网格分量 max 为 7.02610 mm；两套求解器尚不数值等价。[正式记录](assets/cpu-allocation-v2-node8-official-20261004.public.json)保留全部重复、精度与源码核对。

| H100 完整操作，源 v28 | 起始 FNIT API 两组中位数 | v28 API 两组中位数 | 对应调用 peak allocation（B） |
|---|---:|---:|---:|
| 本例完整系数反场 | 4.298 / 4.094 s | 3.870 / 3.993 s | 1,275,725,824；16 次均相同。 |
| 同期 FNIRT 完整六层、三阶段 TBSS | 14.866 / 13.365 s | 14.854 / 14.102 s | warmup 3,564,715,520；测量 3,565,562,368；旧新对应调用相同。 |

[源 v28 H100 公报](../../validation/multimodal_cpu_20261004/gpu_cpu_final_v28_ready_retry_20261004.public.json)包含两例各四进程，每进程完整 warmup 一次及三次测量，共 32 次保存。反场全部 18,808,200 值，TBSS 的 cout、iout、jout 与完整 pull Jacobian，以及所有 header/extensions/affine，均与起始 FNIT `1d31e7b` 逐位一致。GPU API 包含读取、计算和保存，排除启动与入口导入，函数内惰性导入计入；同 UUID、TF32、20 GB 上限及前后源码/输入 SHA 均核对。共享时钟不作稳定速度结论；TBSS 的 CPU 对照见 [FNIRT 功能页](../fnirt/README.md)。

### 分步骤 benchmark

| 阶段 | FNIT | FSL |
|---|---|---|
| 求逆迭代/取样及停止检查 | [独立阶段记录](CPU_ALLOCATION_20261004.md)，未与官方同阶段配对 | 未记录 |

测试绑定源v28，基线FNIT `1d31e7b`，官方FSL6.0.7.4；CPU Intel Xeon Gold6418H、1/8核预算，GPU H100、TF32、20GB上限；1例完整真实系数反场。CPU完整进程含启动导入读写，GPU完整API含读写、不含启动/入口导入。内部FP64、保存FP32。

另用真实 T1/TBSS 完成 14 个功能分支、各 1/8 线程，共 28 个完整记录，其中 18 项有新官方配对、10 项仅复用已核验的精度参照：[逐项精度与时间表](CPU_BENCHMARK.md#14-项真实功能的完整-18-线程结果) · [聚合报告](assets/cpu-functional-v17-corrected-v2-20261004.public.json)。系数分支的指定脑区 p95 向量差约 0.03361 / 0.00659 mm；T1 dense 分支约 1.78 mm，最大 311.44 mm，尚不能称数值等价。CPU1 relative 系数及未压缩输出仍存在速度差距；复用精度参照的分支没有新原版时钟，未计算速度比。

![公开 T1 的原版与 FNIT 反场模长及向量差](assets/invwarp_displacement.png)

公开脑图绑定ds000114 T1的v17 CPU8，覆盖256×156×256×3；不是v28新脑图。[图示SHA及范围](../fnirt/assets/figures-v17-20261004.public.json)。

## 6. 最近版本和 benchmark

| 日期 | 更新与真实验证范围 |
|---|---|
| 2026-12-13 | 修正仿射稠密场的场外反向位移，按 NIfTI 存储顺序输出。合并仿射质控同步，非线性 CUDA 求逆省去中间有效性掩膜，最终仍计算有效覆盖和场内残差。完成 10 例仿射和 10 例独立 FNIRT 非线性回归。 |
| 2026-10-04，源 v28 | prepared CPU FP64 两步 fresh-base 加法和标量停止减少临时分配；CPU评测节点 完整官方 CPU1 仍慢于原版，CPU8 更快。H100 完整反场与三阶段 TBSS 共 32 次保存的全部输出及对应显存峰值一致。 |
| 2026-10-04，源 v26 | CPU prepared-source 的严格静态对角坐标分支保持 FP64；1/8 线程的完整文件、30 次实际停止和 QC 与旧版一致。新官方 warm+3 配对的 CPU1 仍慢于原版，CPU8 更快；完整 GPU 16 次保存及峰值显存一致。 |
| 2026-10-04 | CPU 复用 FP64 残差/矩阵乘缓冲并就地更新；CUDA 分支保留原算式。拒绝非正整数 iterations 和非有限/非正 tolerance，新增实际停止次数和收敛字段。完整旧循环回归逐位核对 dense、系数、输出约定及停止状态；CPU 官方配对结果独立记录。 |
| 2026-10-04 参照修正 | 现场发现原版保存 relative 反场；修正 absolute 输出的隔离参照为完整 `invwarp + convertwarp --rel --absout` 链。旧错误约定比较保留失败/无效原因，不作为误差或速度结论。生产求逆算法未因此改动。 |

## 7. 参考文献、原软件和资源

源码位置：[原软件 `fnirt-2203.0/invwarp.cc`](../../src/fnit/_vendor_fsl/sources/fnirt-2203.0/invwarp.cc)；[FNIT `invwarp/core.py`](../../src/fnit/invwarp/core.py)。固定 tag/commit、Git tree 及每文件 SHA-256 见[来源清单](../../src/fnit/_vendor_fsl/manifest.json)。

代码改写沿用 [FSL 6.0 非商业许可证](../../licenses/FSL-6.0.txt)，完整来源与再分发要求见[第三方声明](../../THIRD_PARTY_NOTICES.md)。

- Andersson, Jenkinson & Smith, *Non-linear registration, aka spatial normalisation*, FMRIB Technical Report TR07JA2 (2007)，[原文](https://www.fmrib.ox.ac.uk/datasets/techrep/tr07ja2/tr07ja2.pdf)。`invwarp` 无单独的方法论文。
- [FSL FNIRT 原实现（含 invwarp）](https://git.fmrib.ox.ac.uk/fsl/fnirt)及[官方参数说明](https://fsl.fmrib.ox.ac.uk/fsl/docs/registration/fnirt/user_guide.html#invwarp)。具体可接受选项以实测二进制解析为准。
- 派生实现受 [FSL Software Licence 6.0](../../licenses/FSL-6.0.txt)约束；官方程序只用于隔离参考，不是 FNIT 生产依赖。
- 公开示例来源、CC0 元数据、去面部处理及逐文件 SHA-256 见 [SOURCES.json](../../examples/data/SOURCES.json)。公开 brain figure 不使用本轮私有病例。

| 资源 | 用途 | 官方来源 | 大小 | SHA-256 | 是否允许 FNIT 再分发 |
|---|---|---|---|---|---|
| 本功能无模型权重；用户自备参考影像、掩膜或变换 | 定义目标网格/变换 | 各文件原作者 | 按实际文件 | 按实际文件 | 不随本功能发布用户数据 |

[完整历史说明与调试证据](../../validation/invwarp/readme_archive_20261005.md) · [返回主页](../../README.md)

<!-- 旧版文档锚点兼容 -->
<a id="1-功能简介"></a> <a id="2-python-调用输入输出与参数"></a> <a id="3-命令行调用"></a> <a id="4-原软件调用与对应范围"></a> <a id="5-最新真实数据精度耗时与脑图"></a> <a id="源-v28最新-cpu-与-gpu-完整对照"></a> <a id="源-v26cpu-采样优化与历史官方配对"></a> <a id="公开-t1-示例与完整功能矩阵"></a> <a id="6-最近版本与-benchmark-记录"></a> <a id="7-参考文献原实现与许可"></a>
