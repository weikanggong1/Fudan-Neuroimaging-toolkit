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

支持 FSL dense 相对/绝对场及 intent-2007 FNIRT 三次样条系数。计算使用 PyTorch；生产 API 不启动 FSL。先估计全局仿射。对于稠密场，程序在完整网格上核对输入是否与一个仿射变换一致。满足条件时直接计算反矩阵。其他输入先用固定点法。FNIRT 系数场若四步后仍未收敛且还有迭代预算，改为逐四面体求解。几何和拟合使用 float64，稠密输入与保存的 NIfTI 保留 float32 存储精度。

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
    iterations=30,  # 固定点和后续局部求逆共享的最大步数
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
| `iterations` | 否 | int | `30` | 两种求解方法共享的最大步数，正整数。 |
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
- **其他稠密场**使用原固定点法，场外采样仍取边界值。全局仿射奇异时保留原报错。大形变或局部折叠可能使修正量达不到停止阈值。场外外推只表示几何延伸，不能作为有效解剖覆盖。
- **较难的 FNIRT 系数场。** 固定点法四轮后仍未收敛且还有预算时，将展开后的变形场按体素单元分成四面体。每个单元的映射是仿射的，可以直接解出候选坐标。若根落在单元外，就沿限制步长的方向更新，最多十轮。仍未解出的点在相邻三层单元内搜索，每层占一步。所有步骤合计不超过 `iterations`。CUDA 在 Triton 可用时融合局部求解，缺少 Triton 时和 CPU 一样使用 PyTorch。求解和回代保持 float64，写盘为 float32。
- **边界处理。** 定位根时沿用边界位移，避免强平移时突然补零产生额外的根。对位于输入网格外的根，将去除仿射后的位移用六邻域有效值逐层补齐，再加回仿射。未能定位根的点单独记为失败，不用外推掩盖。迭代预算不足、场无有效覆盖或局部折叠都可能造成失败。

分片求解路径的 `qc["solver"]` 为 `"simplex"`，输出另含下列信息。

| 字段 | 解释 |
|---|---|
| `solver_converged` | 所有点都找到根，外推前完整网格的最大修正分量低于阈值，且外推完成并有有效覆盖。 |
| `returned_field_within_tolerance`、`converged` | 将实际 float32 反场经原三线性采样和原仿射校正矩阵回代。前者只检查返回场的全网格最大修正分量，后者还要求分片求解通过。 |
| `solved_inside_voxels`、`outside_voxels`、`unresolved_voxels` | 依次为场内根、场外根和未找到根的数目。三者之和为输出体素数。 |
| `unfilled_voxels`、`extrapolation_layers` | 场外未补齐的体素数与完成的外推层数。 |
| `max_correction_mm_before_extrapolation`、`above_tolerance_before_extrapolation`、`above_tolerance_after_extrapolation` | 分片模型外推前的最大修正分量，以及外推前、后修正绝对值达到或超过阈值的体素数。 |
| `returned_max_correction_mm`、`returned_above_tolerance` | 最终输出按原三线性模型回代的最大修正分量，以及达到或超过阈值的体素数。 |
| `simplex_median_residual_mm_in_field`、`simplex_max_residual_mm_full_grid` | 分片模型下场内向量残差中位数与全网格最大残差。 |
| `median_residual_mm_in_field`、`trilinear_max_residual_mm_full_grid`、`trilinear_at_or_above_tolerance` | 三线性模型下场内向量残差中位数、全网格最大值和达到或超过阈值的体素数。向量长度与最大校正分量定义不同。 |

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
# --niter：FNIT 两种求解方法共享的最大步数；--device：运行设备。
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

### 2026-12-14　稀疏外推与独立回代检查

[十人真实系数场复验](../../validation/opt1628/warp/README.md)仅更新初始场外点。CPU 逐层缩小待处理集合，CUDA 以三层为一组读取进展，仍以首次无变化或全部补齐的层数为准。与 d230979a 交替运行，预热后 H200 调用和保存的中位耗时从 10.554 ms 降至 10.279 ms，7/10 人用时缩短。四核 CPU 从 184.156 ms 降至 182.374 ms。两端各 10 份反场的文件 SHA-256 及质控数值均与前版一致。

另在独立目录尝试场内三线性残差校正。按 0.01 mm 判定的超差点从 384,507 降到 224,233，但与 FSL 的向量均距中位数从 0.000374676 mm 升至 0.00709869 mm。该试验未并入正式算法，全网格三线性回代仍为 0/10 人通过。

### 2026-12-13　FNIRT 非线性反场复测

在同一批 OpenNeuro ds000114 v1.0.2 的 10 名受试者中，用 FSL FNIRT 将第 1 帧 BOLD 配准到第 2–10 帧的均值。各版 InvWarp 均读取原版生成的同一份系数，反场参考取第 1 帧。原版独立运行 `invwarp --ref=first.nii --warp=native_coeff.nii --out=native.nii`，默认开启 Jacobian 约束。FNIT 运行时不调用 FSL。

旧版在局部形变陡峭处反复跨越相邻单元。例如第 8 人的最大差出现在网格中央的体素 (32, 32, 16)，达到 17.605 mm。新版通过局部求逆降低了这类大误差。10 个完整网格共 1,228,800 个体素，均参与以下比较。

| 全网格与 FSL 的向量距离 | d1b40d2f | 本版 |
|---|---:|---:|
| 逐人均值的中位数 | 0.045959 mm | 0.000375 mm |
| 逐人 P99 的中位数 | 0.315770 mm | 0.003108 mm |
| 所有人中的最大值 | 17.605 mm | 2.904 mm |
| 距离 ≥ 1 mm 的体素 | 5,335 | 14 |
| 距离 ≥ 0.01 mm 的体素 | 416,374 | 7,260 |
| 将已保存反场送回原三线性采样器，最大向量残差 | 31.132 mm | 2.824 mm |

**仍需注意的区域。** 14 个距离达到 1 mm 的体素分别来自第 1、2、4、6、8 人，数量是 3、1、1、3、6。最大差出现在第 1 人。局部折叠可能对应多个根，FNIT 未复现 FSL 的顺序搜索和后续 Jacobian 约束。每人最大差的索引见[逐人记录](../../validation/invwarp_precision_1213/h200.json)。本地脚本另写逐体素误差图，便于检查这些位置。

**收敛含义。** 10 例均在 10–16 步内完成外推前的分片求逆，最大修正为 4.62 × 10⁻¹⁴ mm，没有未解点。67,068 个点的根在输入网格外，改用逐层邻域外推。外推后按四面体模型重测，67,048 个点的修正达到或超过 0.01 mm。按原三线性模型检查实际返回的 float32 反场，384,507 个点的修正达到或超过 0.01 mm。因此 `solver_converged` 为 10/10，最终 `converged` 仍为 0/10。与 FSL 的一致性和三线性回代误差须分别解读。

![第 8 人与第 1 人 BOLD 实际轴位图、两版与 FSL 的向量差及新版三线性回代误差](assets/measured_simplex.png)

第 8 人与第 1 人的第 16 层，索引从零开始。后三列依次显示旧版与 FSL 的差、新版与 FSL 的差和新版三线性回代误差，色条统一截到 0.30 mm。表格统计采用全部原始数值。

#### 速度与资源

每例的两版在同一 Python 进程中交替运行，逐轮交换先后顺序。首轮保留单独计时，再跑三次取中位数，最后跨 10 人取中位数。CUDA 在分段处同步。完整调用包括读取、质控和未压缩 NIfTI 写盘，排除共同准备、评分和脚本导入。各项分别取中位数，分段相加与总时间略有差异。

| 10 人中位数 | d1b40d2f | 本版 |
|---|---:|---:|
| FSL 原版完整命令，沿用已核验参考 | 793.17 ms | 793.17 ms |
| [H200](../../validation/invwarp_precision_1213/h200.json) 调用，含读取和质控 | 21.30 ms | 13.94 ms |
| H200 保存 | 2.54 ms | 2.53 ms |
| H200 完整调用 | 24.22 ms | 17.54 ms |
| 同机 FSL 历史参考时间 / H200 完整调用，逐人配对 | 30.61× | 47.49× |
| [另一台 H200 复测](../../validation/invwarp_precision_1213/h200_replay.json)，完整调用 | 15.14 ms | 12.10 ms |
| [4 线程 CPU](../../validation/invwarp_precision_1213/cpu.json)，完整调用 | 220.61 ms | 313.28 ms |

两台 H200 逐人配对提速中位数分别为 1.32× 和 1.30×。首个病例新版首次调用分别为 1.25 和 1.62 秒，包含惰性加载和 CUDA 内核准备。第一台 GPU 的最大 PyTorch 分配量由 60.95 MB 增至 96.43 MB。CPU 分支采用 PyTorch 批量求解，完整时间增加约 42%。另在两台 H200 重跑下方 10 个仿射场，两台设备各自新旧文件 SHA-256 均为 10/10 一致。以下仿射历史数据与本节非线性测试使用不同的输入。

[一键复测和单例用法](../../validation/invwarp_precision_1213/README.md) · [本轮源码和评分脚本](../../validation/invwarp_precision_1213/compare.py)

### 2026-12-13　仿射场 H200 与 FSL 对照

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

### 前一轮非线性对照

[此前的 10 人回归](assets/coefficient_regression_20261213.json)比较了本轮基线 `d1b40d2f` 与更早版本。该次只优化采样和写盘，非线性反场保持逐位一致。下图保留当时的测量。

![前一轮第 1 人真实 b0 和 BOLD 参考图，以及反场与 FSL 的向量距离](assets/inverse_measured_20261213.png)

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
| 2026-12-13 | 难收敛的系数场增加分片求逆，单列求解与返回场检查。10 人与 FSL 的全网格平均向量距离中位数由 0.045959 降为 0.000375 mm。 |
| 2026-12-13 | 修正仿射稠密场的场外反向位移，按 NIfTI 存储顺序输出。合并仿射质控同步，非线性 CUDA 求逆省去中间有效性掩膜，最终仍计算有效覆盖和场内残差。完成 10 例仿射和 10 例独立 FNIRT 非线性回归。 |
| 2026-10-04，源 v28 | prepared CPU FP64 两步 fresh-base 加法和标量停止减少临时分配；CPU评测节点 完整官方 CPU1 仍慢于原版，CPU8 更快。H100 完整反场与三阶段 TBSS 共 32 次保存的全部输出及对应显存峰值一致。 |
| 2026-10-04，源 v26 | CPU prepared-source 的严格静态对角坐标分支保持 FP64；1/8 线程的完整文件、30 次实际停止和 QC 与旧版一致。新官方 warm+3 配对的 CPU1 仍慢于原版，CPU8 更快；完整 GPU 16 次保存及峰值显存一致。 |
| 2026-10-04 | CPU 复用 FP64 残差/矩阵乘缓冲并就地更新；CUDA 分支保留原算式。拒绝非正整数 iterations 和非有限/非正 tolerance，新增实际停止次数和收敛字段。完整旧循环回归逐位核对 dense、系数、输出约定及停止状态；CPU 官方配对结果独立记录。 |
| 2026-10-04 参照修正 | 现场发现原版保存 relative 反场；修正 absolute 输出的隔离参照为完整 `invwarp + convertwarp --rel --absout` 链。旧错误约定比较保留失败/无效原因，不作为误差或速度结论。生产求逆算法未因此改动。 |

## 7. 参考文献、原软件和资源

源码位置：[原软件 `fnirt-2203.0/invwarp.cc`](https://git.fmrib.ox.ac.uk/fsl/fnirt/-/blob/27f514a182b5972094e30d8ea79f4fad89cbf03d/invwarp.cc)；[FNIT `invwarp/core.py`](../../src/fnit/invwarp/core.py)。固定 tag/commit、Git tree 及每文件 SHA-256 见[来源清单](../../licenses/fsl/manifest.json)。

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
