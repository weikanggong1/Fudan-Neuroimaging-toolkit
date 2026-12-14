# FNIRT 与 InvWarp 十人配对复验

## 2026 年 12 月 14 日的改动

- FNIRT 构造三列解析雅可比时共享三个普通样条基和三个一阶导数基。LM 试探步只读回一次代价，拒绝后沿用上次接受的目标值。完整变换的有限差分检查直接读取设备上的位移，省去从主机传回的拷贝。
- InvWarp 仅在原有外推范围内更新六邻域，沿用 FSL 的低端非对称模板。CPU 逐层收缩待填列表，CUDA 为初始场外点建立索引，连续执行三层后一起读回未完成数。若一层不再改变，后续层只能复制原值，计数停在首次无进展的位置。未求解点不参与填充。求解、回代和输出的数据类型均未变。

## 测量

[逐人计时、输入和输出摘要](summary.json)来自 OpenNeuro ds000114 v1.0.2、ses-test 的 01–10。每人 BOLD 首帧配准到其余帧的均值，InvWarp 使用独立 FSL FNIRT 保存的样条系数和相应 BOLD 首帧。对照为 [d230979a](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/commit/d230979a1e6595d7345af410242647b27279260d) 和本次改动。候选与前版在同一进程交替调用，按人和轮次交换顺序。各自预热一次，FNIRT 再测两次，InvWarp 再测五次。每人每版先取中位数，表中再对人取中位数。倍数按人计算后取中位数。

| 项目 | 前版 | 本次 | 前版 / 本次 | 本次更快 | 与前版同文件摘要 |
|---|---:|---:|---:|---:|---:|
| FNIRT · H200 | 1.49622 s | 1.46253 s | 1.029× | 8/10 | 30/30 |
| InvWarp · H200 | 10.554 ms | 10.279 ms | 1.010× | 7/10 | 10/10 |
| InvWarp · 四核 CPU | 184.156 ms | 182.374 ms | 1.009× | 6/10 | 10/10 |

计入调用和写盘，CUDA 在两端同步，不含 Python 进程启动和离线评分。共用主机，单次差异较小，不能保证每人加速。H200 进程分配器上限 20 GB，两版同时装载，FNIRT、InvWarp 预留峰值分别为 415,236,096 和 106,954,752 字节。FSL 原版进程时间复用既有回执，FNIRT 和 InvWarp 的中位数分别为 83.057 s 和 0.79317 s。原版与本轮 FNIT 的启动条件不同。

1. FNIRT 每例的配准图、非线性雅可比和样条系数文件 SHA-256 逐项不变，逐层试探次数、接受次数、代价及是否需要约束均相同。与 FSL 的配准图和非线性雅可比的 Pearson 相关系数均值分别为 0.998295、0.837216。局部形变仍有偏差。
2. InvWarp 的输出文件和 QC 均与前版一致。与 FSL 的向量均距中位数为 0.000374676 mm，仍有 14 个点相差至少 1 mm。写盘后三线性回代的全网格 0.01 mm 检查仍为 0/10 人通过。

## 未采用的残差校正

[独立试验](residual_trial.py)只从十份已验证的 CPU 反场及对应正向系数计算更新。对三线性采样有效、仿射校正后最大绝对分量至少 0.01 mm 的点，尝试一步分量上限为 0.025 mm 的修正。只接受仍在场内、校正量和欧氏残差都下降的结果。全部写盘并读回后才读取 FSL 反场评分。共保留 320,352 个更新。1,228,800 点中超差数由 384,507 降到 224,233，但与 FSL 的向量均距中位数升到 0.00709869 mm。生产路径未使用该修正。局部分片方程与三线性插值的解不必相同。

## 复现命令

在项目 Conda 环境中将 `base` 和 `candidate` 指向两份源码根目录，`data` 指向标准评估的五批归档，`reference` 指向相同十人的独立 InvWarp 结果目录，`out` 指向新输出目录。各人原版数据结构为 `batchN/sub-XX/FNIT_fnirt/1/{first,remaining_mean,native,native_coeff,native_jac}.nii` 和 `record.json`，其中批号从 1 至 5 循环。反场参考需有 `sub-XX/native.nii` 和 `timing.json`。脚本不会启动原软件。

```bash
# 先固定两份实现、归档和单卡设备。--repeat 为不含预热的重复次数。
export PYTHONPATH="$candidate/src:$PYTHONPATH" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
script="$candidate/validation/opt1628/warp"
common=(--base "$base" --candidate "$candidate" --data "$data" --reference "$reference")
python "$script/compare.py" "${common[@]}" --device cuda --task fnirt --repeat 2 --out "$out/fnirt"
python "$script/compare.py" "${common[@]}" --device cuda --task invwarp --repeat 5 --out "$out/invgpu"
python "$script/compare.py" "${common[@]}" --device cpu --task invwarp --repeat 5 --out "$out/invcpu"
# 单人只在 compare.py 命令后增加 --cases 1。下面的离线试验需要前一步十人结果。
python "$script/residual_trial.py" --data "$data" --reference "$reference" \
    --baseline "$out/invcpu" --out "$out/trial"
```

`compare.py` 按任务和受试者写两版结果及 `audit.json`，重复运行的文件摘要或关键 QC 不同就停止。`residual_trial.py` 另存试验反场与 `results.json`。详见 [FNIRT 的调用、原版命令与引用](../../../docs/fnirt/README.md) 和 [InvWarp 的调用、原版命令与引用](../../../docs/invwarp/README.md)。
