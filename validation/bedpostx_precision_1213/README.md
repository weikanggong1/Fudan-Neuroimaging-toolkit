# BEDPOSTX 第二纤维分数重复性

[函数用法与总表](../../docs/bedpostx/README.md) · [逐人记录](report.json) · [真实图](repeatability.png) · [双壳初始化复测](model2.json)

## 问题与数据

原始长链第 6 人 FNIT 与 FSL 的第二纤维后验均值图相关为 0.0036。复核沿用 [OpenNeuro ds000114 v1.0.2](https://doi.org/10.18112/openneuro.ds000114.v1.0.2) 十人的全部 71 帧和每人中央 8×8×8 裁剪。数据没有进行运动或畸变校正。两个软件都采用模型 1、两条纤维、ARD 权重 1。短链预热 200 跳、采样 200 跳、每 10 跳保存一次；长链为 1000、1250、25。没有更换裁剪、梯度表、掩模或链长。

首个种子固定为 8665904，独立重复固定为 8665905。每人各软件跑两条链。第 6 人另加 8665906 至 8665911 用于诊断，不加入十人双链统计。两种链长共 52 个 FNIT 和 52 个 FSL 结果，包含[上一轮](../bedpostx/optimizations/20261213_h200/README.md)已冻结的 20 个 FNIT 和 40 个 FSL 结果。相同种子编号在两个软件中不保证同样的随机流。所有配对完整保留。

## 长链逐人结果

每格为 Pearson r / MAE / 两边同时达到 f2 ≥ 0.1 的体素数。每个分数图有 512 个严格大于零的体素。相关和误差一律使用所有 512 个体素。分数门槛沿用原方向核查，独立列出计数。均值先在每个体素对同一软件两条链的 `mean_f2samples` 取等权平均，再比较两边的均值图。

| 人 | 首链 FNIT 和 FSL | FSL 两链 | FNIT 两链 | 双链均值之间 |
|---|---:|---:|---:|---:|
| 01 | 0.2606 / 0.00342 / 1 | 0.3791 / 0.00360 / 1 | 0.1682 / 0.00365 / 0 | 0.5759 / 0.00307 / 1 |
| 02 | 0.4120 / 0.00716 / 6 | 0.4696 / 0.00591 / 2 | 0.3528 / 0.00767 / 3 | 0.5208 / 0.00552 / 4 |
| 03 | 0.4538 / 0.00195 / 0 | −0.0091 / 0.00231 / 0 | 0.3942 / 0.00257 / 1 | 0.4868 / 0.00187 / 1 |
| 04 | 0.2924 / 0.00797 / 3 | 0.2853 / 0.00920 / 4 | 0.3457 / 0.00508 / 2 | 0.5020 / 0.00660 / 3 |
| 05 | 0.1176 / 0.00339 / 0 | 0.6522 / 0.00226 / 1 | 0.7136 / 0.00293 / 1 | 0.5426 / 0.00264 / 1 |
| 06 | 0.0036 / 0.00418 / 0 | 0.0153 / 0.00345 / 0 | 0.5068 / 0.00405 / 2 | 0.6227 / 0.00343 / 1 |
| 07 | 0.4930 / 0.01023 / 8 | 0.4528 / 0.00910 / 6 | 0.6564 / 0.00825 / 10 | 0.6765 / 0.00794 / 12 |
| 08 | 0.6081 / 0.00282 / 2 | 0.6432 / 0.00273 / 2 | 0.4508 / 0.00340 / 1 | 0.7806 / 0.00232 / 2 |
| 09 | 0.6859 / 0.00248 / 3 | 0.6678 / 0.00244 / 2 | 0.5325 / 0.00306 / 2 | 0.6805 / 0.00250 / 2 |
| 10 | 0.5544 / 0.00226 / 1 | 0.3706 / 0.00227 / 1 | 0.3120 / 0.00268 / 1 | 0.3072 / 0.00261 / 1 |
| 中位数 / 中位数 / 总数 | 0.4329 / 0.00341 / 24 | 0.4160 / 0.00309 / 19 | 0.4225 / 0.00353 / 23 | 0.5592 / 0.00286 / 28 |

![逐例 f2 对照、最大值投影和种子间相关分布](repeatability.png)

图中所有误差和相关均在原三维裁剪上计算。最大值投影只用于展示，从左至右依次为 FSL 与 FNIT 首链、FSL 与 FNIT 八链均值。

第 6 人每条 FSL 长链支持体素数依次为 2、3、2、3、3、1、2、2，FNIT 为 5、5、2、2、2、2、1、3。跨八条 FSL 链，有 498/512 个体素从未达到 0.1。该例 28 对 FSL 内部、28 对 FNIT 内部、64 对跨软件结果的相关中位数分别为 0.0098、0.5107、0.2687，MAE 中位数分别为 0.00315、0.00341、0.00320。不同配对共享同一批链，不能当作独立受试者。

八链均值对八链均值的 r 为 0.9194、MAE 为 0.00187。唯一共同支持的体素贡献了 0.7497。计算时对两个完整图分别减去全图均值，再将逐体素乘积除以两图中心化向量的范数之积，所有贡献相加即原始相关。高相关集中在极少数体素。独立重复在同一位置能否同时产生较大的 f2，直接影响第 6 人的结果。单次低相关不足以判定实现错误，均值高相关也不足以说明各体素的第二方向可重复。

## 时间和内存

H200 共享节点，PyTorch 2.10.0a0，float32，允许 TF32。保留首条链原始计时。每人将两次独立函数调用秒数相加后取十人中位数。各阶段分别取中位数。FSL CPU `xfibres` 使用单线程进程，最多两个并发。其计时含进程启动和输出，没有内部阶段时钟。FNIT 在预热后计时，包括每次初始化、CUDA 图捕获、采样、排序与写盘，不含 Python 导入和首个 CUDA 上下文创建。表内不计离线读图和统计时间，不代表两条链同时运行的墙钟时间。

| 两次调用 | FNIT 总秒数 | 初始化 | 采样 | 后处理与读写 | FSL 总秒数 | 逐人时间比中位数 |
|---|---:|---:|---:|---:|---:|---:|
| 短链 | 1.100 | 0.0108 | 0.972 | 0.121 | 15.406 | 13.78× |
| 长链 | 6.923 | 0.0113 | 6.768 | 0.141 | 112.928 | 16.30× |

第 6 人八条长链累计 FNIT 21.37 秒、FSL 550.18 秒。所有这些 FNIT 调用的 PyTorch 分配峰值最高 206,471,680 字节。共享负载影响绝对计时。两链累计时间和[原版单链速度](../../docs/bedpostx/README.md)分别记录。

## 初始化差异

核查 [FDT](https://git.fmrib.ox.ac.uk/fsl/fdt) 的 `xfibres.cc`、`diffmodels.cc` 和 `fibre.h` 发现，非空间张量初值存在差异。FNIT 从平均 b0、最大特征值和固定的 0.55/0.05 分数开始。另测了用 FNIT DTIFIT 的张量设计矩阵和特征分解、联合估计 S0、用 MD 和 FA 初始化、弱纤维初始分数 0.01 的[实验补丁](tensor_start.patch)。保持 ARD 权重、采样步数和体素顺序。

第 6 人首链 r 从 0.0036 升至 0.0950。十人首链 r 中位数短链从 0.3105 降至 0.2780、长链从 0.4329 降至 0.3092。相应 MAE 从 0.02168 降至 0.02144、从 0.00341 降至 0.00328。[独立双壳一例](model2.json)沿用 52 帧 EDDY 校正后的冻结裁剪、模型 2、三条纤维和两种子，首链 r 从 0.7630 降至 0.7328，MAE 从 0.01525 升至 0.01594。候选没有稳定提升，未用于默认拟合。

## 复现

从项目根目录依照[原始复测说明](../bedpostx/optimizations/20261213_h200/README.md)生成 `STANDARD_RUN`、两种链长的 `$WORK/fsl`、`$WORK/fnit` 和 `$WORK/{short,long}.json`。原版 xfibres 只用于独立参考。使用 FNIT 项目环境、FSL CPU 参考和一块可用 CUDA GPU。

```bash
export PYTHONPATH="$PWD/src:$PWD"
export V=validation/bedpostx_precision_1213
export EXTRA="$WORK/independent-repeats"
export MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
for protocol in short long; do
    OMP_NUM_THREADS=1 python "$V/repeat.py" --mode reference --protocol "$protocol" \
        --standard-run "$STANDARD_RUN" --out "$EXTRA"
    OMP_NUM_THREADS=4 python "$V/repeat.py" --mode baseline --protocol "$protocol" \
        --standard-run "$STANDARD_RUN" --out "$EXTRA"
done

audit_args=(--standard-run "$STANDARD_RUN" --out "$EXTRA" --original "$WORK/fnit"
            --reference "$WORK/fsl" --reports "$WORK" --report "$EXTRA/summary.json")
python "$V/audit.py" "${audit_args[@]}"
python "$V/plot.py" "${audit_args[@]}" --image "$EXTRA/repeatability.png"
python -m pytest tests/bedpostx -q
```

| 参数 | 内容 |
|---|---|
| `--standard-run` | 含 `sub-XX/FNIT_bedpostx/1/roi` 的标准结果根目录。 |
| `--mode` | `reference` 只补第 6 人六条 FSL 链。`baseline` 补十人 FNIT 第二种子和第 6 人其余六条链。`candidate` 独立运行全部候选种子。 |
| `--protocol` | `short` 或 `long`。默认 `long`，汇总要求两种链长均完整。 |
| `--out` | 新结果目录。复测和汇总共用同一根目录，各模式、链长、病例和种子分目录，不覆盖原结果。 |
| `--original`、`--reference` | 已有 FNIT 配对结果根目录和两个 FSL 种子的参考根目录。 |
| `--reports` | 与上述两目录一致的首轮 `short.json`、`long.json` 所在目录。省略时读取仓库已发布的首轮记录。 |
| `--report`、`--image` | 汇总 JSON 路径及作图 PNG 路径，生成文件时要求路径未占用。 |

汇总核验全部原始输入哈希、后验 f2 图哈希、形状、仿射矩阵、原版程序哈希、种子、参数和已发布的逐例数值。`cases[].runs` 逐链记录非零数、达到 0.1 的数量、文件哈希和运行时间。`metrics` 为逐人结果。`extended` 仅对第 6 人保存全部配对相关和支持频数。恒定图的相关返回空值。

### 可选的初始化复核

在独立临时副本应用实验补丁。此步骤只用于复现上述候选结果。先按[原始双壳步骤](../bedpostx/optimizations/20261213_h200/README.md)生成冻结的 `$WORK/model2`。双壳脚本的 `--model2` 指定原始裁剪与两条 FSL 链所在目录，`--out` 指定新建的独立目录。

```bash
trial=$(mktemp -d)
mkdir -p "$trial/src"
cp -R src/fnit "$trial/src/"
patch -d "$trial" -p1 --fuzz=0 < "$V/tensor_start.patch"
for protocol in short long; do
    PYTHONPATH="$trial/src:$PWD" OMP_NUM_THREADS=4 python "$V/repeat.py" \
        --mode candidate --protocol "$protocol" --standard-run "$STANDARD_RUN" --out "$EXTRA"
done
PYTHONPATH="$trial/src:$PWD" OMP_NUM_THREADS=4 python "$V/check_model2.py" \
    --model2 "$WORK/model2" --out "$EXTRA/model2"
python "$V/audit.py" --standard-run "$STANDARD_RUN" --out "$EXTRA" \
    --original "$WORK/fnit" --reference "$WORK/fsl" --reports "$WORK" \
    --report "$EXTRA/with-initialization-check.json"
```

本次基线 `core.py` 的 SHA-256 为 `f69fde97df536a34e6e3387741cc7f64a054f49aaea79b7fe564ce6e4804ba10`，实验补丁应用后为 `32d7447390e5759f655727eb93846288aec1e34e0674938b9afb7640a5ef0bd3`。H200 上 12 个单测全部通过，重新生成的 JSON 和 PNG 与第一次发布检查逐字节一致。
