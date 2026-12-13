# 复测 FAST 和 InvWarp

用同一批真实输入比较两版 FNIT 和独立的 FSL 参考。运行范围为 [ds000114 三模态基准](../standard/README.md) 的 10 人。FAST 固定同一份脱颅 T1w，InvWarp 固定从扫描头几何生成的相对位移场。此处的反场结果仅适用于这组仿射场。

## 1. 准备输入

在仓库根目录激活项目 Conda 环境。首次运行按[标准说明](../standard/README.md)准备 ds000114、SynthStrip 权重和参考环境。以下路径用实际目录替换，输出放在仓库外。已有标准运行目录时直接进入第 2 步。

```bash
set -eo pipefail
export BENCH="$PWD/validation/fast_invwarp_20261213"
export PYTHONPATH="$PWD/src:$PWD"
export BIDS=/data/fnit/ds000114              # 已核验的公开数据
export OUT=/data/fnit/fast_invwarp           # 本次实验的父目录
export FNIT_WEIGHTS=/data/fnit/weights       # SynthStrip 模型
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=4
python -m validation.standard.run --data "$BIDS" --out "$OUT/standard" \
  --function FNIT_fslfast FNIT_invwarp
```

只做第 6 人时，在上条命令末尾加 `--subject sub-06`。标准评估同时运行原版和 FNIT，需有可用的 `fast`、`invwarp` 和 `FSLDIR`。

| 路径 | 第一轮输入和回执 |
| --- | --- |
| `sub-NN/FNIT_fslfast/1/` | `brain.nii` 为 3D 脱颅 T1w。正强度区域作为前景 |
| `sub-NN/FNIT_invwarp/1/` | `b0_to_bold.nii` 为 BOLD 网格上反查 b0 的三分量位移场，采用 FSL scaled mm |
| `inputs/sub-NN/b0.nii` | 平均 b0，指定反场的输出网格 |
| 两项的 `1/record.json` 和 `native*.nii` | 对应受试者、函数、配对状态、参考程序指纹及原版结果。须保留第一轮配对成功的文件 |

## 2. 重测原软件

[prepare_reference.py](prepare_reference.py) 按 [FAST](../standard/tasks.py) 和 [InvWarp](../standard/registration.py) 的标准参数显式构造命令。它只从记录核对身份与摘要，不执行 JSON 内的命令。原版进程仅用 CPU。

**扁平目录。** `standard.run` 的 `--out` 直接包含 `sub-NN`，`standard.suite` 则使用其输出中的 `standard/` 子目录。用 `--flat-view` 在新目录创建分批符号链接，供下一步按原计时脚本的路径读取。保留源目录和链接。若首次运行另设了 `--inputs`，这里也传入同一缓存目录。

```bash
export DATA="$OUT/view"
export REFERENCE="$OUT/native"
python "$BENCH/prepare_reference.py" --data "$OUT/standard" \
  --flat-view "$DATA" --reference "$REFERENCE" --jobs 4
```

**已有分批目录。** 若原始目录包含 `batch1` 至 `batch5` 和 `inputs`，直接使用下列命令，省去扁平目录适配。第 1 和 6 人在 batch1，第 2 和 7 人在 batch2，以此类推。

```bash
export DATA=/data/fnit/standard_batches
export REFERENCE="$OUT/native"
python "$BENCH/prepare_reference.py" --data "$DATA" --reference "$REFERENCE" --jobs 4
```

以上两种方式选一种。只测一人时给参考脚本加 `--subjects 6`，还能用 `--task fast` 或 `--task inv` 只测一项。每项写出 `$REFERENCE/sub-NN/FNIT_函数/` 下的 `native*.nii`、`stdout.log` 和 `receipt.json`。参考回执记录进程秒数、程序及输入输出 SHA-256 和退出码。`identical` 标记与原始标准运行的参考文件是否逐字节相同。若为假，应先排查差异。回执含本机路径，仅在本地保留。

两项对应的 FSL 调用如下，各用自己的输入目录 `CASE`、参考输出目录 `DEST` 和受试者标识 `SUBJECT`。独立运行下列命令不会生成计时回执。

```bash
export FSLOUTPUTTYPE=NIFTI
fast -t 1 -n 3 -B -b -o "$DEST/native" "$CASE/brain.nii"
invwarp --ref="$DATA/inputs/$SUBJECT/b0.nii" --out="$DEST/native.nii" \
  --rel --warp="$CASE/b0_to_bold.nii"
```

## 3. 分版本运行 FNIT

[bench_pair.py](bench_pair.py) 通过 `PYTHONPATH` 选择候选源码。两份检出均需提供 `src/fnit` 和 `validation/standard`，使用同一套环境、参考和输入。每个任务、每个版本各启一个进程。

```bash
# 单人单函数。默认为 CUDA，在同一进程计时后评分
python "$BENCH/bench_pair.py" --data "$DATA" --reference "$REFERENCE" \
  --task fast --subjects 6 --repeat 3 --out "$OUT/single06"

# 两版各测 10 人，另启 CPU 进程评分
export OLD=/data/fnit/checkouts/before
export NEW=/data/fnit/checkouts/after
for version in old new; do
  checkout="$OLD"
  if [ "$version" = new ]; then checkout="$NEW"; fi
  export PYTHONPATH="$checkout/src:$checkout"
  for task in fast inv; do
    args=(--data "$DATA" --reference "$REFERENCE" --task "$task" --out "$OUT/$version/$task")
    python -u "$BENCH/bench_pair.py" "${args[@]}" --repeat 3 --defer-score
    CUDA_VISIBLE_DEVICES="" python "$BENCH/bench_pair.py" "${args[@]}" --score-only
  done
done
```

| 参数 | 用途 |
| --- | --- |
| `--data`、`--reference` | 准备好的标准运行和独立参考根目录。参考脚本新建后者，候选脚本只读这两处 |
| `--flat-view`、`--inputs` | 仅参考脚本使用。新建扁平输入的分批视图，可另指定派生数据缓存 |
| `--task`、`--subjects` | 参考脚本默认两项，可列多个。候选脚本每次必选 `fast` 或 `inv`。两者默认 1 至 10 人，支持指定多个不重复的编号 |
| `--jobs`、`--timeout` | 仅参考脚本使用。默认最多 4 个同时执行的原版进程，单次上限 900 秒 |
| `--out`、`--device` | 候选脚本的新输出目录和计算设备。默认 `cuda:0`，可用 `cpu`。CUDA 允许 TF32，PyTorch 分配器上限为 20 GB |
| `--repeat` | 每人首次调用后再运行的次数，默认 3，至少 1 次 |
| `--defer-score`、`--score-only` | 前者只计时，后者读取同一 `--out` 的完整计时文件并复核输出。两者互斥。评分时可省略受试者列表，若指定则顺序须一致 |

## 4. 读数和限制

- `timings.json` 保存源码及脚本指纹、环境、逐例时间和哈希。`results.json` 另含评分。两者逐人更新，须核对 `complete=true`、`cases` 和进程退出状态。同一病例重复写出相同文件名，保留末轮。首轮和末轮输出哈希不一致时停止。
- 原版墙钟含进程启动和写盘。FNIT 的 `api_s` 含输入读取与接口调用，`save_s` 含输出写盘，CUDA 在分段处同步。共同准备、模块导入、哈希和评分不计时。每人 `first` 为首次调用，同一进程中后续病例可复用先前缓存。
- `rows` 逐例报告，`summary` 跨人取中位数。先在每人内取重复时间中位数 `fnit_s`，再按每人 `reference_s / fnit_s` 汇总 `ratio`。`first_ratio` 改用该人的首次调用。各分段中位数相加可能与总时钟中位数不同。
- [FAST](../../docs/fast/README.md) 使用各版默认三组织配置并保存八图。`metrics` 为全图，`masked` 为正强度前景。离散图按非零标签并集取宏平均 Dice。混合类型的 0 同时代表纯 CSF 与背景，`masked.mixeltype.dice_including_csf` 另在前景内包含纯 CSF。连续图报告 MAE、RMSE、绝对差 P99、最大差和相关。
- [InvWarp](../../docs/invwarp/README.md) 使用相对位移输入和输出，迭代上限 30，容差 0.01 mm。`metrics.displacement_mm` 比较全网格向量，`inverse` 按[标准分区](../standard/warp_checks.md)报告场内、内缘、核心区和场外距离。`mean_mm` 按体素合并，`median_subject_mean_mm` 按人取中位数。

## 5. 同卡交替计时和可视化

完成上述旧版和新版两份完整的 10 人计时后，切回新版的 Python 路径。两个版本都应使用自己信任的源码。基线为 `760d6eea8b92750520e550832e6e720bbfbde445`。交替测量的 10 人汇总与分版本计时分开报告。

```bash
export PYTHONPATH="$NEW/src:$NEW"
python "$BENCH/alternate_fast.py" --previous "$OLD" --data "$DATA" \
  --old "$OUT/old/fast" --new "$OUT/new/fast" --out "$OUT/alternating-fast"
python "$NEW/docs/invwarp/assets/paired_affine_20261213.py" \
  --baseline "$OLD" --data "$DATA" --out "$OUT/alternating-inv"
python "$BENCH/plot_fast.py" --old "$OUT/old/fast" --new "$OUT/new/fast" \
  --reference "$REFERENCE" --case 6 --output "$OUT/fast-compare.png"
```

- `--previous` 或 `--baseline` 为旧版源码根目录，`--data` 是带分批链接的输入，`--old` 和 `--new` 指向上一步两版 FAST 的结果目录。交替实验各自使用新的 `--out` 目录。FAST 每人两版各运行 3 次，去掉各自首次后保留 2 次，按人交换起始顺序。逐次核对八图 SHA，重复使用临时输出文件名，保存 `alternate.json`。仿射脚本每版 4 次，去掉首次后保留 3 次，输出 `report.json`，也能用 `--subjects` 指定编号。
- 脑图脚本的 `--reference` 是独立参考输出，`--case` 为要展示的 1–10 号病例，默认第 6 人。输出 `--output` 指定的 PNG，右下角需要两份完整的十人评分。视图基于 RAS 方向，横断层位取灰质比例非零包围盒的中央层。
- [逐人表](paired.csv)中的 `old_s` 和 `new_s` 是分版本秒数，`paired_old_s` 和 `paired_new_s` 是交替秒数。非线性条件仅做交替实验，两组秒数相同。FAST 连续图为脑内 MAE，反场距离单位为 mm。空格表示此项指标不适用。
