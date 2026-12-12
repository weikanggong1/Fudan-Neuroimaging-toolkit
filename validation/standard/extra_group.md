### BWAS 单次扫描的相关与 Fisher 变换

在同一份真实 BOLD 中无放回抽取 512 个有时间变化的前景体素，按帧 × 体素组成 184 × 512 的 float32 矩阵，抽样种子为 0。两端独立按体素标准化时序，计算 Pearson 相关，将大于 0.9999 的相关置零，再作 Fisher 变换。计时包含标准化和计算，排除读盘、前景提取、抽样和评分。只比较上三角，不含对角线。

原版函数由现有 [BWAS 验证器](../bwas/benchmark_abide.py) 从[作者发布的 Apache 2.0 源文件](https://github.com/weikanggong/BWAS/blob/2d357e595a05d16529c93540d7e659ecb3a9fcd2/BWAS_cpu.py)加载，调用 `BWAS_correlation(series, series)` 和 `BWAS_fisher_z(r)`。对照端调用 [FNIT 的 _fisher_block](../../src/fnit/bwas/core.py)。不读取表型或做组间推断。

在项目根目录设置 `DATA` 为标准数据目录，`OUT` 为仓库外的全新验证目录。下列命令在加载原软件前校验其 SHA-256。

```bash
mkdir -p "$OUT"
curl -fsSL https://raw.githubusercontent.com/weikanggong/BWAS/2d357e595a05d16529c93540d7e659ecb3a9fcd2/BWAS_cpu.py -o "$OUT/BWAS_cpu.py"
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  PYTHONPATH=src python -m validation.standard.extra_group --data "$DATA" \
  --source "$OUT/BWAS_cpu.py" --repeats 5 --summary "$OUT/matched_1t.json"
```

在 `7667314` 的 CPU 单线程对照中，10 人每人 130,816 条连接，共 1,308,160 条。先以第一人的真实输入各预热一次，再交错计时，每人各运行 5 次，取各人中位数后再跨人取中位数。原版每人 4.587 ms，FNIT 每人 2.102 ms。合并所有连接后，Fisher 变换值的平均绝对误差为 2.14 × 10⁻⁷，99 分位绝对误差为 1.79 × 10⁻⁶，最大绝对误差为 7.87 × 10⁻⁵。这个结果只覆盖个体内连接计算。完整 [BWAS](../../docs/bwas/README.md) 还需要组水平回归、聚簇与多重比较校正。

### 另备队列的三个完整群体接口

标准数据为个体原始空间扫描。上游 `participants.tsv` 只提供惯用手分类，无法提供原版 SuperBigFLICA 所需的连续目标。三个完整流程使用单独准备的真实队列。以下命令不自动获取影像、模型或表型。

```bash
# CONFIG 指向本地 JSON。先记录输入文件与参数指纹，供独立原软件运行时绑定。
PYTHONPATH=src python -m validation.standard.extra_group --config "$CONFIG" \
  --binding-only --summary "$OUT/binding.json"
# 同一份配置可单独计时，或加入下述原软件回执后配对评分。
PYTHONPATH=src python -m validation.standard.extra_group --config "$CONFIG" \
  --summary "$OUT/group.json"
```

配置用 `function` 选择下列函数，`kwargs` 为对应 Python 入口的原始参数字典，显式指定 `device` 为 `cpu` 或 `cuda:0`。输出目录由程序在摘要旁按函数名新建。各函数的输入格式、参数含义和原软件调用见链接。

| 函数 | 需提供的真实数据与参数 | 可对照的结果 |
| --- | --- | --- |
| [FNIT_bwas](../../docs/bwas/README.md) | `bids_root` 中每人一份已去噪、已配准到 MNI152NLin6Asym 的 2 mm BOLD、同网格 `mask_file`、`participants_tsv`、数值目标列 `phenotype`、协变量列列表 `covariates` 和相同阈值 `cdt` | 同网格三维 MA 连接计数图，逐体素连续误差 |
| [FNIT_bigflica](../../docs/bigflica/README.md) | `subjects_root` 下对齐的多模态三维图、`modalities` 中每模态相对文件名 `image` 和掩膜 `mask`、固定顺序的 `subjects`、`n_components` 和所选压缩维数 `migp_dim`、`dicl_dim` | 被试 × 成分 TSV，第一列为被试 ID。原版 BigFLICA 的 SPAMS 与 FNIT 的字典求解实现有差异 |
| [FNIT_superbigflica](../../docs/superbigflica/README.md) | 同上游输入要求的标准空间影像、掩膜、固定被试列表和成分数，另需 `phenotypes_csv`、`targets` 中的连续目标与预先固定的 `split_column` | 被试 × 成分 TSV，前两列为被试 ID 与 `split`。只比较成分，不评估泛化能力 |

以下 BWAS 配置仅示意路径和列名，替换为真实文件和目标后使用。若没有协变量，显式传入空列表。

```json
{
  "function": "FNIT_bwas",
  "kwargs": {
    "bids_root": "/data/derivatives/clean",
    "participants_tsv": "/data/participants.tsv",
    "mask_file": "/data/masks/analysis_mask.nii.gz",
    "phenotype": "target",
    "covariates": [],
    "cdt": 5.0,
    "device": "cpu"
  }
}
```

可选的顶层 `reference` 字段由独立原软件运行记录填入。其 `software` 标明原软件版本，`seconds` 是原软件完整调用实测秒数，`output` 指向上表指定的原软件输出，`sha256` 是该文件的哈希，`binding_sha256` 是本次输入和参数的指纹。保持参数及模态顺序不变。程序验证指纹和输出哈希，无法核实外部计时条件。两种 FLICA 都逐行核对被试顺序，监督模型另核对数据划分，再按绝对相关做一一匹配。未提供原软件回执时只报告 FNIT 耗时和输出哈希，`paired=false`。原版 [BigFLICA](https://github.com/weikanggong/BigFLICA) 和 [SuperBigFLICA](https://github.com/weikanggong/SuperBigFLICA) 由使用者在许可范围内独立运行。此处没有附带原版源码。
