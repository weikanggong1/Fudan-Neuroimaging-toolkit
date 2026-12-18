# 联影 DICOM 的 ASL 转换核对与区域统计

本入口用于一次 HEAD 访视。它在初转完成后复核原始 DICOM、NIfTI 和 `aslcontext.tsv` 的空间与时间顺序，补充有依据的 BIDS 字段，同时验证 [QSM 数值和 ppb 单位](../head_qsm/README.md)。两套处理流程共用这份记录。完整 ASL 可由 BIDS 的 `perf/` 读取，缺少必填字段的原始配对数据保留在 `supplemental/sub-*/ses-*/perf_pending/`。扫描仪重建图放在同访视的 `scanner/`。

```mermaid
flowchart TD
    D[单次检查的 DICOM] --> U[解析私有字段与标准字段]
    N[转换后的影像和体积顺序] --> V[核对空间坐标、逐卷像素和文件摘要]
    U --> V
    V --> J[ASL 审查记录及已证实的 JSON 参数]
    J --> A[原软件流程或原生 FNIT]
    A --> R[差分、配准、脑区均值、覆盖和 QC]
    R --> S[独立信号统计 CSV]
    R --> Q{该定量指标的证据完整}
    Q -->|是| I[写入有单位的定量指标]
    Q -->|否| M[正式指标为 nan 并记录缺项]
```

## Python 调用

在项目 Conda 环境中安装 `pydicom>=2.4,<4`，其余依赖见仓库根目录环境文件。DICOM 按访视单独存放，先完成常规的格式转换及 BIDS 文件分组。在批量脚本中将联合检查放在写完影像之后，发布到下游之前。

```python
from pathlib import Path
from fnit.head_asl import audit_directory, bids_metadata
from fnit.head_asl.visit import annotate_visit
from fnit.head_asl.bind import verify_audit

dicom_directory = Path("incoming/visit")
bids_root = Path("study/bids")
supplemental_root = Path("study/supplemental")

# 单独查头。这里的字段可能不足以发布为完整 BIDS ASL
audit = audit_directory(dicom_directory, workers=4)
observed_metadata = bids_metadata(audit)
print(audit["missing"], audit["calibration_missing"])

# 正式转换钩子还会核对原始像素和配对顺序
result = annotate_visit(dicom_directory, bids_root, "Example", session="01",
                        supplemental=supplemental_root, workers=4)
visit = Path("sub-Example/ses-01")
verified = verify_audit(supplemental_root / visit, bids_root / visit)
```

## 命令行与原软件

```bash
# 仅核查扫描参数。输出文件应放在原始 DICOM 树外
python -m fnit.head_asl --dicom-dir "$DICOM" --out "$AUDIT_JSON" --workers 4

# 先核对，确认后去掉 --check-only，以便写回已支持字段
python -m fnit.head_asl.visit --dicom-dir "$DICOM" --bids "$BIDS" --subject "$SUBJECT" --session "$SESSION" --supplemental "$SUPPLEMENTAL" --check-only
python -m fnit.head_asl.visit --dicom-dir "$DICOM" --bids "$BIDS" --subject "$SUBJECT" --session "$SESSION" --supplemental "$SUPPLEMENTAL"
```

| 输入或选项 | 含义 |
|---|---|
| `dicom_dir`、`--dicom-dir` | 一次检查的原始目录。Python 也接受原始文件列表，传入清单时需包括完整的目标系列。 |
| `bids`、`--bids` | 已分组的 BIDS 根目录。对照、标记图以实际采集顺序合成四维 ASL，独立 M0 保留三维。 |
| `subject`、`session` | 受试者和访视字母数字标签，支持带前缀。访视默认 01。命令行对应 `--subject` 和 `--session`。 |
| `supplemental`、`--supplemental` | 默认 BIDS 同级 supplemental。灰阶单延迟数据使用 `*_ASLM0`、`*_ASLsubtraction`、可选 `*_ASLcbf`。RGB 图只用于展示。 |
| `workers`、`--workers` | 1 至 16 个目录筛查线程，默认 4。 |
| `series_number`、`--series-number` | 仅供 QSM 多序列选择。ASL 同一角色有多套序列时应先拆分。 |
| `check_only`、`--check-only` | 默认关闭。打开后仅检查，不修改转换文件。 |
| `--out` | ASL 单独查头的审查 JSON 目的文件，未绑定 NIfTI。 |
| `parse_asl_slice(ds)`、`audit_asl(datasets)` | 接受一个 pydicom Dataset 或可迭代的所有切片。前者返回单层摘要，后者执行跨层、跨卷和跨序列核对。 |
| `bids_metadata(audit)` | 返回已确认 ASL 字段的副本。 |
| `bind_asl(audit, extra, session=None, check_only=False)`、`verify_audit(extra, session=None)` | 面向已进行独立像素核对的初转程序。extra 和 session 分别是补充目录和原始 BIDS 的访视目录。绑定或复核同一组图像、时序和摘要。单独绑定命令为 `python -m fnit.head_asl.bind --dicom-dir "$DICOM" --extra "$EXTRA_VISIT" --session-dir "$BIDS_VISIT"`。优先使用包含像素比对的联合入口。 |

原软件初转可执行 `dcm2niix -b y -z y -o "$CONVERTED" "$DICOM"`。分组后按上面的联合入口复查。定量参考工具为 [BASIL](https://asl-docs.readthedocs.io/en/latest/)。原软件和原生流程分别按[原软件入口](../../validation/FNIT_Head_orig/USAGE.md)和[原生入口](../head_fnit/README.md)运行。仅在标记方法、校准、重复次数和时间参数均确证时，参考流程使用类似以下的多延迟命令。变量由流程从核验后的配置生成，TI 是 PLD 加标记时长，时间单位为秒，TE 按工具要求用毫秒。

```bash
oxford_asl -i "$DELTA_M" -o "$OUTPUT" --iaf=diff --ibf=tis --casl --fixbolus --spatial --cmethod=voxel -m "$MASK" --tis="$INVERSION_TIMES" --bolus="$LABELING_DURATION" --rpts="$REPEATS" -c "$M0" --tr="$M0_TR" --te="$ECHO_TIME_MS" --alpha="$EFFECTIVE_EFFICIENCY" --cgain="$M0_GAIN" --t1="$TISSUE_T1" --t1t="$TISSUE_T1" --t1b="$BLOOD_T1"
```

## 输出和解释

- `asl_dicom.json` 在补充访视目录下。包含 `series`、`context`、`source_volumes`、`asl`、`m0`、`images_sha256`、`missing` 及 `calibration_missing`。所有时刻均为相对时间。二进制私有头、UID 和绝对采集时刻不输出。关键信息冲突时终止，已有合法 JSON 的其他字段保留。
- 联影 `(0065,102D)` 记录图像角色和延迟。`(0065,1073)` 中的 ASLType 数值 0、1、2、3、4 分别对应 M0、label、control、deltam、CBF。与 ImageType、图像类型、层位置和采集顺序交叉核对。它不能说明 CASL、PCASL 或 PASL。对照和标记的脉冲串时长单独与 `(0065,1074)` 交叉核对。其他未获定义的数值如 `(0065,1075)` 不代作标记效率。
- `perf/asl_signal_regions.csv` 逐区域、逐延迟存储观测信号，列为 Region、Measure、PLD_s、Value、Units、Nvoxels、Source。ΔM 为 control 减 label 或已有减影。ΔM/M0 为有效体素比值的均值。条件模型使用假设时，其相对信号和 ATT 单列。未校准的厂商图均值以原存储尺度记录。各项均不占用正式定量编号。
- `idp/` 的三列主表仅接收有定量依据、有效支持和相应质量检查的结果。证据缺失时相应行写小写 `nan`。CBF 采用 mL/100 g/min，ATT 采用 s。没有厂商单位和缩放依据时，灰阶图不能直接作为定量 CBF。单延迟差分无法独立拟合多延迟 ATT。两例均保留原有未校准状态。
- `mni/perf/` 保存 1 mm 图和覆盖信息。QC 对照源图、M0、减影及配准边界，条件结果不作为绝对灌注。带真实影像的示例仅在授权交付目录中保存。

## 两次真实访视验证

全目录核对使用 6 个线程。已有清单筛选后仅查 ASL 使用 8 个线程，以下为一次墙钟实测。两种方式得到相同的头信息。联合入口还逐像素核验所有关联的单色图，不从 RGB 反推定量数值。

| 检查项目 | 5 T 多延迟 | 3 T 单延迟 |
|---|---:|---:|
| 全部 DICOM 实例 | 13,294 | 8,773 |
| ASL 实例 | 2,272 | 136 |
| 全目录审查 | 121.93 s | 67.45 s |
| 仅 ASL 文件清单 | 36.54 s | 2.07 s |
| 整例分组及联合核查，复用初转图 | 47.70 s | 26.84 s |
| 可核实 PLD | 0.5、1、1.5、2、2.5 s | 1.8 s |
| 采集 | 每延迟 6 对，共 30 对，标记时长 1.8 s | 独立 M0、差分、灰阶 CBF 和 RGB，没有完整原始配对 |
| 正式定量项可用数 | 0 / 50 | 0 / 50 |

两例均无法确认标记方案、背景抑制、有效标记效率、M0 相对增益和个体弛豫参数。第二例还缺标记时长和实际配对数。BIDS 校验仅覆盖已发布到 raw BIDS 的数据，两例均无错误。补充目录中的待确认 ASL 并未按完整 BIDS ASL 发布。

## 两套算法的对照

| 信号 | 配对行数 | Pearson r | 平均绝对差 |
|---|---:|---:|---:|
| 5 T ΔM | 125 | 0.960 | 1.031，扫描仪单位 |
| 5 T ΔM/M0 | 125 | 0.923 | 0.000475，比例 |
| 5 T 条件 ATT | 25 | 0.946 | 0.0476 s |
| 5 T 条件相对灌注 | 25 | 0.955 | 2.210，差分单位每秒 |
| 3 T ΔM | 25 | 0.973 | 2.553，扫描仪单位 |
| 3 T 厂商信号 | 25 | 0.915 | 3.296，未标定单位 |

两流程分别在 ASL 和 T1 网格汇总，按区域、指标和延迟相同的行比较。这是两次访视内的空间相关性。5 T 条件拟合沿用血液 T1 为 1.971 s 的假设，未用于正式定量。原软件路径的 106 个边界体素超出原 M0 体素中心覆盖范围，虽然重采样后为正值，计算比值时仍应剔除。修复后 ΔM/M0 的相关性从 0.499 提高至 0.923。

| ASL 模块，5 T / 3 T，秒 | 原软件 | FNIT |
|---|---:|---:|
| 准备配对或导入 | 23.95 / 6.31 | 计入下方配准 |
| 配准及原软件区域映射 | 273.12 / 360.04 | 14.08 / 6.93 |
| 原软件 1 mm 输出或 FNIT 信号处理 | 131.56 / 73.68 | 32.10 / 11.95 |
| FNIT 区域统计 | 已计入配准 | 5.22 / 4.35 |
| QC | 6.18 / 5.25 | 6.98 / 5.57 |

参考计时来自首次 ASL 运行，另行复核边界掩膜和条件补充表，未把复核耗时计入分支。FNIT 两例 ASL 运行分别为 55.19 和 26.92 秒，另计 QC。各阶段执行内容不同。参考流程共对照 43 张影像，原生流程另复核 20 张 MNI 图及原有 75 项区域值，均与各自既有结果一致。其余模态复用既有结果。

## 更新记录与参考

此前版本支持配对差分及条件拟合。本次增加逐层私有字段交叉核验、体素对应检查、影像摘要、独立区域信号表及校准缺失记录。历史全程耗时和输出差异见[两流程验证索引](../BENCHMARK_INDEX.md)。参考 [BIDS ASL 规范](https://bids-specification.readthedocs.io/en/stable/modality-specific-files/magnetic-resonance-imaging-data.html#arterial-spin-labeling-perfusion-data)、[DICOM MR ASL](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.8.13.5.14.html)、[单延迟推荐方案](https://pmc.ncbi.nlm.nih.gov/articles/PMC4190138/)、[BASIL 校准说明](https://asl-docs.readthedocs.io/en/latest/aslcalib.html)及 [dcm2niix](https://github.com/rordenlab/dcm2niix)。
