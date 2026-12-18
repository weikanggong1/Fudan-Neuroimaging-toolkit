# 联影 DICOM 转换后的参数校验

## 功能和处理顺序

本模块连接 DICOM 转换与 HEAD BIDS 整理。检查输入可以是一份刚完成的 dcm2niix 输出，也可以是一例已整理的 BIDS 访视。它逐卷对照原图，补上有证据的参数，保留需要人工核实的字段。常规结构像与无对应规则的序列沿用原有采集参数。模块只用 pydicom、NumPy 和 nibabel 读写，调用 FNIT 共用的扫描仪 QSM 单位校验，这一步无需 GPU 或外部预处理软件。

```mermaid
flowchart LR
  A[单次检查的 DICOM] --> I[按研究、系列、实例索引]
  B[转换后 NIfTI 和 JSON] --> M[匹配系列与图像类型]
  I --> M
  M --> E[逐卷核对 EPI 拼图和坐标]
  M --> P[确认 ASL 角色和采集顺序]
  M --> Q[校验 QSM 存储及逐像素一致性]
  E --> O[独立输出及字段审计]
  P --> O
  Q --> O
  O --> R[BIDS 整理或补录]
```

## Python 调用

安装依赖时，在 FNIT 环境执行 `conda install -c conda-forge pydicom=3`。以下两个例子分别演示转换中和已有 BIDS 两种入口。请使用不含姓名或检查号的文件名及输出标签。

```python
from pathlib import Path
from fnit.head_fnit.uih import merge_uih_sidecars

# 一次原始检查。允许下设子目录。
dicom_root = Path("input/dicom")
# 已转换的 NIfTI 和同名 JSON，位于同一层级。
converted_directory = Path("work/converted")
report = merge_uih_sidecars(
    dicom_root=dicom_root, bids=converted_directory,
    flat=True, workers=1, output_dir="work/checked",
)
print(report["records"])  # 逐个受支持系列的校验状态

# 已整理访视。省略 output_dir 只检查，不写文件。
visit_report = merge_uih_sidecars(
    dicom_root=dicom_root, bids="input/bids", subject="sub-01",
    session="ses-01", supplemental="input/supplemental", workers=1,
)
```

| 参数 | 类型、默认值与作用 |
| --- | --- |
| `dicom_root` | 路径。只传一个 StudyInstanceUID 对应的检查，递归识别 UIH MR。 |
| `bids` | 路径。默认指向 BIDS 根目录。`flat=True` 时指向 dcm2niix 输出目录。影像可用 `.nii` 或 `.nii.gz`，要有同名 JSON。 |
| `subject` | 字符串，默认空。BIDS 模式必填，支持带或不带 `sub-` 前缀。 |
| `session` | 字符串，默认空。多访视目录需明确 `ses-` 标签，无访视层级的 BIDS 可省略。 |
| `supplemental` | 可选路径。与 BIDS 按相同受试者及访视层级组织，包含 `scanner/` 或 `perf_pending/` 等补充序列。 |
| `output_dir` | 可选路径。省略时只审计。写出时给一个未使用且独立于输入树的目录。 |
| `workers` | 1–8 的整数，默认 1。索引读取线程数，影像核验逐序列执行。 |
| `flat` | 布尔值，默认 `False`。开启后处理转换目录顶层，保留原文件名。 |

## 命令行及原转换程序

```bash
# 对照用 dcm2niix 命令。先建立空目录，再执行转换。
mkdir -p work/converted
dcm2niix -b y -ba y -z y -f 's%s_e%e' -o work/converted input/dicom

# 供 BIDS 整理步骤读取 work/checked/converted
python -m fnit.head_fnit.uih --dicom-root input/dicom \
  --bids work/converted --flat --output-dir work/checked --workers 1

# 对已有 BIDS 另存一份校验结果
python -m fnit.head_fnit.uih --dicom-root input/dicom \
  --bids input/bids --subject sub-01 --session ses-01 \
  --supplemental input/supplemental --output-dir work/visit
```

## 输出和证据

输出目录根部的 `uih_audit.json` 与 Python 返回值一致。`mode` 标明转换目录或 BIDS 模式。`uih_instances`、`uih_series`、`sidecars` 分别记录 UIH MR 实例、系列编号和可配对的 JSON 数量。`index_seconds` 和 `seconds` 为索引与全程墙钟秒数。`records` 仅列有适用规则的系列。`status` 为 `verified` 表示通过图像和字段交叉验证，`pending` 列出仍待核实的内容。`added`、`verified`、`corrected` 分别列出新增、原值吻合与明确纠正的字段。`withheld` 列出转换阶段移除的未证实参数，`source` 给出参考 DICOM 标签。未确认的 EPI 读出和 ASL 延迟不进入转换副本。对已有 BIDS 仅作提示，保留原有人工核定的参数。输入侧车与原始像素、方向或数值存在明确冲突时中止写出，避免把两次不同检查合并。

- `converted/` 供下一步整理脚本读取。已整理模式下，`bids/` 和可选的 `supplemental/` 仅包含本次访视的 NIfTI、JSON、梯度文件和 TSV，保留原相对层级。使用它们时保留数据集顶层原有说明及参与者表。
- 输出副本不更改 NIfTI、梯度向量及原始 DICOM。自动去除常见身份字段和绝对采集时间。输出仍按受控研究数据管理，转出前另查文件名、协议自由文本、TSV 和 NIfTI 头。
- 联影 VFrame 按 `(0065,1050/1051)` 的切片位置重排。DICOM LPS 坐标转为 RAS，逐层投影到 NIfTI 仿射网格，逐卷核对像素。由层时刻减本卷最早时刻给出秒数，并处理跨午夜。卷间同层波动不超过 2 ms 才补充缺失的 `SliceTiming`。dcm2niix 已有值与逐卷中位数最大差在 16 ms 以内时保留原值，审计文件报告实测误差。`(0065,100D)` 的多带系数还需与每组同时采集的层数一致。`(0065,1051)` 各层中的 `(0065,100C)` 一致时，仅在审计文件记录 rest/active 卷数。任务类型由研究设计确定。
- `PhaseEncodingDirection` 由 `(0018,1312)`、DICOM 方向余弦、NIfTI 网格正负方向和 `(0065,1058)` 共同确定。`(0065,1005)` 显示文本不决定极性。`(0019,1028)` 是采集矩阵对应的相位带宽。有效回波间隔为 `1 / (带宽 × 采集相位矩阵)` 秒，再乘以 `重建相位矩阵 − 1` 得 `TotalReadoutTime`。UIH EPI 同时有 `(0018,9082)` 时需与推算结果吻合。DWI 用 `(0065,1009)` 与已有 `.bval` 对照，只容许显示舍入误差。
- ASL 要求一对唯一 control 和 label 系列。`(0065,102D)` 中明确的 Ctrl/Tag、PLD 毫秒数必须与 ImageType、`(0018,0082)` 相符。`LabelingDuration` 来自 `(0018,9258)`，`RepetitionTimePreparation` 来自 `(0018,0080)`，均以秒表示。转换阶段按原始实例序号组成完整卷，`UIHASLContext` 给出每个系列的角色，`UIHASLVolumeOnsets` 为每卷相对本对系列首帧的秒数。同角色同延迟的同刻卷保留原顺序。合并时依此稳定排序，写 `*_aslcontext.tsv` 和逐卷 `PostLabelingDelay`，不把两个中间键带入正式侧车。若 dcm2niix 将标记时长写成单一延迟，按双证据纠正并记录。无明确记录时 `ArterialSpinLabelingType` 和 `BackgroundSuppression` 保留待核实。只见差分图或 CBF 时不能复原原始配对。
- 扫描仪 QSM 由 `fnit.head_qsm.annotate_uih_qsm` 核对每层 `(0061,1112)`、`(0065,1073)` 内嵌单位、`(0065,1053)` 存储参数、像素正负、缩放与全体素值，再写 `Units`、`UnitSource`、`UnitsConfirmed`、`UIHStorage` 和 `ImageSHA256`。验证为 ppb 的存储值无需再乘 1000。物理极性需另行确认。

## 两例实测及版本记录

首版在保留原转换文件的前提下增加联影私有字段核验和补录。后续优化把索引截在 DICOM 组 0020，仅读取定位所需字段，并让同一网格的 ASL 对共享一次原始图像解码。下表列出最终版本在两个独立检查上的单次墙钟耗时。环境为 Python 3.11、pydicom 3.0.1、nibabel 5.4.2，索引使用单线程。对照为既有 dcm2niix 输出，计时从读取 DICOM 头和转换文件开始，至独立输出写成结束。两个入口针对同一组影像，不能将体素数重复累计。

| 检查和入口 | UIH 实例 | NIfTI/JSON 对 | 索引秒 | EPI 秒 | ASL 原图秒 | QSM 秒 | 全程秒 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A 转换后 | 13,294 | 136 | 15.49 | 7.63 | 4.01 | 1.26 | 36.54 |
| A 已整理 | 13,294 | 73 | 14.11 | 7.67 | 4.02 | 1.21 | 29.83 |
| B 转换后 | 8,773 | 64 | 11.12 | 3.33 | 无配对 | 2.82 | 20.96 |
| B 已整理 | 8,773 | 55 | 8.80 | 3.38 | 无配对 | 2.72 | 18.88 |

全程还包含副本写出、侧车检查等操作。上游 dcm2niix 转换时长不计入本表。两入口分别对照输入 SHA-256，转换阶段 200/200 份影像、已整理阶段 128/128 份影像均保持字节一致。自动测试覆盖跨午夜、相位符号、私有创建者、重复序列、错误时序和待核实字段隔离等 11 项条件。

| 逐卷复核结果 | 检查 A | 检查 B |
| --- | --- | --- |
| BOLD | 300 卷，j−，读出 26.10 ms | 240 卷，j，读出 21.105 ms |
| 扩散和反向参考 | 100 卷 j，1 卷 j−，43.60 ms | 65 卷 j，2 卷 j−，31.35 ms |
| b 值及顺序一致 | 100/100 | 65/65 |
| 原图层时刻与原转换侧车最大绝对差 | 11.12 ms | 11.38 ms |
| ASL | 30 对，5 个延迟，标记 1.8 s | 有 M0 和派生图，无原始配对 |
| QSM | 116 层，5,196,800 体素，ppb | 200 层，20,480,000 体素，ppb |
| 与源 DICOM 逐体素完全一致的 EPI、配对 ASL 及 QSM | 229,808,420/229,808,420 | 96,005,120/96,005,120 |

检查 A 的两个 ASL 系列在原转换侧车中均将 1.8 s 写为单一延迟。恢复后的延迟依次为 0.5、1、1.5、2、2.5 s，各 6 对。两组单带参考像原有读出值分别为 384.635 和 337.378 秒，均缺少可核实的 VFrame 读出信息，已在转换副本中移除并登记。两次 BOLD 均可在同一卷的不同层看到相反的 rest/active 标记，任务标签沿用研究者指定的静息态。这里的准确性只反映原图保真及参数的一致性。

## 参考资料

- [dcm2niix 对联影私有标签和 EPI 时间参数的说明](https://github.com/rordenlab/dcm2niix/blob/master/UIH/README.md)，[DICOM 解析代码](https://github.com/rordenlab/dcm2niix/blob/master/console/nii_dicom.cpp) 和 [相位极性复核记录](https://github.com/rordenlab/dcm2niix/issues/410)。
- [BIDS MRI 规范](https://bids-specification.readthedocs.io/en/stable/modality-specific-files/magnetic-resonance-imaging-data.html)。
- Li X, Morgan PS, Ashburner J, Smith J, Rorden C. The first step for neuroimaging data analysis. Journal of Neuroscience Methods, 2016. [DOI](https://doi.org/10.1016/j.jneumeth.2016.03.001)。

