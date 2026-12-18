# FNIT_Head_orig 原软件对照入口

静息态默认回归 WM、CSF、6 个刚体参数和 6 个一阶差分。MNI、fsLR、CIFTI 和 FC、振幅都基于回归后时序。批次请使用新目录。详见[模型、文件位置与两例验证](../../docs/head_regress/README.md)。

联影原始数据先做 [DICOM、ASL 配对与校准核查](../../docs/head_asl/README.md) 和 [QSM 的 ppb 核验](../../docs/head_qsm/README.md)。两套流程从同一份 BIDS 及 supplemental 读取已核验的输入。未确认校准的 ASL 定量项保留 `nan`，独立信号统计见 `perf/asl_signal_regions.csv`。

本入口将同一 BIDS 访视交给独立安装的原软件，归档通过后补充可计算的对照图，最后调用已安装的 `fnit.head_orig.FNIT_Head_orig` 输出统一目录和质控图册。原软件命令只在本验证工作流运行。

```text
BIDS 访视 → reference/pipeline.py 预检 → 正式计算 → 终检归档
                                                       ↓
统一输出与 qc/ ← fnit.head_orig.FNIT_Head_orig ← reference/match_maps.py
```

## 准备

使用 Linux，安装含 `fnit.head_orig` 的 FNIT 版本以及 [原软件配置说明](reference/CONFIGURATION.md)所列工具。所有软件路径、影像、模型、字典和结果均在代码仓库之外。运行时不要把机密信息写入公开脚本。进入本文件所在目录后，在终端设置下列变量。

- `HEAD_REFERENCE_ROOT` 指向研究工作区的绝对路径。省略时使用当前目录，建议显式设置。
- `SUBJECT`、`SESSION` 分别填写 BIDS 受试者和访视的字母数字标签。可带 `sub-` 和 `ses-` 前缀。
- `FSLDIR` 指向 FSL 安装位置。按需要设置 `FREESURFER_HOME`、`WORKBENCH_BIN` 等。
- 未设置 `HEAD_IDP_DIR` 时执行影像模式，输出影像、变换、质控和验证记录。使用获授权的完整表型资源时，再将该变量设为独立私有目录。不同模式需要使用不同的原始归档根目录。

## 从 BIDS 运行

默认只执行输入和软件预检。正式运行前可核对参考源码完整性。

```bash
(cd reference && sha256sum --check --quiet CODE.sha256)
python -B FNIT_Head_orig.py --subject "$SUBJECT" --session "$SESSION" --cpus 16
```

检查预检列出的可用模态及跳过原因。确认输入后增加 `--execute`。正式运行会再次预检，随后执行全流程、适用的补充计算和目录转换。

```bash
python -B FNIT_Head_orig.py --subject "$SUBJECT" --session "$SESSION" \
  --bids "$HEAD_REFERENCE_ROOT/bids" \
  --supplemental "$HEAD_REFERENCE_ROOT/supplemental" \
  --tools "$HEAD_REFERENCE_ROOT/tools" \
  --out "$HEAD_REFERENCE_ROOT/derivatives/head-reference" \
  --cpus 16 --execute
```

| 参数 | 作用 |
|---|---|
| `--subject`、`--session` | 受试者标签必填。访视默认 `01`。每次仅处理一个访视。 |
| `--bids` | BIDS 根目录，默认工作区下的 `bids`。包含 `dataset_description.json` 与受试者、访视子目录。 |
| `--supplemental` | 补充扫描图根目录，默认工作区下的 `supplemental`。使用与 BIDS 一致的访视层级。 |
| `--tools` | 外部软件资源、模板、协议和模型目录，默认工作区下的 `tools`。 |
| `--out` | 原软件独立归档根目录，默认 `derivatives/head-reference`。原始归档会保留。 |
| `--destination` | 统一结果的完整访视路径，须为新目录。默认在 `--out` 的同级 `head/sub-<标签>-FNIT_Head_orig/ses-<访视>`。 |
| `--cpus` | 原软件调度的 CPU 预算，默认 32，范围为 1 至 128。 |
| `--t1-fnirt-mm` | T1 非线性配准估场分辨率，取 1 或 2 mm，默认读取 `HEAD_T1_FNIRT_MM`，未设置时取 1。 |
| `--gradient-frame` | 扩散梯度方向，默认 `rotated` 使用校正后方向。`ukb` 仅用于按原始方向复核参考方法。 |
| `--rmse` | 可选，同访视 AMICO 独立重拟合目录。程序核对三个模型参数图一致后再使用其残差图。 |
| `--blood-t1`、`--label-duration` | 可选条件 ASL 的血液 T1 和标记时长，单位为秒。须同时给出有限正值。 |
| `--mra` | 可选，主归档没有 TOF 时提供同访视已核验的补充 MRA 目录。主流程已处理 TOF 时省略。 |
| `--peer` | 可选，同访视 FNIT 结果目录，仅用于输出布局核对。 |
| `--qc` | 可选，同访视原软件质控目录，含 `qc_manifest.json` 或与表型导出匹配的 `final.json`。 |
| `--execute` | 启动正式计算，省略时不创建结果。 |

## 补充计算及验收

入口仅按原始归档的完成记录选择补充计算。可用的结构像、扩散、静息功能和灌注分别对应 `anatomy`、`diffusion`、`functional` 和 `perfusion`。静息体积序列超过 101 个时间点且两份组模板齐备时，再运行 `dual` 双重回归。缺少可选依赖时，会在终端说明跳过原因。已选任务运行出错或核验失败会停止转换，避免将不完整结果标记为成功。

ASL 不填默认生理参数。只有同时显式提供两项参数、具备原始配对差分和至少 3 个延迟且每个延迟至少有 2 对观测、并可导入条件模型时才做条件拟合。条件结果用于敏感性分析，不据此填写绝对 CBF 或表型。其余情况仍按输入保留可计算的差分或有效范围。

统一结果的 `mni/voxel_files.tsv` 列出标准空间体素图，`qc/` 提供可用质控图及图册，`validation/` 包含交付收据与哈希记录。启用表型资源后，`idp/` 保存表格和缺失说明。补充图使用临时访视目录，转换时由适配器核对收据和文件哈希并复制到统一结果。已有目标目录不会被覆盖。

已有完整归档时，可直接使用同一 Python 适配器。下面的示例只转换已有文件，需用对应步骤生成的补充目录时，另传 `supplement`。

```python
import os
from pathlib import Path
from fnit.head_orig import FNIT_Head_orig

# 两个环境变量分别给出已验收访视和待创建的新访视路径。
source_visit = Path(os.environ["SOURCE_VISIT"])
destination_visit = Path(os.environ["DESTINATION_VISIT"])
receipt = FNIT_Head_orig(source=source_visit, destination=destination_visit)
```
