# FNIT_Head_orig

静息态默认回归 WM、CSF、6 个刚体参数和 6 个一阶差分。MNI、fsLR、CIFTI 和 FC、振幅都基于回归后时序。批次请使用新目录。详见[模型、文件位置与两例验证](../head_regress/README.md)。

联影原始数据先做 [DICOM、ASL 配对与校准核查](../head_asl/README.md) 和 [QSM 的 ppb 核验](../head_qsm/README.md)。两套流程从同一份 BIDS 及 supplemental 读取已核验的输入。未确认校准的 ASL 定量项保留 `nan`，独立信号统计见 `perf/asl_signal_regions.csv`。

对同一次 BIDS 访视，研究者可以并列查看原软件结果和 [FNIT_Head_fnit 的 PyTorch 结果](../head_fnit/README.md)。两者使用相同的模态目录、体素图命名、表格列和质控入口。软件实现、配准目标和部分指标定义仍有差异。

[从 BIDS 运行原软件](../../validation/FNIT_Head_orig/USAGE.md) · [软件与本地资源](../../validation/FNIT_Head_orig/reference/CONFIGURATION.md) · [TOF 数据与算法](../../validation/FNIT_Head_orig/reference/MRA.md)

```mermaid
flowchart TD
    A[BIDS 单次访视] --> B[独立验证目录内的原软件预检]
    B --> C[全脑 T1、T2、FLAIR 与皮层重建]
    B --> D[多壳或单壳扩散、静息态体积与表面]
    B --> E[多回波、SWI、QSM、ASL 和可选 TOF]
    C --> F[原软件归档与终检]
    D --> F
    E --> F
    F --> G[补充图与校验记录]
    F --> H[FNIT_Head_orig 统一输出]
    G --> H
    H --> I[原空间、MNI 体素图、表型、质控图册]
```

## 两种使用场景

### 已有参考归档

FNIT 包内入口只读取已完成的参考访视，用 nibabel 检查几何和格式。无需调用外部影像程序。使用主页的 Conda 环境，运行下例前先在终端设置所示环境变量。

```python
import os
from pathlib import Path
from fnit import FNIT_Head_orig

# REFERENCE_VISIT 指向已完成终检的 sub-标签/ses-访视
source_visit = Path(os.environ["REFERENCE_VISIT"])
# 两个环境变量分别代表独立的交付根目录、同次 FNIT 访视
output_root = Path(os.environ["OUTPUT_ROOT"])
comparison_visit = Path(os.environ["FNIT_VISIT"])
destination_visit = output_root / (source_visit.parent.name + "-FNIT_Head_orig") / source_visit.name

# 可选参数省略时为 None。对照访视只参与核对，不会据此填补图像或数值
receipt = FNIT_Head_orig(
    source=source_visit,
    destination=destination_visit,
    mra=os.getenv("MRA_VISIT"),
    peer=comparison_visit,
    qc=os.getenv("QC_FOLDER"),
    supplement=os.getenv("EXTRA_VISIT"),
)
print(receipt["total_maps"], receipt["qc_figures"], receipt["available"])
```

| Python 参数 | 命令行参数 | 格式和用途 |
|---|---|---|
| source | --source | 必填的原软件访视目录，含 mni/finalized.json、体素索引与已完成模态。配置表型时还需 idp/ 的三列表和核验记录。 |
| destination | --destination | 新访视目录。默认在原软件归档根目录旁的 head/sub-标签-FNIT_Head_orig/ses-访视，禁止覆盖。 |
| mra | --mra | 可选的同一访视独立 TOF 补充目录。校验原 T1、脑掩膜、变换及完成记录。归档已有 TOF 时省略。 |
| peer | --peer | 可选 FNIT_Head_fnit 访视，比较表型键和缺失状态、MNI 路径、形状、组名及分辨率，差异写入 validation/layout.json。 |
| qc | --qc | 可选的分项图目录。final.json 需绑定访视和表格哈希，或提供 qc_manifest.json，含 visit、source_receipt 和从 PNG 文件名到 SHA-256 的 files。 |
| supplement | --supplement | 可选的同访视补充目录。每个已完成子任务含 complete.json、终检哈希、文件和网格索引。 |
| 仅命令行 | --verify | 读取成品，核对文件集合、逐文件 SHA-256、体素索引、表型哈希。与 --source 二选一。 |

```bash
# 使用不同于 Python 示例的新目标目录
FNIT_Head_orig --source "$REFERENCE_VISIT" --destination "$NEW_VISIT" --peer "$FNIT_VISIT"
FNIT_Head_orig --verify "$NEW_VISIT"
```

返回字典记录 subject、session、schema、available、scalar_available、network_available、idp_sha256、qc_figures、maps、total_maps、series 及 verified。它们依次记录访视、总行数、有效行数及其标量与网络组成、哈希、质控图数、各类与全部体素图数、时序形状和验证时间。无表型时 schema 为 0，idp_sha256 为空。

### 从 BIDS 生成原软件结果

原软件的依赖和启动命令独立放在 validation 中。按[配置说明](../../validation/FNIT_Head_orig/reference/CONFIGURATION.md)安装已获许可的程序、模型和模板。指定 HEAD_REFERENCE_ROOT 后，默认子目录是 bids、supplemental 和 tools。需要表型时另设 HEAD_IDP_DIR。影像模式只生成影像、质控及其记录。命令行参数、默认值和示例详见[启动说明](../../validation/FNIT_Head_orig/USAGE.md)。

```bash
# 在源码仓库根目录操作。SUBJECT 和 SESSION 是 BIDS 标签
driver=validation/FNIT_Head_orig/FNIT_Head_orig.py
python -B "$driver" --subject "$SUBJECT" --session "$SESSION" --cpus 16
python -B "$driver" --subject "$SUBJECT" --session "$SESSION" --cpus 16 --execute
```

| 输入 | 对照流程与文件 |
|---|---|
| 全脑 T1w、可用的全脑 T2w 和 FLAIR | 不做 GDC。T1 配准和组织分割，FLAIR 刚体配准与 BIANCA，FreeSurfer 皮层与深部亚区。原空间图和重建在 anat/。 |
| 多壳 NODDI 或符合条件的单壳 DTI64 | NIfTI、bval、bvec、扫描 JSON 与反向 b0。TOPUP、EDDY、张量、可用时的 AMICO、BEDPOSTX、AutoPtx 与 TBSS。常规 DWI 跳过。原空间结果在 dwi/。 |
| 静息态 BOLD | 四维时序与可用场图或反向编码信息。原生 BOLD 经 ICA-AROMA、高通及联合回归后再输出 MNI 体积，皮层采用 MSMSulc 与 fsLR。func/ 含原空间参考和网络结果，标准表面时间序列在 mni/func/surface/。 |
| 多回波幅度、厂商 SWI 和 QSM | gre/ 含衰减拟合、R2*、T2* 及厂商图。QSM 统一成 ppb 后按脑室 CSF 归零，按区取中位数。 |
| ASL | perf/ 含差分、配准、可用的延迟或厂商图。条件模型只在显式给出参数时拟合。未校准时不填写定量表型。 |
| 三维 TOF | mra/ 含原图、响应、血管候选、骨架、变换、度量和投影。缺少原图时在 validation/skipped.json 留记录。 |

其余目录供两套结果共用分析代码。

- `mni/voxel_files.tsv` 按路径定位标准图，含模态、名称、分辨率、形状、非零数、插值、来源和 SHA-256。DWI、TBSS、束图及 fMRI 采用 2 mm，其他体素图采用 1 mm。表面 CIFTI 不计入体素图数。完全相同的 AD 和 L1 只保留 L1。
- `idp/*_desc-UKB_idp.csv` 采用 UKB field id、IDP name、Value 三列。网络每边或节点一行，缺失写成小写 nan。missing.csv 和 audit.json 用于追查原因。私有字典、标识、数值和影像均由本地提供。
- `qc/index.html` 是离线图册。打开 01_multimodal.png 并列检查同一 MNI 坐标的脑区。FLAIR 叠加橙色分割，TOF 叠加绿色血管候选。ASL 另附差分图。分项图按可用输入显示，原文件在 comparison/。qc/manifest.json 含尺寸与哈希。真实脑图由本地数据生成。
- `validation/` 保留缺失清单、选择记录和交付校验。归档工作目录单独保存。未完成的阶段不会从另一套结果复制。

## 原软件命令

参考脚本会自动准备初始矩阵、掩膜和模板。下列变量对应各自的文件路径。TOF_LOW 为估计刚体变换用的低分辨率 TOF，TOF_HEADER 为其头信息初始矩阵。BOLD_SCALED 为去噪前时序，BOLD_TO_T1 为已有刚体矩阵，T1_WARP 为原软件相对位移场。

```bash
flirt -in "$TOF_LOW" -ref "$T1" -refweight "$T1_MASK" -dof 6 -cost normmi \
  -nosearch -init "$TOF_HEADER" -omat "$RIGID"
applywarp -i "$BOLD_SCALED" -r "$FSLDIR/data/standard/MNI152_T1_2mm.nii.gz" \
  -o "$BOLD_WARPED" --interp=spline --datatype=float -w "$T1_WARP" --rel --premat="$BOLD_TO_T1"
```

参考实现还会给 BOLD 加标准脑掩膜。其他完整调用见[结构](../../validation/FNIT_Head_orig/reference/anatomy.sh)、[扩散](../../validation/FNIT_Head_orig/reference/diffusion.sh)、[体积](../../validation/FNIT_Head_orig/reference/bold.sh)、[表面](../../validation/FNIT_Head_orig/reference/surface.sh)和[调度器](../../validation/FNIT_Head_orig/reference/worker.py)。

## 验证

以下为两个真实访视的工程验证，A 为多壳，B 为单壳。仅 A 有三维 TOF。保留已验收的原软件基础归档，复算变更阶段。基线全流程与分步结果见[配对基准](../head_fnit/README.md#其他模态)。以下时间包含各阶段 I/O，并行运行时不能直接加总。基础全程沿用既有计时，未将补算和打包合并成一次从头计时。

| 环节 | 原软件秒 A / B | FNIT 基线秒 A / B | 配对比较 A / B |
|---|---:|---:|---|
| 结构 | 5374 / 4290 | 208.4 / 185.7 | T1 空间相关 0.9942 / 0.9951 |
| WMH | 202 / 227 | 11.5 / 13.6 | Dice 0.7301 / 0.9315 |
| 皮层重建 | 11513 / 10819 | 221.1 / 185.5 | 分区加权 Dice 0.7444 / 0.7014 |
| 扩散校正、张量和配准 | 4067 / 1897 | 252.2 / 152.9 | FA 空间相关 0.9930 / 0.9909 |
| BOLD 体积 | 4794 / 1926 | 471.4 / 77.1 | 去噪后时间相关中位数 0.7191 / 0.9137 |
| BOLD 表面 | 4847 / 4774 | 373.7 / 358.2 | 参考流程用 MSMSulc，GPU 流程还包括 MSMAll 与 DeDrift |
| 含表型导出的基础全程 | 33551 / 20157 | 2910.3 / 1936.8 | 参照接入 TOF 前的完整运行记录 |

### 本版复验

两份真实访视与 FNIT 原生流程 v12 同次结果逐项核对。体素索引匹配 126/126 与 105/105，文件名、分辨率、形状和仿射一致。两张表各 8,890 行，键、顺序和缺失位置完全一致。各自生成 15 和 12 张质控图。体素强度和表型数值由各自的流程产生。

| 复验项目 | 结果 | 解释 |
|---|---|---|
| 补充去噪前 BOLD 和参考图 | 300 卷从 1619.1 秒降至 200.3 秒，240 卷从 1268.6 秒降至 164.5 秒 | 连续时间块分给 10 个 CPU 进程，单进程与并行的两套图像均逐文件 SHA-256 相同。时间只含这一步。 |
| TOF 的两种分割算法 | 原空间二值候选 Dice 0.797 | 原软件参考用 VesselBoost，原生 FNIT 使用多尺度血管增强，均未对照人工标签。 |
| TOF 变换敏感性 | 两套算法各自配准到 MNI 时 Dice 0.479，统一采用原软件变换时为 0.780 | 独立配准对细血管逐体素重叠的影响显著。重新映射原版掩膜与已交付掩膜差异为 0 个体素。共同变换仅用于检验，未替换任何结果。 |

### 更新记录

- 3.3 新增 TOF 与统一交付。单例原软件 TOF 分支实测配准 64.33 秒，预测和掩膜 49.25 秒，后处理与绘图 20.79 秒，原空间共 134.37 秒，标准空间另用 82.89 秒。同一权重和分块下，独立 CPU 实现与作者模型单次推理各用 40.35 和 48.10 秒，响应平均绝对误差约 3.44 × 10⁻⁹，阈值 0.1 下清理前 Dice 为 1。该比较检验实现一致性，未使用人工血管真值。
- 3.2.1 加入 T2w 与 FLAIR 配准失败检查。两种拟合都未通过时中止依赖分支。
- 3.2 完成双访视基础对照。新版本沿用获验收的结果，AMICO 补算残差时复核三个既有参数图，最大绝对差为零。

## 参考与实现

- Alfaro-Almagro 等，2018，[UK Biobank 影像处理与质控](https://doi.org/10.1016/j.neuroimage.2017.10.034)。[Oxford 参考代码](https://git.fmrib.ox.ac.uk/falmagro/uk_biobank_pipeline_v_1.5)。
- [FSL](https://fsl.fmrib.ox.ac.uk/fsl/docs/)、[FreeSurfer](https://surfer.nmr.mgh.harvard.edu/)、[ICA-AROMA](https://github.com/maartenmennes/ICA-AROMA)、[AMICO](https://github.com/daducci/AMICO)、[HCP Pipelines](https://github.com/Washington-University/HCPpipelines)。
- [VesselBoost 论文](https://apertureneuro.org/article/123217)与[作者代码](https://github.com/KMarshallX/VesselBoost)。
