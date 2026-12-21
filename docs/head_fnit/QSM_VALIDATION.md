# HEAD FNIT 的 QSM 单位、参考值和空间配准

厂商 QSM 先统一为 ppb，再以侧脑室脑脊液为零点。处理保留输入正负号。现有两个联影系列的私有字段说明了存储单位，尚未独立标定磁化率的物理极性。非联影也支持[从幅相重建三维磁化率图](../head_qsm/RECONSTRUCTION.md)。

```mermaid
flowchart LR
    A[厂商 QSM 和 JSON] --> C[读入图像缩放和单位]
    B[联影单帧 DICOM] -->|逐层核对| A
    C --> D[原空间 ppb 图]
    Q[非联影配对幅相] --> R[FNIT V-SHARP 和 iLSQR] --> D
    E[首回波和 T1] --> F[GRE 到 T1 刚体配准]
    D --> G[侧脑室 CSF 取样]
    F --> G
    G --> H[原空间扣除 CSF 参考值]
    H --> I[T1 空间 14 区]
    H --> J[MNI 1 mm 及 2 区]
    I --> K[区域中位数和 QC]
    J --> K
```

## 输入和单位

- 完成区域计算需有全脑 T1w 和至少 2 个同网格 MEGRE 幅度回波，`EchoTime` 按秒递增。厂商图和首回波应当同网格。本次两例的回波数分别为 8 和 7。
- 标准补充输入为 `supplemental/sub-example/ses-01/scanner/sub-example_ses-01_QSM.nii.gz` 及相邻的 `sub-example_ses-01_QSM.json`，也支持 `.nii`。对转换器的其他文件名，可直接向 `annotate_uih_qsm` 提供文件路径。进入整套流程前在独立补充目录使用标准名称。
- `Units` 指 nibabel 应用 NIfTI 缩放后图像的单位。声明为 `ppb` 保留数值，声明为 `ppm` 乘 1000 一次。缺单位、同时声明冲突单位、显式标记未确认或已记录的图像哈希不符会阻止使用该图。未采集 QSM 时相关表项保留 `nan`。
- 对已验证的联影格式，核对每层 `(0061,1112)` 及 `(0065,1073)` 中的单位，结合 `(0065,1053)`、有符号 16 位像素、空间方向和数值逐点比对。`pixel_store_scale = 1000` 与约为 0.001 的私有缩放互为倒数，两者均作为存储证据保留。源图已为 ppb，倍率为 1。
- `load_ppb` 返回三维 float32 数组和来源字典，包含输入单位、所用倍率、单位依据、原图及侧车 SHA-256。`annotate_uih_qsm` 返回核验记录，在 `check_only=False` 时为目标图补写同名 JSON。NIfTI 保持不变。

## Python

```python
from pathlib import Path
from fnit import FNIT_Head_fnit
from fnit.head_qsm import annotate_uih_qsm, load_ppb

study = Path("/data/study")
supplemental = study / "supplemental"  # 使用可写的补充输入副本
scanner = supplemental / "sub-example/ses-01/scanner"
image = scanner / "sub-example_ses-01_QSM.nii.gz"
series = study / "dicom/sub-example/ses-01/QSM"  # 指向同一访视、同一序列

# 已有可信 Units 时可直接读图。联影旧转换图缺单位时先逐层核对，再补写 JSON。
record = annotate_uih_qsm(image, series, series_number=None, check_only=False)
values_ppb, provenance = load_ppb(image)
print(values_ppb.shape, provenance["SourceUnits"], provenance["ScaleToPPB"])

# 通过完整访视入口完成配准、CSF 归零、MNI 和区域汇总
result = FNIT_Head_fnit(
    bids=study / "bids", subject="sub-example", session="ses-01",
    supplemental=supplemental, work_root=study / "run",
    assets=study / "resources", schema=study / "resources/schema",
    batch="qsmverified", stage_only=True,
)
print(result["directory"])
```

## 命令行

```bash
# 只检查现有联影 QSM，核验成功后去掉 --check-only 可写入邻接 JSON
python -m fnit.head_qsm --dicom-dir /data/study/dicom/sub-example/ses-01/QSM \
  --nifti /data/study/supplemental/sub-example/ses-01/scanner/sub-example_ses-01_QSM.nii.gz \
  --check-only

# 运行完整访视，结果留在暂存区
FNIT_Head_fnit --bids /data/study/bids --subject sub-example --session ses-01 \
  --supplemental /data/study/supplemental --assets /data/study/resources \
  --schema /data/study/resources/schema --work-root /data/study/run \
  --batch qsmverified --stage-only
```

`--dicom-dir` 指向原始单帧 DICOM 目录。出现多个 QSM 系列时，用 `--series-number` 选定一个。若需从 DICOM 在首回波网格新建图，改用 `--bids`、`--subject`、`--session` 和可选的 `--supplemental` 替代 `--nifti`，Python 对应 `convert_uih_qsm(dicom_dir, bids, subject, session="01", supplemental=None, series_number=None, check_only=False)`。已有图会先核验像素。完整流程的参数和默认目录见[主入口](README.md)。

## 查看结果

| 文件或目录 | 用途 |
|---|---|
| `gre/QSM_vendor.nii.gz` 和 `gre/QSM_vendor.json` | 原网格 ppb 图。查看 `QSMProvenance` 追踪倍率和源文件。 |
| `gre/QSM_csf.nii.gz` 和 `gre/qsm_reference.json` | 从有效覆盖内的像素减去脑室 CSF 参考值。检查 `offset`、`reference_voxels` 和 `zero_refit`。 |
| `gre/QSM_csf_reference_to_T1.nii.gz` 和 `gre/QSM_reference_mask_to_T1.nii.gz` | 两张二值掩膜，分别表示脑室腐蚀后的候选区、有效 QSM 取样区。 |
| `gre/QSM_csf_to_T1.nii.gz` | T1 空间的归零磁化率图。 |
| `mni/gre/*_desc-scanner_QSM.nii.gz` 和 `mni/qsm/*_desc-CSFreferenced_QSM.nii.gz` | 1 mm MNI 原值图和归零图，各配有来源侧车。 |
| `idp/*.csv`、`idp/audit.json` | 16 项区域中位数进入三列总表，名称沿用本地字典，审计文件记录单位。 |
| `comparison/qsm_csf.png` 和 `qc/index.html` | 查看归零前后同层图、脑室取样轮廓及分布。 |

## v16 非联影重建

[牛津与 FNIT 的实测对照](../head_qsm/OXFORD.md)包括双回波和 GE 三回波的逐步误差、原程序耗时与两例 Skyra 的符号核对。跨回波跳变的修复会改变旧版从幅相生成的 QSM、CSF 参考及相应分区值。联影厂商图路径保持原样。

## v15 的取样规则与验证

联影 3 T 和 5 T 沿用扫描仪的磁化率重建结果。Ye 等的 [MULTIPLEX 论文](https://doi.org/10.1002/mrm.28999)和 ISMRM 2019 摘要 4543 描述了相位处理和条纹抑制。本文按项目方提供的同算法信息选择厂商图。仅凭这两篇文章无法核实两台设备的内部版本、所有求解参数和独立物理极性。非联影幅相的输入、独立 Python 和命令行调用、脑图及数值对照见[重建说明](../head_qsm/RECONSTRUCTION.md)。

1. 联影原始相位、LocalP、DeltaP 逐回波检查私有字段后，只在新副本转换为 rad。已核验的有符号整数 QSM 保留 ppb。两次主访视从已有 dcm2niix 缓存重做整理，分别用时 303.10 和 277.42 秒，32 幅相位的 395,545,600 个像素回转整数最大差为 0。BIDS 校验均为零错误，分别保留 383 和 271 条警告。详见[转换证据](UIH.md)。
2. 优先使用显式原网格覆盖掩膜 `*_desc-QSMcoverage_mask.nii.gz`，放在同一 scanner 目录。FNIT 反演有独立有效掩膜。已核实的联影整数 ppb 图若无掩膜，在原非零支持之外，只保留脑内拟合有效、六个面邻居全非零、26 邻域中至少 24 个非零的孤立零值。只检查原始邻居。此法可能遗漏相邻的量化零值，不能恢复真实厂商覆盖。其他无覆盖记录的定量图仍按非零区处理。
3. 侧脑室掩膜腐蚀 1 mm，与投影到 T1 的有效区相交，至少 100 个样本。用高斯中心和双侧逆伽马尾拟合 CSF 参考，在原网格扣除，并将结果投影到 T1 和 1 mm MNI。最近邻传播掩膜，样条插值传播数值。原始样本扣值后复拟合与实际 T1 投影后的中心分别记录在 `comparison/qsm_residual.json`。9 例后者绝对值最大 0.198 ppb。
4. 14 个 T1 区在 FIRST 标签内平面腐蚀后保留磁化率的正负值。左右黑质按[牛津 IDP 脚本](https://git.fmrib.ox.ac.uk/falmagro/uk_biobank_pipeline_v_1.5/-/blob/41a97c95cdabbddcd10b3f398e7e48d7764c6209/bb_QSM_pipeline/bb_QSM_IDPs#L163-231)取图谱内、有效覆盖且 CSF 归零后磁化率严格大于零的体素。两项黑质 T2* 复用相同正值区，再要求拟合有效、T2* 有限且大于零。解剖区覆盖需达到 70%，中位数至少 10 个样本。未达标的值为 `nan`。对应计数和全解剖区的敏感性分析见 `gre/qsm_reference.json` 的 `missing` 与 `sn`。

### 掩膜函数

```python
from fnit.head_qsm.support import native_support, positive_sn

# 变量为同设备、同一原生网格的三维张量。无厂商覆盖图时传 None
coverage, coverage_qc = native_support(
    chi=scanner_ppb, fitted_brain=valid_brain, explicit=None, integer_uih=True,
)
# 此处各变量已在同一 MNI 1 mm 网格上。atlas 是单侧黑质二值掩膜
positive, nigra_qc = positive_sn(
    atlas=nigra_atlas, coverage=mni_coverage, chi=csf_referenced_ppb,
    t2=t2star_ms, fit=t2star_valid,
)
```

`chi` 使用 ppb。仅对有整数存储证据的联影数据设置 `integer_uih=True`。`explicit` 为二值覆盖图或 None。`fitted_brain` 为脑内有效拟合区。第一个函数返回有效掩膜与保留的零值数。第二个函数返回正值掩膜、覆盖数、配对数和中位数。完整命令调用见上文。

### 真实联影图与独立 HEAD orig

验证覆盖 7 次联影采集及 2 次 Siemens Skyra 采集。主样本 A、B 分别使用各自流程的既有 T1 解剖和变形，FNIT 重算 FIRST 与脑室。补充 7 例在两套流程间共用新计算的 FNIT T1 解剖与变形，以比较 GRE 分支。主样本的既有正式输出均未覆盖。orig 复跑得到的两例厂商图、归零原图、T1 和 MNI 图、66 项 GRE 指标与其冻结结果相同。

下表 MNI 指 CSF 归零图在两套有效掩膜交集的 Pearson r 和 MAE。区域误差依次为对原版原值、对重新采用正值黑质掩膜的原版结果。后一列只改对照侧的黑质取样，保留其余 14 项原值。所有磁化率误差均为 ppb。

| 设备和回波数 | 对照配准 | MNI 共同体素 | MNI r / MAE | 区域数 | 区域 MAE 原值 / 同规则 | 同规则区域 r | FNIT / orig 秒 |
|---|---|---:|---:|---:|---:|---:|---:|
| A · Jupiter 5 T × 8 | 默认 | 1,481,403 | 0.8307 / 7.85 | 16 | 2.96 / 1.80 | 0.9966 | 54.19 / 696.60 |
| B · NX 3 T × 7 | 默认 | 1,628,309 | 0.9209 / 6.10 | 16 | 3.02 / 1.51 | 0.9996 | 108.79 / 993.14 |
| NX 3 T × 7 | 默认 | 1,639,188 | 0.9354 / 7.59 | 15 | 5.16 / 2.65 | 0.9986 | 96.70 / 692.43 |
| Omega 3 T × 7 | 默认 | 1,596,090 | 0.9232 / 6.49 | 16 | 6.09 / 3.84 | 0.9905 | 90.36 / 603.55 |
| 880 3 T × 7 | 默认 | 1,497,750 | 0.9801 / 3.98 | 16 | 3.07 / 2.41 | 0.9983 | 83.60 / 642.11 |
| 另一例 Jupiter 5 T × 8 | 补充 corratio | 1,539,466 | 0.9357 / 4.30 | 16 | 2.98 / 1.29 | 0.9987 | 69.04 / 316.71 |
| NX 3 T × 8 | 补充 corratio | 1,540,775 | 0.8920 / 6.73 | 16 | 2.82 / 1.73 | 0.9963 | 76.57 / 437.73 |

FNIT 的 9 例均通过 GRE 配准质控，保留 143/144 个 QSM 值。缺少的一项是补充 NX 的右侧伏隔核，70 个标签体素腐蚀后仅余 4 个，两套流程均未报告该项。A、B 分别保留 17,825 和 36,050 个孤立零体素。原空间共同覆盖内与 orig 的 r 均为 1，MAE 为 0.204 和 0.630 ppb，来自 CSF 参考差。原生一致不能代替空间配准质量。

默认 orig 的 normmi 配准通过 6/9 次，其中联影 5/7、Skyra 1/2。失败的 Jupiter、八回波 NX、第二例 Skyra 中心偏移分别为 124.22、65.50、106.36 mm。保留首次失败记录，另用相同输入独立测试 corratio，三例均通过。表中补充结果不计入默认通过率。

本轮所选 HEAD、空间变换与相关接口的整合测试共 336 项通过，另有 10 条 pydicom 弃用警告。9 例导出后核对了 1,150 个交付文件的摘要和 18 张质控及比较图的可读性。

### 主样本分步计时

| 已有解剖后的 GRE 分支 | A 秒，FNIT / orig | B 秒，FNIT / orig |
|---|---:|---:|
| 幅度拟合和厂商图读入 | 8.60 / 28.23 | 41.60 / 114.90 |
| 刚体配准和相关映射 | 20.13 / 310.75 | 30.22 / 484.39 |
| CSF、归零投影及相关计算 | 12.03 / 172.73 | 16.76 / 203.26 |
| 标准空间 GRE 图 | 11.31 / 170.00 | 16.75 / 175.88 |
| 区域表导出 | 0.19 / 4.57 | 0.20 / 7.31 |
| 质控 | 1.94 / 10.32 | 3.25 / 7.39 |

分支总计取上述步骤之和。FNIT 计时随 GPU 同步，orig 计时含外部进程启动，运行于共享主机。区域计算和 QC 在两侧的步骤划分不同。另计 FNIT FIRST 24.17 / 24.37 秒、脑室生成 2.47 / 3.00 秒。orig 的 A 另有旧版相位审计 10.55 秒，仅适配特定回波间隔。上述总计不含转换、T1 处理、这一附加审计及部署打包。共享资源不足时的初始化失败和等待也未计入。数据用于软件复核，不能代替诊断验证。

### Skyra 的刚体配准复查

Skyra 用量化幅相反演。原版没有对应的反演图，体素比较使用两边都有的 T2*。第一例默认 orig 虽通过几何检查，MNI T2* 与 FNIT 仍有较大差异。固定共同体素、解剖、变形场和 FNIT 原生拟合图，只把刚体矩阵替换为对照矩阵，结果如下。

| 扫描与参考配准 | 共同体素 | 原始 r | 原始 MAE (ms) | 固定刚体后 MAE (ms) | 脑内采样位移中位数 (mm) |
|---|---:|---:|---:|---:|---:|
| 第一例，默认 | 1,785,415 | 0.2940 | 27.821 | 0.00448 | 2.730 |
| 第一例，补充 corratio | 1,792,857 | 0.4155 | 23.954 | 0.00458 | 1.629 |
| 第二例，补充 corratio | 1,831,910 | 0.8387 | 11.436 | 0.00043 | 0.463 |

第一例 FNIT、默认 orig、补充 orig 的首回波与 T1 梯度相关为 0.632、0.392、0.502。改用 RMS 幅度图复核依次为 0.472、0.295、0.386。差异来自刚体位姿选择，缺少人工标志点时不能定论哪组更接近真实解剖。两例保留 FNIT 结果，补充配准未用于生产。按第一例默认和第二例补充结果，14 区 T2* MAE 为 0.94 和 1.73 ms。FNIT 含 QSM 的 GRE 分支为 90.26 和 75.55 秒，orig 无反演时为 314.41 和 280.01 秒。

## 历史 v14 的两次真实访视

两例的 116 和 200 层 DICOM 均通过单位双重核查。与已转换 NIfTI 逐点比较，共 25,676,800 个像素，最大绝对差为 0。保持先前 T1 和配准结果，只更新单位处理并重算多回波拟合、区域统计和 MNI 图，两例各 8 份中间及输出图均逐点相同，16 个 IDP 数值及完整 CSV 的 SHA-256 均未变化。

新 T1 测试复用已核验的原空间拟合结果，重新执行 FIRST、脑室提取、GRE 刚体配准、归零和 MNI 映射。对照为同次访视冻结的原软件结果。其来源图 SHA-256 与已核验的原图一致，原空间归零计算的最大复核误差为 0.000043 ppb 以内。正式处理仅用 FNIT 数据。另做的交叉核查使用冻结的参考图和区域掩膜。

| 指标 | A，旧 T1 → 新 T1 | B，旧 T1 → 新 T1 |
|---|---:|---:|
| 与对照共同覆盖的 MNI 归零体素数 | 1,465,209 → 1,463,028 | 1,612,082 → 1,614,379 |
| MNI 归零图 Pearson r | 0.80912 → 0.83135 | 0.89931 → 0.92124 |
| MNI 归零图 MAE，ppb | 8.128 → 7.873 | 6.522 → 6.055 |
| MNI 归零图 RMSE，ppb | 16.262 → 15.316 | 14.685 → 12.954 |
| 16 个区域中位数的 Pearson r | 0.99664 → 0.99693 | 0.99952 → 0.99962 |
| 16 区 MAE，ppb | 1.719 → 1.726 | 1.537 → 1.361 |
| 16 区 RMSE，ppb | 3.142 → 3.006 | 1.722 → 1.587 |

A 的区域 MAE 略升。B 的最大区域绝对差由 3.38 增至 3.59 ppb。单独交换两种方法的 T1 投影图和分区掩膜，每例 14 个 T1 区的复算中位数与对应表项相差小于 0.000004 ppb。两例各自最大的区域残差均以投影图差异为主。两例的 T1 网格、仿射矩阵保持一致。脑内强度新旧 MAE 为 0.0432 和 0.0448，MNI 取样坐标位移中位数为 0.073 和 0.117 mm。新旧 GRE 刚体矩阵在图像中心对应的位置差为 0.00465 和 0.000092 mm。

在所有版本和对照的同一覆盖交集上，A 有 1,455,294 个体素，B 有 1,603,823 个。依次采用旧方案、只更换 T1 到 MNI 变形场、保留旧变形场且更新其余步骤、完整新方案，A 的 r 为 0.81041、0.82979、0.81238、0.83179，B 为 0.89957、0.92149、0.89956、0.92148。两例增益主要来自变形场。保持旧 T1、采用新版 FNIT 重新计算 FIRST 和 GRE 配准，两例归零图及 16 个区域数值均与旧版相同。

| 单次实测，秒 | A | B |
|---|---:|---:|
| 原网格多回波拟合，独立计时 | 8.26 | 31.46 |
| 新 T1 的 FIRST | 48.20 | 35.70 |
| 脑室掩膜 | 1.91 | 2.67 |
| GRE 配准及区域计算 | 17.55 | 28.65 |
| GRE 映射至 MNI | 10.02 | 15.21 |
| CSF 参考、归零、投影和 16 区统计 | 25.62 | 13.79 |
| 仅重算分支的 CSV 导出 | 0.15 | 0.20 |
| QSM 质控 | 1.29 | 2.85 |

三项 GRE 配准、GRE 映射和 CSF 处理合计 53.19 和 57.65 秒。历史原软件在[全流程记录](README.md#验证)中 GRE 配准与 QSM 合计 459 和 730 秒。两次记录的并行负载和阶段边界有差别，本次未重新计时原软件。单卡 H100，单进程 PyTorch 显存分配峰值最高 5.46 GB。两次访视只能说明软件一致性。

## 对照命令与版本

原版以 RMS 幅度图为浮动图像，以下命令使用原软件生成的 header.mat 初始矩阵和 T1 脑掩膜。FNIT 使用第一回波、相关比和旋转搜索。补充复测将 normmi 换为 corratio，保持原脚本其余选项和输入不变。具体初始化和搜索设置以独立对照脚本为准。

供独立对照环境核查的配准和插值命令如下。变量依次为 RMS 幅度图、当前 T1、刚体矩阵、原网格归零图、1 mm 模板、T1 变形和标准空间输出。

```bash
flirt -in "$gre_rms" -ref "$t1" -init header.mat -nosearch -dof 6 -cost normmi \
  -refweight "$t1_mask" -omat "$gre_to_t1" -out mag_t1
applywarp --in="$qsm_csf" --ref="$mni1" --premat="$gre_to_t1" \
  --warp="$t1_to_mni" --interp=spline --out="$qsm_csf_mni"
```

- v15 增加幅相重建、联影相位转换、量化零值覆盖、黑质共同正值区、单个脑区缺失记录和投影后 CSF 残余检查。
- v14 将源单位、转换倍率和图像哈希写入侧车，复核 CSF 归零和区域导出。发布校验区分 T1 上的两张二值掩膜与定量图。
- 先前的 CSF 流程已按非零支持和侧脑室取样计算。此次核实两例输入已经为 ppb，后续可直接比较数值。

参考[HEAD 单位处理源码](../../src/fnit/head_qsm/units.py)、[私有字段解析](../../src/fnit/head_qsm/uih_tags.py)、[CSF 参考和投影](../../src/fnit/head_fnit/engine/src/qsm_csf.py)、[Oxford BIP 1.9.2](https://git.fmrib.ox.ac.uk/fsl/bip/-/tree/1994e1c3bef167b1056a630a0ed188f874eab857)、[FLIRT](https://fsl.fmrib.ox.ac.uk/fsl/docs/registration/flirt/index.html) 及 [Alfaro-Almagro 等，2018](https://doi.org/10.1016/j.neuroimage.2017.10.034)。
