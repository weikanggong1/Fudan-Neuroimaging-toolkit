# HEAD FNIT 的 QSM 单位、参考值和空间配准

厂商 QSM 先统一为 ppb，再以侧脑室脑脊液为零点。处理保留输入正负号。现有两个联影系列的私有字段说明了存储单位，尚未独立标定磁化率的物理极性。这里只接收已重建的三维磁化率图。

```mermaid
flowchart LR
    A[厂商 QSM 和 JSON] --> C[读入图像缩放和单位]
    B[联影单帧 DICOM] -->|逐层核对| A
    C --> D[原空间 ppb 图]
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

- 每次访视需有全脑 T1w 和至少 4 个同网格 MEGRE 幅度回波，`EchoTime` 按秒递增。厂商图和首回波应当同网格。本次两例的回波数分别为 8 和 7。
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

## 两次真实访视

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

供独立对照环境核查的配准和插值命令如下。变量依次为首回波、当前 T1、刚体矩阵、原网格归零图、1 mm 模板、T1 变形和标准空间输出。

```bash
flirt -in "$echo1" -ref "$t1" -dof 6 -cost corratio -omat "$gre_to_t1"
applywarp --in="$qsm_csf" --ref="$mni1" --premat="$gre_to_t1" \
  --warp="$t1_to_mni" --interp=spline --out="$qsm_csf_mni"
```

- v14 将源单位、转换倍率和图像哈希写入侧车，复核 CSF 归零和区域导出。发布校验区分 T1 上的两张二值掩膜与定量图。
- 先前的 CSF 流程已按非零支持和侧脑室取样计算。此次核实两例输入已经为 ppb，后续可直接比较数值。

参考[HEAD 单位处理源码](../../src/fnit/head_qsm/units.py)、[私有字段解析](../../src/fnit/head_qsm/uih_tags.py)、[CSF 参考和投影](../../src/fnit/head_fnit/engine/src/qsm_csf.py)、[Oxford BIP 1.9.2](https://git.fmrib.ox.ac.uk/fsl/bip/-/tree/1994e1c3bef167b1056a630a0ed188f874eab857)、[FLIRT](https://fsl.fmrib.ox.ac.uk/fsl/docs/registration/flirt/index.html) 及 [Alfaro-Almagro 等，2018](https://doi.org/10.1016/j.neuroimage.2017.10.034)。
