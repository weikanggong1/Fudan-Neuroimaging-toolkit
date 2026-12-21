# HEAD QSM 的输入与 ppb 输出

联影的相位与厂商图分别按 rad 和 ppb 核验。非联影原始幅相请从[重建流程](RECONSTRUCTION.md)开始。两类输入共用[CSF 取样和黑质区域计算](../head_fnit/QSM_VALIDATION.md)。

[v16 的牛津原软件验证](OXFORD.md)给出端到端结果、同一输入逐步复核、Skyra 相位证据与运行时间。

## 联影厂商图

本模块在 DICOM 转 BIDS 时核验联影扫描仪生成的 QSM。它也能在已有 BIDS 幅度图的网格上直接组装 QSM。两套 HEAD 流程均以 ppb 存储磁化率图、脑脊液参考值和分区中位数。T2* 使用 ms，R2* 使用 s⁻¹。

```mermaid
flowchart LR
    A[单次访视 DICOM] --> B[检查序列和逐层单位]
    C[第一幅度回波或已有 QSM] --> D[按物理坐标逐体素核对]
    B --> D
    D --> E[补充目录中的 QSM 与 JSON]
    E --> F[FNIT 或独立原软件流程]
    F --> G[脑室 CSF 归零]
    G --> H[原生图、T1 图、1 mm MNI 图和区域中位数]
```

## DICOM 转 BIDS

先按访视准备 BIDS 及 ASL 体积顺序。已有转换脚本可在写完影像后、发布该访视前调用 [联合检查](../head_asl/README.md)。只处理 QSM 时，以下两种入口任选其一。

```python
from pathlib import Path
from fnit.head_qsm import convert_uih_qsm, annotate_uih_qsm, load_ppb

# 输入为单次访视 DICOM 和已分组的 BIDS，输出到同级 supplemental
dicom_directory = Path("incoming/visit")
bids_directory = Path("study/bids")
evidence = convert_uih_qsm(dicom_directory, bids_directory, subject="Example", session="01")

# 已有独立 QSM 时，可先只核验，再决定是否写入同名 JSON
scanner_image = Path("study/supplemental/sub-Example/ses-01/scanner/sub-Example_ses-01_QSM.nii.gz")
if evidence.get("Units") == "ppb":
    verification = annotate_uih_qsm(scanner_image, dicom_directory, check_only=True)
    susceptibility_ppb, provenance = load_ppb(scanner_image)
```

```bash
python -m fnit.head_qsm --dicom-dir "$DICOM" --bids "$BIDS" --subject "$SUBJECT" --session "$SESSION" --supplemental "$SUPPLEMENTAL"
python -m fnit.head_qsm --dicom-dir "$DICOM" --nifti "$SCANNER_QSM" --check-only
```

| 参数 | 使用方法 |
|---|---|
| `dicom_dir`、`--dicom-dir` | 单次访视目录。Python 还接受该访视的文件路径列表。禁止混合访视。 |
| `bids`、`--bids` | 已存在的 BIDS 根目录，anat 需有唯一首回波 `*_echo-1_part-mag_MEGRE.nii.gz`。 |
| `subject`、`session` | 字母数字标签，可含对应前缀，访视默认 01。命令行用 `--subject`、`--session`。 |
| `supplemental`、`--supplemental` | 补充目录根，默认 BIDS 同级 supplemental。扫描仪派生图放在其下的 `sub-*/ses-*/scanner/`。 |
| `nifti`、`--nifti` | 已转换且未经重采样的 QSM，扩展名 .nii 或 .nii.gz。这个入口只补充 JSON，不用传 BIDS 路径。 |
| `series_number`、`--series-number` | 默认自动选唯一 QSM。多套重建需指定系列号或缩小目录范围。 |
| `check_only`、`--check-only` | 默认关闭。打开后执行同样的读取验证，禁止写入。 |
| `load_ppb(path)` | 读取影像文件及同名 JSON。返回三维 float32 数组和单位、换算因子及来源摘要。 |

## 数值、来源和失败条件

- 对这两种已验证的单帧有符号 16 位布局，同时检查私有创建者、`(0061,1112)` 的 ppb、`(0065,1053)` 的约 0.001、0、4，以及 `(0065,1073)` 内的单位、存储倍率 1000、符号和位数。0.001 和 1000 互为倒数，用于交叉检查。原像素已经以 ppb 表达，故乘数为 1。不会二次缩放。
- 独立 NIfTI 允许明确声明为 ppm，此时先应用 NIfTI 自身的缩放，再乘 1000。输出声明 ppb，再读取时乘数为 1。有效脑区由覆盖掩膜定义，归零后的真零值纳入统计。
- `pixel_sign_type` 说明可表示负数。尚无独立证据说明顺磁物质在重建中取何方向，故保留正负号，记录 `PhysicalPolarityConfirmed=false`。CSF 归零只移动零点。原软件的黑质分区沿用全掩膜中位数。
- 输出同名 JSON 含 `Units`、`UnitSource`、`UIHStorage`、`ScaleToPPB`、`SignInverted`、切片数、核验体素数和 `ImageSHA256`。原始二进制私有块不导出。缺失 QSM 时保留缺失状态。缺层、重复层、几何错位、额外重标定、单位冲突或影像摘要不符时终止并指出原因。
- 参考和原生流程都保留原始尺度已核实的图、CSF 归零图、覆盖掩膜和参考记录。交付以 `gre/`、`mni/gre/`、`mni/qsm/`、`idp/`、`qc/` 为准。三列表的名称不追加单位，审查记录单列单位。历史未核验归档需重新验证。

## 原软件和实测

原始转换基线为 [dcm2niix](https://github.com/rordenlab/dcm2niix)。可将同一 QSM 序列单独放入目录后执行以下命令，指定输出影像运行核验。

```bash
dcm2niix -b y -z y -f 's%s' -o "$CONVERTED" "$DICOM_QSM"
python -m fnit.head_qsm --dicom-dir "$DICOM_QSM" --nifti "$SCANNER_QSM"
```

两次真实访视均比较 DICOM 物理坐标、有效 NIfTI 数值和直接组装的影像。时间为单次墙钟秒数，含读写，不含筛选全访视与下游计算。

| 输入 | 切片 | 体素 | dcm2niix | 验证已有图 | 直接组装并回读 | 最大绝对差 |
|---|---:|---:|---:|---:|---:|---:|
| 5 T | 116 | 5,196,800 | 0.297 | 1.550 | 1.630 | 0 ppb |
| 3 T | 200 | 20,480,000 | 0.597 | 4.017 | 4.955 | 0 ppb |

以下是历史 v14 的结果。两流程分别重跑两例 GRE 分支。参考流程沿用已验收的刚体矩阵与解剖形变，重新拟合、归零和生成标准空间图。原生流程复用解剖结果。各自 16 个 QSM 和 16 个 T2* 中位数均与该流程此前的值一致。两流程有不同的配准和 CSF 估计，不能按此结果推断两流程的区域值相同。

| 分支耗时，5 T / 3 T，秒 | 原软件 | FNIT |
|---|---:|---:|
| GRE 拟合 | 24.04 / 92.27 | 9.53 / 34.95 |
| CSF 归零及其配套输出 | 152.17 / 198.94 | 12.97 / 17.08 |
| GRE 标准空间重采样 | 167.98 / 176.47 | 13.70 / 19.34 |

各阶段边界和输出不同，未据此估算全流程加速比。分区图和 CSF 质控图仅在授权的本地交付包中提供。检查脑室覆盖、脑区边界与正负值分布，结合[原生流程](../head_fnit/README.md)和[独立参考流程](../head_orig/README.md)的历史全流程验证。

## 版本和参考

此前版本按厂商原值计算 CSF 参考。本次增加逐层证据、体素核对、显式 ppb 约定和缓存校验。流程参考 [Oxford QSM](https://git.fmrib.ox.ac.uk/falmagro/uk_biobank_pipeline_v_1.5/-/tree/master/bb_QSM_pipeline) 与 [Wang 等的磁化率研究](https://www.nature.com/articles/s41593-022-01074-w)。私有字段解释来自两例实际导出的交叉验证，不外推至其他重建版本。
