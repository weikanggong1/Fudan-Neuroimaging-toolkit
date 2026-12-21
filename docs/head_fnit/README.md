# FNIT_Head_fnit

静息态默认回归 WM、CSF、6 个刚体参数和 6 个一阶差分。MNI、fsLR、CIFTI 和 FC、振幅都基于回归后时序。批次请使用新目录。详见[模型、文件位置与两例验证](../head_regress/README.md)。

联影 HEAD 可从[原始 DICOM 转换](DICOM.md)开始，或在[既有 BIDS 的独立副本中补录私有字段](UIH.md)。联影 3 T 和 5 T 保留厂商图。非联影支持[定量幅相重建与公开参考对照](../head_qsm/RECONSTRUCTION.md)。QSM 全程使用 ppb。查看[QSM 图和区域验证](QSM_VALIDATION.md)、[T1 初始化](T1_AFFINE.md)和[逆场与血管连通性复核](T1_VERIFICATION.md)。

补充接口说明见[ASL 配对和校准](../head_asl/README.md)及[QSM 定量核验](../head_qsm/README.md)。

从一次 BIDS 访视生成结构、扩散、静息态、磁敏感、灌注和三维 TOF 血管影像。生产计算使用 FNIT、PyTorch 和自有数值实现。默认启用 TF32，保留原始浮点精度配置。没有梯度非线性校正，静息态保留非激进 ICA-AROMA，在高通后联合回归两种组织信号与 12 列头动。目标是便于复核和复用各模态处理步骤。不同采集、软件和算法的结果仍有差异。

```mermaid
flowchart TD
    InputDICOM[可选的联影 DICOM] --> HeaderCheck[转换和私有字段核验] --> B
    B[BIDS 访视与补充数据] --> S[按实体和元数据选择扫描]
    S --> A[迭代 BET、质量控制和 1 mm 估场]
    A --> F[FAST 组织图 / FIRST / 颅骨缩放 / 亚区]
    S --> L[T2w 和 FLAIR 到 T1 / 白质高信号]
    A --> L
    L --> P[表面重建 / 可选 FLAIRpial / TH3]
    S --> D[扩散 TOPUP / EDDY / 张量与多壳 NODDI]
    D --> W[三级 FA 配准 / TBSS / BEDPOSTX / AutoPtx]
    S --> U[静息态 BOLD 运动和畸变校正 / BBR / ICA-AROMA]
    P --> C[皮层采样 / MSMSulc / 可选 MSMAll 和 DeDrift]
    U --> H[高通及 WM、CSF 和 12 项头动回归]
    H --> C
    C --> N[表面与体积网络和双回归]
    H --> N
    S --> G[多回波拟合 / 厂商 SWI / 厂商图或 FNIT 反演的 QSM / CSF 归零]
    S --> E[ASL 配对或厂商图]
    S --> V[可选三维 TOF 到 T1]
    A --> V
    V --> M[脑掩膜反投影 / VesselBoost / 连通域 / Lee 骨架]
    A --> R[复合变换一次重采样至 1 mm MNI]
    M --> R
    G --> R
    E --> R
    W --> Q[扩散及静息态 2 mm MNI]
    U --> Q
    F --> O[原空间 / mni / idp / validation]
    N --> O
    R --> O
    Q --> O
```

## 环境和输入

按[项目主页](../../README.md)配置 Linux、Conda Python 3.11 和 CUDA。用 `CUDA_VISIBLE_DEVICES` 选择单卡，进程内编号为 0。权重及模板需按各自授权单独准备。先核对[资源清单](../../src/fnit/_release_asset_catalog.json)和 [FNIT 固定发布资源](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/releases/tag/assets-v1)，校验大小及 SHA-256。未收录的文件从对应软件作者或本地已获授权的部署取得。处理器不下载受试者资料、模板或模型。

| 分支 | 输入、元数据和所需资源 |
|---|---|
| BIDS | 输入为 `sub-*/[ses-*/]` 内的 NIfTI、JSON 和相关侧车文件。支持实体匹配的继承元数据。无会话层时在私有工作视图中使用 ses-01。 |
| 结构 | 全脑 T1w、可选 T2w 和 FLAIR。使用 MNI152 T1 1/2 mm 模板及掩膜、`oxford_t1/` 的 BIP 配置与 GD7 掩膜、`synthstrip.1.pt`、`meshdata/`、`meshweights/`、GEMS 图谱、BIANCA 训练数据。以 `FNIT_FIRST_RESOURCES` 指向含 FIRST 模型的 data 目录。 |
| 扩散 | 扩散脑提取另需 `synthstrip.1.pt`。同序四维 NIfTI、bval、bvec、相位编码、读出时间和可匹配反相 b0。优先符合协议的多壳数据，支持符合条件的单壳张量，排除常规 MSH。单壳不拟合 NODDI。需要 FMRIB58 FA、标准骨架、JHU 图谱和 `bb_autoPtx/` 协议。 |
| 静息态 | task-rest BOLD、TR、匹配的 Hz 场或反相数据。无独立 SBRef 时至少需要 20 帧。需要网络模板、ICA 掩膜和表面模板。MSMAll 使用 `hcppipelines/global/templates/MSMAll`、`oxford_dedrift/`，以及 `FNIT_MSM_EXTENSION` 指向的 FNIT 扩展目录，内有 `_fusion_native.so` 和经核验的 `_fusion_native.sha256`。 |
| 磁敏感 | 至少两个同网格 MEGRE 幅度回波，EchoTime 为秒。联影读取同网格厂商 QSM。非联影可用已核实相位方向、读出和弧度单位的配对幅相，缺少可用相位时可读取有明确单位的成品图。SWI 读取厂商图。T2* 为 ms，R2* 为 s⁻¹，磁化率为 ppb。 |
| ASL | 成对原始 ASL、aslcontext.tsv 和 M0，或同几何厂商图。定量值依赖采集参数和配对验证。参数未定时保存条件结果，正式量化项保留 nan。 |
| TOF | `anat/*_angio.nii[.gz]` 三维幅度原图。acq 或采集说明需能确认 TOF。排除相位、派生图、投影、非三维及未确认对比度。存在多套时用 `--pick mra=文件名` 或按 run 选择。缺少全脑 T1 时记录原因。模型需放在资源根下的 `mra/VesselBoost/manual_0429`，见[获取和校验方法](MRA.md)。 |
| 导出 | 使用[本地测量字典](SCHEMA.md)。公开包不含部署表、权重或原始影像。可按说明创建匿名表，未配置的解剖映射会保留空值。独立 TOF 分支无需测量字典。 |

## Python 调用

```python
from pathlib import Path
from fnit import FNIT_Head_fnit

project = Path("/data/study")
options = dict(
    bids=project / "bids",              # 原始 BIDS 根目录
    subject="sub-example",              # 单个受试者
    session="ses-01",                   # 访视名
    work_root=project / "run",           # 工作目录，供阶段校验与恢复
    assets=project / "resources",        # 已核验的本地资源
    schema=project / "resources/schema", # 当前项目的三份测量表
    batch="first",                      # 独立批次
)
plan = FNIT_Head_fnit(**options, check_only=True)
print(plan["route"]["mra"], plan["skips"])   # 检查选中的扫描及缺项
result = FNIT_Head_fnit(**options)           # 完整处理并校验交付目录
print(result.get("directory"), result.get("receipt"))
```

| 参数及默认值 | 含义 |
|---|---|
| `bids`、`subject`、`assets`、`work_root`，必填 | 分别为 BIDS 根、带 sub- 的标识、资源目录、工作根。原始树只读。工作根与正式输出需位于同一文件系统。 |
| `session=None`、`site=None` | 唯一访视可省略。跨中心同编号应显式指定不同站点，输出增加 site- 前缀目录。 |
| `output_root=None` | 默认 BIDS 同级 `derivatives/head`。完整流程按 `sub-*-FNIT/ses-*/` 交付。 |
| `supplemental=None`、`schema=None`、`calibration=None` | 补充目录默认 BIDS 同级 supplemental，按受试者和访视组织 scanner 等子目录。字典默认读取 FNIT_HEAD_SCHEMA 或资源下的 schema。校准 JSON 限当前 ASL 访视。 |
| `batch="head"`、`picks=None` | 批次隔离中间结果。变更输入、代码或资源后更换批次。T1w、T2w、FLAIR 按文件名，bold、dwi、gre 按 run，mra 按 run 或文件名选择。 |
| `check_only=False`、`stage_only=False` | 前者检查并报告选片及跳过原因，完整模式还建立输入视图。后者将完整结果留在工作根的暂存目录。 |
| `allow_no_sdc=False` | 显式设为 True 才允许在缺少畸变信息时处理未校正静息态。 |
| `mra_only=False`、`anatomy=None` | 单独处理 TOF。传入同一访视的 FNIT 中间解剖目录，或默认使用工作根相应批次的 processing 结果。独立输出位于工作根 `angiography/[site-*/]批次/sub-*-FNIT/ses-*/`，避免覆盖完整访视。需要新批次才能再次单独运行。|

返回字典。预检含输入选择、阶段状态。整套处理完成后含目录和收据，计时为本次调用的处理时间。独立 TOF 返回 `route`、`directory` 和成功时的 `qc`。输入缺失时可检查 `reason`。校验或计算失败时子进程返回错误，完整结果不发布。

## 命令行

```bash
# 从已配置的资源目录运行一个完整访视
FNIT_Head_fnit --bids /data/study/bids --subject sub-example --session ses-01 \
  --assets /data/study/resources --work-root /data/study/run --batch first
# 预检所有访视。可用 --subject 限制为一个受试者
python -m fnit.head_fnit --bids /data/study/bids --all-visits --check-only \
  --assets /data/study/resources --work-root /data/study/run --batch inspect
# 使用已有的 T1 中间结果，只运行 TOF
FNIT_Head_fnit --bids /data/study/bids --subject sub-example --session ses-01 \
  --assets /data/study/resources --work-root /data/study/run --mra-only \
  --anatomy /data/study/run/processing/first/sub-example-FNIT/ses-01/anat --batch vessels
```

其余 CLI 参数与同名 Python 参数对应，下划线改为短横线。布尔参数出现即开启。可多次指定 `--pick`，每个模态仅一次。`--all-visits` 逐访视运行，最后列出失败访视，有失败时退出码非零。

## 输出和 TOF 算法

[访视文件结构](../../src/fnit/head_fnit/engine/SESSION.md)给出各目录和 CSV 读法。每条连接和各区振幅各占一行。无效项写 nan，缺失原因及计算来源分别见 missing.csv 和 audit.json。MNI 图仅写入 `mni/`，扩散和功能为 2 mm，其余为 1 mm。体素索引见 `mni/voxel_files.tsv`，形变系数和表面时序另存。

TOF 使用 T1 脑掩膜加权的六自由度互信息配准、VesselBoost 网络分割、26 邻域筛选与 Lee 细化。输入和输出、运行参数、检查点校验值及原软件对应命令见[三维 TOF 说明](MRA.md)。只在采集视野内解读强度、候选和连通性。原网格统计见 `mra/metrics.csv` 与 `mra/metrics.json`。

## 每次交付的 QC 图

打开 `qc/index.html` 查看本次访视的质控总览，点击任一 PNG 可查看原始尺寸。各图尺寸和 SHA-256 见 `qc/manifest.json`。总览显示同一 MNI 横断面，青色为 T1 脑区轮廓，橙色为该层的 WMH。TOF 显示原始网格的增强与候选投影、T1 叠加、视野范围和 1 mm 标准空间投影。总览与 TOF 图分别标注左右方向。保留现有 WMH、QSM、ASL、静息态配准和皮层图，缺失采集时只显示可用图。独立 TOF 运行也会生成本地页面。质控图属于访视数据，应随结果保存在获准的环境中。

## 原软件对照

以下命令仅在独立对照环境执行。参数指向同一输入及其授权模板。[Oxford BIP 1.9.2](https://git.fmrib.ox.ac.uk/fsl/bip/-/tree/1994e1c3bef167b1056a630a0ed188f874eab857) 用于核对处理顺序。TOF 是附加分支，采用 FNIT_Head_orig 的独立 TOF 结果作参照。

```bash
fnirt --in="$t1" --ref="$mni1" --aff="$affine" --refmask="$gd7_mask" --config="$config/bb_fnirt.cnf" --interp=spline --cout=t1_coeff --jout=t1_jac
recon-all -s "$subject" -i "$t1" -FLAIR "$flair" -FLAIRpial -all
flirt -in "$echo1" -ref "$t1" -dof 6 -cost corratio -omat gre_to_t1.mat
flirt -in "$lowpass_tof" -ref "$t1" -refweight "$brain_mask" -init "$header_matrix" -dof 6 -cost normmi -nosearch -omat lowpass_to_t1.mat
```

参见[三阶段扩散配准](../../src/fnit/dmri_pipeline/TBSS_DTI.md)、[功能像参考帧和标定](../feat/README.md)、[MSM](../msm/README.md)、[TH3](../recon_all/TH3.md)及[本流程使用的原生参数](NATIVE.md)。

## 验证

v16 的[牛津 QSM 原程序逐步对比及两次 Skyra 相位方向核验](../head_qsm/OXFORD.md)同时给出同频和默认标尺结果。v15 的 [9 次 HEAD 访视与原软件对照](QSM_VALIDATION.md)及[两次公开扫描的反演对照](../head_qsm/RECONSTRUCTION.md)单列记录。下列整套多模态成绩来自此前版本。

### 既往全流程实测

两例独立转换共 22,067 个 DICOM 实例，BIDS 校验均无错误，保留推荐元数据与作者信息警告。初始 T1 掩膜均与对照一致。最终掩膜 A 的 Dice 为 0.999694，B 为 0.998314。两例 1 mm MNI 的归零 QSM 图与独立对照的相关系数分别为 0.83135 和 0.92124。A 的默认 TOF 最近邻结果仍有一处断连，边界敏感性对照恢复了该处连接，后者只用于复核。两例重跑了相关分支，下面的旧版全访视墙钟记录单独保留。

### 真实三维 TOF

[单例实测及连通性分析](MRA.md#验证)给出了分步耗时、对照方法和差异。两次访视中仅一次有合格 TOF。与 FNIT_Head_orig 配对比较，原空间、T1 和 MNI 的血管候选 Dice 分别为 0.994、0.850、0.819。在独立验证中固定相同变换时，MNI Dice 为 0.994。两边最大连通域占比仍有差异。无人工真值。另一例按缺失记录跳过。

### 其他模态

下表沿用接入 TOF 之前 v11 两次真实访视的完整计时和独立软件流程 HEAD 3.2 的同输入对照。本次在公开入口复验选片、受影响的计算函数、两次访视的交付收据与导出，没有为各模态重做一次从零开始的全程计时。两份 CSV 各 8,890 行，与原有部署表逐字节一致。网络数值每例 6,591 项。两例可用项分别为 8,797 和 8,572。两例 ASL 定量校准均不完整。

| 环节 | A 秒，FNIT / 对照 | B 秒，FNIT / 对照 | 代表性一致性 A / B |
|---|---:|---:|---|
| T1、T2、FLAIR、FIRST | 208.4 / 5374 | 185.7 / 4290 | T1 r 0.9942 / 0.9951，FIRST 加权 Dice 0.9893 / 0.9839 |
| WMH | 11.5 / 202 | 13.6 / 227 | Dice 0.7301 / 0.9315 |
| 皮层重建含 FLAIRpial | 221.1 / 11513 | 185.5 / 10819 | aparc+aseg 加权 Dice 0.7444 / 0.7014 |
| 深部亚区 | 259.6 / 2176 | 239.8 / 2458 | 丘脑亚核加权 Dice 0.8566 / 0.8029 |
| GRE 多回波 | 11.9 / 40 | 38.2 / 112 | R2* 空间 r 0.9057 / 0.8983 |
| GRE 配准与 QSM | 35.9 / 459 | 53.3 / 730 | CSF 归零图 r 0.8091 / 0.8993 |
| 灌注 | 50.1 / 101 | 28.9 / 95 | M0 空间 r 0.9633 / 0.9777 |
| TOPUP、EDDY、DTI 和配准 | 252.2 / 4067 | 152.9 / 1897 | FA 空间 r 0.9930 / 0.9909 |
| NODDI | 26.9 / 30 | 单壳跳过 | OD 空间 r 0.9864 / 无 |
| TBSS | 17.1 / 979 | 11.1 / 959 | 骨架 Dice 0.9999 / 0.9994 |
| BEDPOSTX | 507.8 / 17902 | 168.4 / 3770 | 作为概率追踪的输入 |
| AutoPtx | 55.9 / 7085 | 39.4 / 7567 | 27 束密度 r 中位数 0.8934 / 0.8031，最低 0.7072 / 0.1734 |
| BOLD 体积 | 471.4 / 4794 | 77.1 / 1926 | 去噪后逐点时间 r 中位数 0.7191 / 0.9137 |
| BOLD 表面 | 373.7 / 4847 | 358.2 / 4774 | 此处用 MSMAll 与 DeDrift，对照只用 MSMSulc |
| 双回归体积 / 表面 | 32.2 与 53.4 | 71.8 与 14.1 | 对照无对应计时 |
| v11 含导出全程 | 2910.3 / 33551 | 1936.8 / 20157 | 匹配 98/98 和 89/89 张对照图 |

各阶段含 I/O，受并行方式及共享负载影响。连续图 r 指有效区域交集内 Pearson 相关，掩膜另报 Dice。多模态参照与 FNIT 的去噪、配准目标和处理顺序有差异。单次实际拟合结果不能代表其他中心或临床精度。

## 版本和参考

- v13 对齐独立 orig 分支的选片、刚体配准、模型及标签定义，新增原空间骨架与三个空间的质控图。
- v12 增加可选 TOF、独立复用解剖结果、正式 FNIT 入口与本地测量表。两次访视各检查一次，TOF 可计算一次。公共入口和应用测试 170 项通过。相关底层 GPU 回归在基础版本与候选版本均为 76 项通过，1 项跳过。
- v9 至 v11 增加剩余配对表面相交的局部修复、TH3 分区体积与并发目录锁。10 例无 FLAIR 的 T1 回归共核对 400 项，均一致，未触发新修复路径。
- v6 至 v8 采用 1 mm T1 估场、三级 FA、FLAIRpial、BOLD 参考帧与标定、DeDrift 及三分量 CSF 归零。独立 10 例同输入验证中，1 mm T1 位移差均值由 0.17446 降至 0.03994 mm，三级 FA 配准与骨架输出的 Dice 中位数 0.999368。该组未验证 TOF。

[Alfaro-Almagro 等，2018](https://doi.org/10.1016/j.neuroimage.2017.10.034) · [Pruim 等，2015](https://doi.org/10.1016/j.neuroimage.2015.02.064) · [VesselBoost](https://github.com/KMarshallX/VesselBoost) · [FLIRT](https://fsl.fmrib.ox.ac.uk/fsl/docs/registration/flirt/index.html) · [FreeSurfer](https://github.com/freesurfer/freesurfer) · [Oxford DeDrift](https://git.fmrib.ox.ac.uk/falmagro/hcppipelines/-/tree/826d4d2362c82c552eca0ee9048ccac7212c2d6c/global/MNINonLinear/DeDriftMSMAllUKB) · [BIDS MRI](https://bids-specification.readthedocs.io/en/stable/modality-specific-files/magnetic-resonance-imaging-data.html)

