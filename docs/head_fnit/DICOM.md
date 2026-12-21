# 联影 HEAD 从 DICOM 到 BIDS

## 输入和处理目标

`convert_visit` 处理一次独立的联影 HEAD 检查。它既能从原始 DICOM 开始，也能接收已经运行 dcm2niix 的单目录结果。两条路径都会重新读取 DICOM 头、核对体素和方向，最后按协议与图像类型组织影像。已有 BIDS 只需补录时，使用[私有字段复核接口](UIH.md)。

```mermaid
flowchart TD
    A[一次联影 DICOM 检查] --> B[dcm2niix 匿名转换]
    C[已有转换目录] --> D[索引单次检查]
    B --> D
    A --> D
    D --> E[核验 VFrame 层序、相位编码、读出、扩散及 ASL]
    D --> F[逐片核验 QSM 编码、相位比例与体素]
    E --> G[按协议、类型和回波时间分组]
    F --> G
    G --> H[bids · 结构、MEGRE、TOF、扩散、场图、静息态]
    G --> I[supplemental · 扫描仪图及待核实 ASL]
    G --> J[检查记录及文件清单]
    H --> K[FNIT 访视预检]
    I --> K
```

## Python 与命令行

用项目 Conda 环境运行。输入适配器使用 pydicom、nibabel、NumPy。若从 DICOM 直接启动，还需 PATH 中的 dcm2niix，可用 `conda install -n fnit -c conda-forge dcm2niix pydicom`。从已转换目录继续时无需运行 dcm2niix。FNIT 的 GPU 预处理从 BIDS 开始。

```python
from pathlib import Path
from fnit.head_fnit.dicom import convert_visit
from fnit.head_fnit import FNIT_Head_fnit

project_directory = Path("project")
visit_directory = project_directory / "converted" / "visit01"
conversion = convert_visit(
    dicom_root=project_directory / "dicom" / "visit01",  # 一次检查的目录
    output=visit_directory,      # 新目录，不能放进原始检查目录
    subject="sub-example",       # 字母和数字组成的匿名编号
    session="ses-01",            # 默认 01，可带 ses- 前缀
    converted=None,              # 或填先前转换的同次检查单层目录
    workers=1,                   # DICOM 头读取线程数，允许 1 至 8
)
preflight = FNIT_Head_fnit(
    bids=visit_directory / "bids",
    supplemental=visit_directory / "supplemental",
    subject="sub-example", session="ses-01",
    assets=project_directory / "assets",   # 已核验的模板、图谱和模型
    work_root=project_directory / "work", # 独立的运行目录
    check_only=True,                       # 核对选片、资源和可执行分支
)
```

```bash
# 单次调用，包含转换、参数校验和整理
python -m fnit.head_fnit.dicom --dicom-root project/dicom/visit01 \
    --subject sub-example --session ses-01 --output project/converted/visit01 --workers 1

# 对应原转换器。已有以下结果时，使用 --converted 显式复用
mkdir -p project/raw_nii
dcm2niix -g i -b y -ba y -d 9 -z i -w 2 -f 's%s' -o project/raw_nii project/dicom/visit01
python -m fnit.head_fnit.dicom --dicom-root project/dicom/visit01 \
    --converted project/raw_nii --subject sub-example --output project/converted/recheck

# 校验后按常规入口继续处理，去掉 --check-only 即开始预处理
bids-validator project/converted/visit01/bids
python -m fnit.head_fnit --bids project/converted/visit01/bids \
    --supplemental project/converted/visit01/supplemental --assets project/assets \
    --work-root project/work --subject sub-example --session ses-01 --check-only
```

## 输出和范围

- `bids/sub-*/ses-*/` 含 `anat`、`func`、`dwi`、`fmap` 等实际采集的目录。每张影像配同名 JSON，扩散另有 bval、bvec。MEGRE 从短到长按 TE 排序，幅度与相位配对。联影 QSM 协议的 P 经逐片验证后转为弧度，`*_part-phase_MEGRE.json` 声明 `Units` 为 `rad`，保留 `UIHPhase` 和对应图像的 `ImageSHA256`。未能确认比例的原始相位保留 `arbitrary`，不得直接作为弧度反演。按 HEAD 研究约定将功能像标为 task-rest，不用单层私有状态来判定任务。
- `supplemental/sub-*/ses-*/scanner` 保留厂商 QSM、SWI、`LocalPhaseEcho*` 与 `DeltaP` 等，常规 MSH 仅作补充。LocalP 和 DeltaP 单独核验与转换，不能代替 P。QSM 逐片核验后写明 ppb、来源、原始量化参数、符号处理与新文件 SHA-256。已为 ppb 的像素不乘或除以 1,000。其他站点的显式 ppm 输入只在读取后换算一次。CSF 归零只平移数值，核验了有符号存储，未独立确定物理极性。
- `perf_pending` 用于配对数据可恢复、标记方式或背景抑制仍待核实的 ASL。输出四维影像、逐卷 PLD、M0 和 aslcontext.tsv。同刻同类卷保留原顺序。缺少原始配对时只保留实际存在的厂商图，不生成配对或 ATT。恢复成功后使用逐层原始像素复查，将采集角色和影像摘要写入补充访视下的 `asl_dicom.json`。B 的 1.8 秒为标记后延迟，标记持续时间待核实。
- `uih_audit.json` 记录序列、已核实和待核实的字段、耗时和体素数。`conversion.json` 也是 Python 返回值，列出影像相对路径、角色计数、直接 Hz 场图是否可用，以及未映射的序列号。保留原始 DICOM 或完整转换目录用于复核。未提供 CEST 等其他协议的自动 BIDS 命名。
- 本入口面向已验证的联影 HEAD 协议。重复候选、回波不配对、反相几何不符或 QSM 单位证据冲突会停止。其他厂商沿用现有 BIDS 入口。原始解剖仍可能包含面部特征，应留在获准的研究环境。

## 转换后的相位复查

```python
import json
import nibabel as nb
import numpy as np

# 接续上面的 convert_visit 示例。例中只选第一回波。
phase_path = next((visit_directory / "bids").rglob("*_echo-1_part-phase_MEGRE.nii.gz"))
phase_info = json.loads(phase_path.with_suffix("").with_suffix(".json").read_text())
if phase_info["Units"] == "rad":
    phase_radians = nb.load(phase_path).get_fdata(dtype=np.float32)
    print(phase_radians.shape, phase_info["UIHPhase"]["StoredToRad"])
    # StoredToRad 描述原 DICOM 整数，当前数组已是弧度。
```

该换算只适用于已验证的联影 QSM 序列。B0 场图、EPI 读出、GRE 幅度及定量 QSM 各自使用独立规则。已重建的联影 QSM 直接进入 ppb 后处理。详见[逐层检查和待核实情形](UIH.md)。

## 两例复核记录

### 联影相位写为弧度

两次访视分别使用原始 DICOM 与原有 dcm2niix 转换缓存。每例用 4 线程构建索引，两例同时运行。计时从 `convert_visit` 读取缓存开始，至新的 BIDS 和补充目录完整写出，未重复运行 dcm2niix。下表为单次墙钟耗时。

| 指标 | A | B |
|---|---:|---:|
| 相位核验及写出，秒 | 19.89 | 60.84 |
| 私有字段校验和副本写出，含相位，秒 | 128.06 | 119.63 |
| 整理全程，含以上步骤，秒 | 303.10 | 277.42 |
| 写为弧度并逐体素回查的相位图 | 17 / 17 | 15 / 15 |
| 对照上一版，非相位图像素完全一致 | 47 / 47 | 40 / 40 |
| BIDS 错误 / 警告 | 0 / 383 | 0 / 271 |

两例的 NIfTI 清单、形状和空间坐标均与上一版一致。厂商 QSM 仍为 ppb，ASL 文件绑定和 FNIT 预检通过。相位整数回算误差为零，[逐回波验证](UIH.md)记录了数值精度与复查方法。BIDS 警告来自推荐字段和作者栏。另存的新目录保留在受控环境中。两次测试的并发和读写负载不同，表内耗时用于单次复现记录。

### 较早版本

下表为上一版保留原始相位时的基线。两例先用原有 dcm2niix 独立转换，再通过 `--converted` 运行全部核验和整理。用时含本机读写，未把预处理、校验程序或其他分支加入转换耗时。

| 指标 | A | B |
|---|---:|---:|
| DICOM 实例 | 13,294 | 8,773 |
| dcm2niix 原始转换，秒 | 171.63 | 77.81 |
| 私有字段核验和临时目录写出，秒 | 35.48 | 20.80 |
| 完整整理，含上述核验、ASL 绑定和发布，秒 | 128.80 | 113.16 |
| 转换及整理总计，秒 | 300.43 | 190.97 |
| BIDS / 补充影像 | 28 / 36 | 20 / 35 |
| BIDS 错误 / 警告 | 0 / 383 | 0 / 271 |
| 对照已有影像，逐体素完全一致 | 30 / 30 | 21 / 21 |

对照包括所有新 BIDS 影像、两例 QSM 和 A 的配对 ASL。核验通过的字段见[逐序列表](UIH.md)。两例预检均通过。B 没有 TOF 且仅有厂商灌注数据。首次整理时发现 A 的两套 SBRef 读出异常，当前版本已剔除无证据的读出值。剩余警告为推荐元数据与作者栏，不回填设备序列号或虚构作者。既有整理目录未被覆盖。

上一版整合测试共 302 项通过，10 条警告来自测试中 pydicom 的弃用提示。两次访视均核实了 ASL 文件摘要和厂商 QSM 侧车中的单位、来源与像素一致性。BIDS 校验、FNIT 预检及算法对照分别统计，不能用单元测试替代实际影像对照。

### 版本与来源

初版使用 dcm2niix 已有侧车信息，分散维护扫描协议。随后增加私有字段索引、逐体素回查、ppb 来源记录、未确认项隔离与新目录发布。本版增加联影 P、LocalP 和 DeltaP 的弧度换算与重复转换检查。对照转换命令见上文。参见 [dcm2niix 源码](https://github.com/rordenlab/dcm2niix)、[pydicom](https://github.com/pydicom/pydicom)、[BIDS MRI 规范](https://bids-specification.readthedocs.io/en/stable/modality-specific-files/magnetic-resonance-imaging-data.html)、[Li 等，2016](https://doi.org/10.1016/j.jneumeth.2016.03.001)及 [Gorgolewski 等，2016](https://doi.org/10.1038/sdata.2016.44)。

