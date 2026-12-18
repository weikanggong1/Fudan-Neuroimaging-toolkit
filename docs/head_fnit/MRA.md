# 三维 TOF 血管成像

本版更换 T1 初始配准和逆场算法。使用新 T1 的测量及可选边界对照见[最新逐步骤复核](T1_VERIFICATION.md)。下文的整例数字对应旧 T1 输入，用于复现 v13。

`FNIT_Head_fnit` 和 `FNIT_Head_orig` 使用相同的 VesselBoost 检查点与候选定义。前者通过 FNIT 的 PyTorch 配准、卷积和连通域算子生成结果，Lee 细化使用 Numba 有序扫描。后者为独立参照。两者各自使用本流程的 T1、脑掩膜及位移场，生产过程不读取对方的图像或变换。

```mermaid
flowchart LR
    A[三维 TOF 幅度原图] --> L[低通与降采样]
    T[T1 和脑掩膜] --> R[加权刚体配准和几何初值复核]
    L --> R
    T --> B[脑掩膜填洞和物理形态学]
    R --> F[反投影到原始 TOF 网格]
    B --> F
    A --> V[VesselBoost 全图推理]
    F --> C[阈值和 26 邻域筛选]
    V --> C
    C --> N[原空间候选和 Lee 骨架]
    N --> Q[测量和 QC]
    C --> M[分别一次采样到 T1 和 MNI]
    R --> M
    M --> Q
```

## 资源和输入

- 依据 BIDS 提供 `anat/*_angio.nii.gz` 或未压缩 NIfTI，建议使用 `acq-TOF` 及 JSON。必须能从序列名、采集说明或相关实体确认三维 TOF 幅度图。排除投影、派生、定位、相位、静脉成像和二维采集。发现多套合格数据时停止并要求用 `--pick mra=文件名` 或 run 选择，不能用最大强度投影代替原始三维体积。
- 完整流程选用同一访视的结构分支。单独运行时 `anatomy` 指向已完成的 FNIT **中间**解剖目录，含同网格 `T1.nii.gz` 和 `T1_mask.nii.gz`，以及 1 mm 模板上以毫米为单位的三分量 RAS 取样位移 `T1_to_MNI_pullras.nii.gz`。不要将 FLIRT 矩阵当成 RAS 矩阵。缺少合格 TOF 或配套解剖结果时查看 selection.json。完整访视见 validation/mra_selection.json。
- `assets` 包含 `MNI152_T1_1mm.nii.gz` 和同网格的 `MNI152_T1_1mm_brain_mask.nii.gz`。模板为 182 × 218 × 182。先按[项目资源说明](../../README.md)检查本地资源与固定发布清单。
- 模型单独从[作者的权重仓库](https://huggingface.co/BrainVascuLab/VesselBoost/tree/f5cdbee052dde4f2a2a270674fd1c8d64dc8e861)取得。文件大小 26,397,082 字节，SHA-256 见下方命令。生产代码只加载通过校验的张量。模型缺失或损坏时不会改用其他分割器。无需安装 VesselBoost、scikit-image 或原版神经影像程序。

```bash
# 若本地没有已核验文件，在授权环境中从作者提供的固定版本下载。
assets=/data/study/resources
model="$assets/mra/VesselBoost/manual_0429"
mkdir -p "$(dirname "$model")"
curl -fL 'https://huggingface.co/BrainVascuLab/VesselBoost/resolve/f5cdbee052dde4f2a2a270674fd1c8d64dc8e861/weights/manual_0429' -o "$model.part" &&
  test "$(wc -c < "$model.part")" = 26397082 &&
  printf '%s  %s\n' fb318efe161b0036f2af2585fb282dd92ab45c6f0258422154340f05a2b3ef80 "$model.part" | sha256sum -c - &&
  mv -n "$model.part" "$model"
```

## Python 调用与输出

```python
from pathlib import Path
from fnit import FNIT_Head_fnit

study = Path("/data/study")
parameters = dict(
    bids=study / "bids",                  # 原始 BIDS 根
    subject="sub-example",                # 当前受试者
    session="ses-01",                     # 当前访视
    assets=study / "resources",           # 模板和模型
    work_root=study / "run",              # 原始数据树以外的工作区
    anatomy=study / "run/processing/first/sub-example-FNIT/ses-01/anat",
    mra_only=True,                        # 复用配对结构像
    batch="angiography01",                # 独立输出批次
)
plan = FNIT_Head_fnit(**parameters, check_only=True)
print(plan["route"])                     # 显示选片及依赖
result = FNIT_Head_fnit(**parameters)
print(result["directory"])               # 此次处理的结果根目录
if "qc" in result:
    print(result["qc"]["measurements"])   # 原空间统计
```

常规多模态流程自动处理可用 TOF，不传 `anatomy` 和 `mra_only`。独立模式的结果位于 `work_root/angiography/[site-*/]批次/sub-*-FNIT/ses-*/`。可选站点、选片与工作目录参数见[总入口](README.md#python-调用)。

| 位置 | 内容和单位 |
|---|---|
| `mra/angio.nii.gz`、`coverage.nii.gz`、`desc-brain_mask.nii.gz` | 原始幅度、采集视野和反投影后的脑区有效范围。采集视野包含脑外体素。 |
| `mra/desc-vesselness_map.nii.gz`、`desc-vessels_mask.nii.gz`、`vessel_skeleton.nii.gz` | 掩膜内 sigmoid 响应、二值候选和原网格单体素宽骨架。保留旧文件名，响应含义从几何滤波变为分割网络输出，未经概率校准。 |
| `mra/tof_to_T1.mat`、`t1_to_mra.mat`、`tof_to_T1_ras.txt` | FLIRT 缩放毫米坐标中的正逆向刚体矩阵，以及 TOF 到 T1 的 RAS 毫米矩阵。 |
| `mra/space-T1w_*` 和 `mni/mra/*_space-MNI152_res-1_*` | 两个目标空间各四幅图，分别为幅度、完整覆盖、响应和候选。正式 MNI 图只写在 mni 下。 |
| `mra/metrics.csv` | 延续五行测量和 measurement、value、unit 三列，记录正信号脑区体素数、候选体素数、体积 mm³、对正信号脑区的占比和连通域数。独立于既有 IDP 字典。 |
| `mra/metrics.json`、`qc.json` | 另有按全部支持区统计的占比、mL、强度中位数、各阈值计数、骨架点数、最大连通域占比、配准候选、参数、计时和输入摘要。 |
| `qc/index.html` | 原始三向最大强度投影、候选、T1 配准和标准空间叠图。完成独立对照后可附两流程重叠图与连通性检查。 |

## 命令行

```bash
FNIT_Head_fnit --mra-only --bids /data/study/bids --subject sub-example --session ses-01 \
  --assets /data/study/resources --work-root /data/study/run --batch angiography01 \
  --anatomy /data/study/run/processing/first/sub-example-FNIT/ses-01/anat
```

### 流程参数

1. 以 `max(1, round(1/spacing_mm))` 确定各轴降采样步长。仅在步长大于 1 的轴上做标准差为 0.43 倍步长的高斯平滑。用头信息形成保中心的刚体初值。以 T1 脑掩膜加权做 6 自由度归一化互信息拟合，关闭全角度搜索。初值与拟合须通过位移 ≤25 mm、转角 ≤18°、覆盖 >12%、标准化互信息 >0.012 及梯度相关 >0.01 等检查。合格者按 48 箱标准化互信息加 0.1 倍梯度相关择优。
2. T1 脑掩膜先填洞，按欧氏距离膨胀 4 mm、腐蚀 3 mm 后再填洞。分块反投影到采集网格。对全图做最近邻尺寸调整，各轴上调到 64 的倍数并保持首尾体素中心，按整幅图总体标准差归一化。以 64³ 不重叠块、每批两块推理。恢复原始网格后限制在脑支持区。
3. 保留响应 ≥0.1 且 26 邻域至少 10 个体素的连通域。按原始仿射行列式计算体积，采用 [Lee 细化](LEE.md)。骨架点数受采样间距和分支影响，不能直接当作毫米长度。
4. 幅度和响应采用三线性插值。覆盖由全一图的线性响应 ≥0.99999 确定。MNI 目标先应用本次 FNIT 的 T1 位移，再应用逆刚体，每张原图到各目标空间只插值一次。要求候选落在采集视野内且至少 65% 落在模板脑区，模板脑区覆盖至少 12%。
5. 使用 [FNIT 加权 NMI](../flirt/README.md) 修复原有刚体入口拒绝权重及代价核漏用权重的问题。掩膜采用 `resample_world_image(..., interpolation="nearest-center")`，以 float64 体素坐标直接索引，半体素向上取整，中心范围外置零。该模式只接受 `coordinate_precision="float64"` 和 `boundary="grid-constant"`。原有 nearest 和连续图默认行为不变。高分辨率图像中，归一化网格转 float32 会使少量恰在取整边缘的点选错侧。

## 独立参考

[原版流程说明](../head_orig/README.md) 和 [BIDS 参考入口](../../validation/FNIT_Head_orig/USAGE.md) 说明完整参照的环境与调用。下列为原版配准的等效命令。输入是低通 TOF、T1、同网格参考权重和低通网格的头信息初始矩阵。模型按作者公布的参数和固定权重本地推理，无对应 FSL 分割命令。

```bash
flirt -in "$lowpass_tof" -ref "$t1" -refweight "$brain_mask" -init "$header_matrix" \
  -nosearch -dof 6 -cost normmi -omat "$lowpass_rigid"
```

[对照脚本与图例](../../validation/head_fnit/COMPARE_ORIG.md)逐项检查原始图、T1、MNI、共同变换及运行时间。参照软件的结果只能进入独立比较。

## 验证

两次真实访视仅一次有 3D TOF，按 BIDS 预检和独立入口各执行两例。缺少 TOF 的访视仅记录跳过原因。以下是有采集的一次，来源为 524 × 640 × 254 的 5 T 幅度像。两端输入文件摘要一致。对照为同一访视已验收的 FNIT_Head_orig，未重新执行原软件或其他上游模态。

| 对照项目 | 旧版 FNIT | 本版 FNIT |
|---|---:|---:|
| 原空间候选 Dice | 0.79727 | 0.99397 |
| 原空间共同支持区内候选 Dice | 0.82619 | 0.99990 |
| 原空间骨架 Dice | 无 | 0.96182 |
| T1 共同脑区逆向坐标平均差，mm | 0.79702 | 0.24325 |
| T1 共同脑区强度 r | 0.78723 | 0.97582 |
| T1 候选 Dice | 0.50807 | 0.84956 |
| 1 mm MNI 候选 Dice，各自独立配准 | 0.47921 | 0.81948 |
| MNI 共同支持区内响应 r | 0.57786 | 0.92606 |
| MNI 采集视野 Dice | 0.99097 | 0.99347 |
| 仅验证时共用参考变换的 MNI 候选 Dice | 0.78032 | 0.99354 |

- FNIT 为 343,379 个候选体素，16.21876 mL。原软件为 343,239 个体素，16.21214 mL。差 0.041%。两端三维骨架分别为 14,992 和 15,020 个体素。没有人工标注，这些结果只衡量复现程度。
- 最大连通域占比为 49.62% 和 85.43%。在共同支持区内阈值判定完全一致。仅将原版候选限制在 FNIT 支持区后，其最大连通域占比降至 49.73%。原版最大连通域的 293,216 个体素中，169,719 个和 122,599 个落入 FNIT 的两个独立连通域。相近的体积不能保证血管连通性一致，分析连续血管树前应看图复核边界。
- 与原软件共用 T1 及其掩膜的受控配准检查中，平均坐标差为 0.00259 mm。换回各自上游输入后，不同掩膜会影响局部刚体优化和最终细小血管的位置。正式图使用 FNIT 自己的变换。原空间 18 个文件及标准空间 10 个文件的名称、14 幅 NIfTI 网格逐一核对。SciPy 单独回放 FNIT 复合变换时，原先 1 个 MNI 掩膜体素的取整差异降至 0，覆盖也完全一致。幅度与响应在非零并集的 MAE 分别为 0.000168 和 0.000000077。
- 默认允许 TF32。仅在网络卷积中使用 FP32，固定原版脑掩膜时 TF32 与原版在 24 个候选体素上有差异，FP32 为 0。相同掩膜上的 Lee 细化也逐体素一致。这两项检查不代替独立配准对照。

### 耗时与版本

| 已有 T1 结果的单次处理，秒 | FNIT | orig |
|---|---:|---:|
| 配准和初始检查 | 7.41 | 64.33 |
| 生成支持区、原始图保存和推理 | 12.95 | 49.25 |
| 细化、T1 重采样和质控 | 14.20 | 20.79 |
| 原空间与 T1 小计 | 34.56 | 134.37 |
| MNI 映射、写盘和质控 | 9.62 | 82.89 |
| 两段合计，取未四舍五入值 | 44.17 | 217.26 |

FNIT 使用一张 H100 PCIe，PyTorch 峰值分配 1.91 GB。推理 3.44 秒，Lee 细化 0.35 秒，已计入各自阶段。FNIT 从分支启动到最终摘要复验为 44.40 秒。原版使用 CPU 推理。两套流程复用各自已有的 T1，合计均不含导入、上游 T1、完整访视的归档和独立比较，计时受共享节点和压缩写盘影响。

v13 增加加权 NMI、VesselBoost、Lee 骨架、最近邻取整和分项 QC。v12 曾使用相关比与 Frangi，并在本例独立计算 30.58 秒，未包含骨架及新增的原图与质控写出。两版物理量和掩膜定义不同，合并批次前应重新处理 TOF。

### 来源

[VesselBoost 模型实现与版本](https://github.com/KMarshallX/VesselBoost/tree/3f028bbd6784c8fac82ac872a70aa06de2e162ae) · [作者论文](https://apertureneuro.org/article/123217) · [FLIRT](https://fsl.fmrib.ox.ac.uk/fsl/docs/registration/flirt/index.html) · [Lee 等，1994](https://doi.org/10.1006/cgip.1994.1042)。本模块使用 FNIT 自有推理实现，作者模型和代码均不随包分发。
