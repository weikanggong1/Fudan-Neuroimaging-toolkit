# 从非联影多回波 GRE 幅相重建 QSM

`FNIT_Head_fnit` 在 BIDS 访视内自动选择重建分支，也可以用下方独立入口从幅相和脑掩膜开始。计算使用 FNIT 与 PyTorch，无需外部影像程序。**重建输出为未定零点的 ppb 图**。只有配套 T1、脑室取样和配准通过后，HEAD 流程才生成 CSF 归零图及相应 IDP。

```mermaid
flowchart TD
    A[BIDS 多回波幅度] --> B[T2* 和 R2*]
    A --> C{采集及相位证据}
    C -->|联影 3 T 或 5 T| V[已核验的厂商 QSM]
    C -->|非联影且幅相成对| D[核对弧度、极性、场强、读出和网格]
    C -->|无可用来源| X[保留幅度拟合和跳过原因]
    D --> E[检查通道合并与回波模型]
    E --> F[解缠、相位质量筛选、按采集方案拟合总场]
    F --> G[V-SHARP 去背景场]
    G --> H[iLSQR 反演和条纹估计]
    H --> I[原网格 ppb 图及有效掩膜]
    V --> I
    I -->|具备解剖结果| J[侧脑室 CSF 归零、T1 和 1 mm MNI 投影]
    B --> K[区域统计与 QC]
    J --> K
```

## BIDS 输入选择

- 单次访视的 `anat/` 提供形如 `sub-example_ses-01_acq-gre_echo-1_part-mag_MEGRE.nii.gz` 和 `…_echo-1_part-phase_MEGRE.nii.gz` 的文件。每个回波一对，同一组实体、同一三维网格，回波编号从 1 连续递增，至少两对。选择同一组扫描时检查 `acq` 与 `run`。多组扫描可以在访视入口用 `picks={"gre": "1"}` 指定 run。
- 需要原始包裹相位，不能用高通滤波相位、LocalP、DeltaP、SWI 合成图或最小密度投影。两类影像的同名 JSON 均需有 `Manufacturer` 和 `EchoTime`。支持 BIDS 元数据继承。单位、相位方向及读出须有采集依据，任意单位不自动换算。下表中以 QSM 开头的键为 FNIT 的补充约定。
- 非联影有合格的成对幅相时优先重建，缺少合格相位时可以读取另行提供的同网格、有明确单位的磁化率图。联影只走[厂商图分支](../head_fnit/QSM_VALIDATION.md)。两者均不可用时，保留可计算的 T2* 和 R2*，在输入选择记录中说明缺项。已经选择的定量图如有单位冲突或摘要不符，停止该访视并提示检查。
- 可在 `supplemental/sub-example/ses-01/scanner/` 下放置 `sub-example_ses-01_desc-QSMbrain_mask.nii.gz`。这是首回波网格上的三维二值脑掩膜。没有它时，访视流程用 FNIT BET 提取首回波脑区，请检查覆盖。独立命令要求明确给出掩膜。

| 字段 | 数值与意义 |
|---|---|
| `Manufacturer` | 同次扫描使用一致的厂家字符串。独立入口也检查联影保护。 |
| `EchoTime` | 秒。每对文件各有一个相同的数值，按回波严格递增。堆叠图的配置文件用数值数组。 |
| `Units` | 作用于读取 NIfTI 缩放后的相位，必须为 `rad`。幅度只要求非负、有限、各回波采用一致强度尺度。 |
| `MagneticFieldStrength` | 场强，T。 |
| `ImagingFrequency` | 质子频率，MHz，优先使用扫描头。缺失时按 42.57747892 MHz/T 计算，已有值需与场强相符。 |
| `QSMPhaseSign` | 数字 1 或 −1，将测得的相位斜率转换到下述偶极核约定。不得仅按厂家填值。建议在 `QSMPhaseSignSource` 记录序列、体模或原始参考的依据。 |
| `QSMReadout` | `monopolar` 或 `bipolar-corrected`。后者表示已校正奇偶回波初相位差。未校正的双极性采集不能直接重建。 |
| `QSMB0Direction` | 可选，B₀ 在三个图像轴上的单位方向向量。默认将 RAS 上下轴投影到正交图像轴，保留斜位方向，拒绝剪切网格。 |
| `PhaseHighPassFiltered`、`ImageType` | 若前者为真或后者指明滤波、局部相位等，阻止反演。输入方仍须确认相位来源。 |

## Python 与命令行

逐回波文件接口使用相邻 JSON，顺序由调用者提供。以下假设已经在真实采集记录中确认了单位、符号和读出。把 `echo_count` 改成实际回波数。

```python
from pathlib import Path
from fnit.head_qsm.reconstruct import reconstruct_files

anatomy = Path("study/bids/sub-example/ses-01/anat")
echo_count = 5
def files_for_part(part):
    return [anatomy / f"sub-example_ses-01_acq-gre_echo-{echo}_part-{part}_MEGRE.nii.gz"
            for echo in range(1, echo_count + 1)]

# 对齐到首回波的二值掩膜，保持原网格，无需 T1
report = reconstruct_files(
    magnitudes=files_for_part("mag"), phases=files_for_part("phase"),
    brain_mask=Path("masks/gre_brain.nii.gz"), output=Path("results/native"),
    device="cuda:0", config=None,
)
print(report["valid_voxels"], report["seconds"], report["inversion"]["streaking"])
```

```bash
# 双回波，两个参数列表的顺序一一对应
python -m fnit.head_qsm.reconstruct \
  --magnitude "$mag_echo1" "$mag_echo2" --phase "$phase_echo1" "$phase_echo2" \
  --mask masks/gre_brain.nii.gz --output results/dual --device cuda:0

# 已堆叠的幅度与相位各一个文件
python -m fnit.head_qsm.reconstruct \
  --magnitude magnitude.nii.gz --phase phase_rad.nii.gz --config acquisition.json \
  --mask masks/gre_brain.nii.gz --output results/stacked
```

| Python / CLI | 说明 |
|---|---|
| `magnitudes` / `--magnitude` | 逐回波三维幅度文件列表，或只含一幅四维或五维图的列表。堆叠数据轴顺序为 X、Y、Z、回波、可选通道。 |
| `phases` / `--phase` | 与幅度形状、仿射和回波一致的相位文件列表。 |
| `brain_mask` / `--mask` | 同网格、非空、取值为 0 或 1 的三维 NIfTI。 |
| `output` / `--output` | 独立结果目录，使用新路径以避免覆盖既有重建。 |
| `device` / `--device` | 默认 `cuda:0`，小规模算子检查可指定 `cpu`。使用 float32 场与复数运算，CUDA 允许 TF32。 |
| `config` / `--config` | 堆叠文件必须提供上表的 JSON 配置。逐回波模式使用同名侧车。 |

下例表示一组已确认正号的单极性双回波配置。每个数值都应按真实协议填写。

```json
{"Manufacturer":"Siemens","EchoTime":[0.00525,0.01108],"Units":"rad",
 "MagneticFieldStrength":3,"ImagingFrequency":123.261,
 "QSMReadout":"monopolar","QSMPhaseSign":1}
```

### 张量与图像输出

`field_estimate(magnitude, phase_rad, mask, echo_times_s, voxel_mm, frequency_hz, phase_sign, readout)` 返回总场 ppb、相位可靠掩膜和回波质量字典。`reconstruct(magnitude, phase_rad, mask, echo_times_s, *, voxel_mm, b0_direction, frequency_hz, phase_sign, readout)` 再执行[背景场与反演](DIPOLE.md)，返回图像张量字典和审计字典。输入为同设备 float32 幅相及 bool 掩膜，维度同堆叠图。`voxel_mm` 是按图像轴排列的三个体素边长。`frequency_hz` **按 Hz 输入**。其余参数依次对应上表中的回波时间、主场方向、相位方向和读出方式。

| 文件名 | 内容 |
|---|---|
| `total_field_ppb.nii.gz`、`local_field_ppb.nii.gz` | 未扣背景和扣背景后的相对场。 |
| `QSM_recon.nii.gz` | 未扣 CSF 的磁化率，ppb，掩膜外为零，保留输入相位方向的换算记录。 |
| `phase_reliable_mask.nii.gz`、`QSM_input_mask.nii.gz` | 相位质量和最终反演有效区。用后者判断零值是否在有效区。 |
| 同名 JSON、`reconstruction.json` | 单位、源文件及侧车摘要、方向、回波权重、实际覆盖、两轮停止原因和计时。 |
| `reconstruction.png` | 有效体素最多的轴位切片，显示总场、局部场和反演结果。访视 QC 同时提供 CSF 归零图。 |

## 与牛津实现的关系

### 回波模型

正向约定为 `FFT(ΔB/B₀) = (1/3 − (k·b)²/|k|²) FFT(χ)`，b 为主场单位方向。相位斜率乘 `QSMPhaseSign × 10⁹ / (2π × frequency_hz)` 得到相对场 ppb。保持关闭 GDC。`reconstruction.json` 的 `field.estimator` 与 `field.anchor` 记录实际路径。

| 采集 | 相位与总场 | 质量掩膜 |
|---|---|---|
| 双回波 | 从首对回波的复共轭积估计斜率，以标准差 4 个体素的高斯核平滑每个通道的复初相位，按各回波自身幅度合并通道。分别求解正余弦拉普拉斯方程。令 wᵢ = TEᵢ exp(−TEᵢ/0.040)，斜率为 Σwᵢφᵢ / ΣwᵢTEᵢ，TE 用秒。若两幅校正相位均落在 ±π/2 内则直接合并。 | 2 mm 球内的圆统计相干度。前阈值为 0.6、0.5，后阈值为 0.7、0.6。 |
| GE 三回波，已合并通道 | 对已校正层间交替极性的相位，用短回波间隔约束整圈数，再拟合带截距的直线。等间距时以 3×3×3 邻域内有效斜率均值核对孤立跳变。邻域有效比例至少一半时只校正整数圈。 | 沿用牛津 GE 的固定 0.8 × 0.8 × 3 mm 质量核分箱，前阈值 0.7、0.6、0.45，后阈值 0.7、0.7、0.55。该分箱是旧协议的约定。去背景场和反演使用实际体素尺寸。 |
| 其他三回波及以上 | 沿用双回波通道校正。等间距时累加相邻回波共轭积，非等间距时只用首对。所有回波共用一个斜率预测值选择整圈数，按幅度平方加权、过原点拟合斜率。 | 3×3×3 圆统计相干度，首回波 0.7、其余 0.6。保留脑区内部作为初始去背景支持，最终取可靠区交集。这一路径为 FNIT 扩展。 |

双回波与 GE 三回波先按切片去掉小于 300 像素的连通区域、填补小于 50 像素的孔洞，再填三维封闭孔洞。V-SHARP 后最小区域为 200，孔洞阈值分别为 30、20。未进入最终掩膜的边界局部场需保留，供 iLSQR 计算权重。有效区少于 100 个体素或不足输入的 20% 时停止。双回波 T2* 采用对数比，R²=1 和 RMSE=0 来自两点定参。三个及以上回波采用单指数最小二乘，至少需要 min(4, 回波数) 个有效点。

`reconstruct_files` 根据厂家和回波数选路。GE 厂家字符串支持 GE、GE Medical Systems、GE Healthcare，忽略大小写及首尾空格。五维数据按通道处理。张量接口额外接受关键字 `ge_three_echo=False`，仅在上述 GE 采集时传 True。实部和虚部转相位前需确认转换器是否已经做过隔层极性校正。程序不会根据厂家推断磁化率正负号。

```python
import torch
from fnit.head_qsm.field import field_estimate, mr_phase_unwrap

# 同一网格，幅度、弧度相位均为 XYZ×3，掩膜为 XYZ
total_ppb, reliable_mask, quality = field_estimate(
    magnitude=gre_magnitude, phase_rad=gre_phase_rad, mask=brain_mask.bool(),
    echo_times_s=[0.004404, 0.009740, 0.015076], voxel_mm=(1., 1., 1.),
    frequency_hz=127771000., phase_sign=-1, readout="monopolar",
    ge_three_echo=True,  # 仅限已确认极性的本例 GE 三回波
)

# 单独检查双回波路径上的第一幅已合并相位
masked_phase = torch.where(brain_mask.bool(), combined_phase_rad, 0.)
unwrapped_rad = mr_phase_unwrap(masked_phase, voxel_mm=(1., 1., 1.), pad_voxels=64)
```

`mr_phase_unwrap` 接收单个已合并回波的三维有限弧度图。三个图像轴的体素尺寸用毫米表示。每边补指定整数个零相位体素，奇数轴在末端另补一个。使用双精度 FFT，逆算子直流为零。输出与输入的网格、精度和设备相同，保留边界外的解。完整命令行见上文，原版调用为 `[uw,~]=MRPhaseUnwrap(phase,'voxelsize',voxsz,'padsize',[64 64 64])`。

### 独立的原软件调用

[牛津包装脚本](https://git.fmrib.ox.ac.uk/falmagro/uk_biobank_pipeline_v_1.5/-/blob/41a97c95cdabbddcd10b3f398e7e48d7764c6209/bb_QSM_pipeline/bb_QSM_main)需要 UKB 目录、配套掩膜、变形、编译程序及匹配的 MCR。普通 BIDS 不能直接作为该命令的输入。

```bash
"$BB_BIN_DIR/bb_QSM_pipeline/bb_QSM_main" -subjdir "$ukb_dir" -ne 2 -GDC 0
"$BB_BIN_DIR/bb_QSM_pipeline/bb_QSM_main" -subjdir "$ge_dir" -ne 3 -GDC 0
```

FNIT 根据[UK Biobank 方法](https://pmc.ncbi.nlm.nih.gov/articles/PMC9174052/)和[多通道相位合并原理](https://pubmed.ncbi.nlm.nih.gov/29034511/)独立实现。相位质量指标、解缠边界、背景场离散化、条纹估计、幅度拟合与多回波扩展均可能产生差异。[v16 直接对照牛津与 STI 原程序](OXFORD.md)，含输入适配、测试范围、逐步误差与耗时。

## v16 真实数据验证

见[与牛津逐步对照及 Skyra 极性检验](OXFORD.md)。新旧版在相同输入下对牛津的 QSM 相关性从 0.96686、0.73572 提高至 0.99999982、0.99701。结果取三方共同支持区。下方保留以前的验证条件和分母。

## v15 真实数据验证

两次公开 3 T 采集来自 [Chan 等提供的 QSM 共识数据 v0.2.1](https://doi.org/10.5281/zenodo.7795492)。采用单极性序列，Siemens Prisma 的相位方向取 +1，GE Discovery MR750 取 −1，依据数据集的相位准备及 SEPIA 配置。比较时使用 FNIT 有效掩膜、公开 FANSI 掩膜和 MEDI 非零区域的交集。各图没有共同的 CSF 定零点，误差采用差值减去三维交集上的平均差后计算的 MAE。参照是公开重建结果，未在本机重新运行 FANSI 和 MEDI。

| 输入 | 共同体素 | 总场 / 局部场 r | 与 FANSI 的 r / MAE (ppb) | 与 MEDI 的 r / MAE (ppb) |
|---|---:|---:|---:|---:|
| Siemens 5 回波，提供掩膜 | 1,206,885 | 0.9991 / 0.9339 | 0.8036 / 12.19 | 0.7964 / 12.74 |
| GE 6 回波，提供掩膜 | 1,171,727 | 0.9991 / 0.9146 | 0.7995 / 12.14 | 0.7927 / 12.01 |
| Siemens 5 回波，自动脑提取 | 1,206,885 | 0.9989 / 0.9084 | 0.7841 / 12.63 | 0.7761 / 13.20 |
| GE 6 回波，自动脑提取 | 1,171,727 | 0.9984 / 0.8678 | 0.7670 / 12.91 | 0.7595 / 12.79 |
| Siemens 取前 2 个回波 | 1,226,584 | 0.9992 / 0.8917 | 0.7618 / 16.56 | 0.7445 / 17.39 |
| GE 取前 3 个回波 | 1,196,694 | 0.9996 / 0.9229 | 0.8110 / 14.23 | 0.7904 / 14.46 |

后两行由同一批真实采集截取，仍与全回波参考图比较，用于检查双回波和三回波入口，不能当成独立采集或牛津原序列。提供掩膜时覆盖公开 FANSI 掩膜的 88.75% 和 88.39%。自动提取的相关性更低，建议优先核查脑边界、前额部和鼻窦邻近区域。独立接口和 BIDS 入口在提供同一掩膜时两幅 QSM 逐体素相同。

![公开数据的三种磁化率图和差值](reference.png)

图改编自 Kwok-Shing Chan、José P. Marques、Pascal Spincemaille 和 Yi Wang 的[公开示例数据](https://doi.org/10.5281/zenodo.7795492)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。原生轴位切片从零计数，分别为 70 和 73。前三列为原值，后两列为中心化差值。统一色阶 ±80 ppb。

### 分步时间与交叉检查

下表为共享 H100 上一次成功调用的墙钟秒数。前三步同步 GPU 后计时。反演分支总时间还包括输入输出、摘要和绘图。访视时间包括幅度拟合、导出与 QC，公开数据没有配套 HEAD 解剖，跳过配准、CSF 和区域测量。共享负载和文件缓存会影响实测，重试等待未计入。

| 输入 | 相位 | V-SHARP | iLSQR | 重建含读写 | BIDS 访视 |
|---|---:|---:|---:|---:|---:|
| Siemens 5 回波 | 0.36 | 0.02 | 1.97 | 6.93 | 13.43 |
| GE 6 回波 | 0.46 | 0.02 | 4.69 | 11.12 | 34.11 |
| Siemens 前 2 回波 | 0.28 | 0.01 | 1.67 | 5.46 | 24.27 |
| GE 前 3 回波 | 0.43 | 0.05 | 2.89 | 7.33 | 15.63 |

独立复跑全回波含读写 8.79 和 10.56 秒，显存峰值 2.21 和 2.45 GB。首次运行曾达 138.46 和 20.78 秒。去条纹估计的两次全回波测试均达到 100 次上限。仅将上限放宽到 300 后，分别在 224 和 227 次达到容差，单独 iLSQR 由 3.03 / 1.59 秒变为 4.48 / 2.53 秒。两例对 FANSI 的 r 降至 0.797 / 0.790，对 MEDI 降至 0.791 / 0.787。默认上限仍为 100，使用者可在[算子接口](DIPOLE.md)中调整。

### HEAD 原软件复跑

独立 HEAD orig 对非联影只完成幅度拟合和相位导出，未实现此处的 QSM 反演。以下对照逐一核实幅度、TE、网格和掩膜。orig 计时包含进程启动，FNIT 从拟合阶段开始计时并包含 QSM，两个时间窗口不同。四次采集共 21,704,286 个配对有效体素，各例掩膜 Dice 均为 1。原生 T2*、R2* 相关系数均大于 0.999999999999。

| 扫描 | 配对体素 | T2* MAE (ms) | R2* MAE (s⁻¹) | orig 秒 | FNIT 秒 | 其中 QSM 秒 |
|---|---:|---:|---:|---:|---:|---:|
| Prisma | 3,569,841 | 8.45e−7 | 1.64e−8 | 27.34 | 15.99 | 7.43 |
| Discovery MR750 | 3,460,859 | 6.23e−7 | 2.03e−8 | 34.82 | 18.51 | 8.69 |
| Skyra 一 | 7,682,347 | 1.39e−6 | 2.09e−8 | 54.38 | 35.09 | 16.79 |
| Skyra 二 | 6,991,239 | 1.33e−6 | 1.98e−8 | 51.49 | 26.70 | 10.37 |

两次 Skyra 为另外两次 HEAD 3 T 六回波采集。按各自源文件的 12 位存储、NIfTI 斜率和截距核对 4,224 张幅相 DICOM，读取缩放后数值再乘 π/4096，回转整数误差为零。v15 以同版本 E11 单极性协议推定正号，后续用同访视独立场图及偶极场检验交叉核对。这一换算只适用于上述文件。两次重建的 1 mm MNI 脑内覆盖为 93.17% 和 92.32%，各生成 16 项 QSM。缺少已知真值，不能据此推断临床准确度。参见[配准与参考值复核](../head_fnit/QSM_VALIDATION.md)。

## 版本与来源

- v16 修复跨回波整圈错位、通道权重、相位质量掩膜、GPU 连通区域处理及反演边界。
- v15 增加非联影幅相入口、PyTorch 张量接口、双回波幅度拟合、相位质量图、V-SHARP、iLSQR 及独立重建 QC。五维多通道输入仅做算子检查，真实验证均为已合并通道。
- v14 建立联影单位和厂商图来源核验。详见[联影转换](README.md)、[私有字段](../head_fnit/UIH.md)和[历史复测](../head_fnit/QSM_VALIDATION.md)。
- [Oxford QSM 代码库](https://git.fmrib.ox.ac.uk/cwang/uk_biobank_qsm_pipeline)、[UKB 脑影像处理说明](https://biobank.ndph.ox.ac.uk/ukb/ukb/docs/brain_mri.pdf)、[SEPIA 示例](https://sepia-documentation.readthedocs.io/en/latest/tutorial/SEPIA101/index.html)、[条纹估计与扣除方法](https://pmc.ncbi.nlm.nih.gov/articles/PMC4406048/)。
