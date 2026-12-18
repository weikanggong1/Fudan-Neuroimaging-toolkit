# T1 脑掩膜、形变和 TOF 边界复核

## 从初始配准到血管候选

```mermaid
flowchart TD
    T[1 mm T1] --> A[迭代 BET 与 12 自由度仿射]
    A --> F[六级 FNIRT]
    F --> I[相对场逐点求逆]
    F --> M[一次采样至 1 mm MNI]
    I --> E[回投 Oxford 脑掩膜，阈值 0.5]
    E --> B[FAST 偏置校正]
    B --> R[TOF 到 T1 加权互信息]
    E --> R
    E --> S[填孔、膨胀 4 mm、腐蚀 3 mm]
    R --> C[TOF 空间采样]
    S --> C
    C --> V[原始响应阈值、连通分量、骨架]
    V --> M
```

初始配准改用[全头检查和裁剪重试](T1_AFFINE.md)。最终脑掩膜来自模板回投。两者用途不同。旧版采用 SynthStrip 初始化和通用固定点求逆，给定完全相同的参考逆场后，两例回投均无差异。仅固定参考正向场时，旧版分别差 3 和 8 个体素。新实现按仿射初始化，松弛系数 0.87，以每点最大绝对残差 0.0005 mm 或 40 轮停止，超出网格时延拓最近的位移值。两例固定正向场时，逆场在脑内与对照的最大误差均为 0 mm，硬掩膜也完全一致。

## 调用和输入输出

```python
from pathlib import Path
import nibabel as nib
import numpy as np
from fnit.head_fnit.engine.src.t1_inverse import invert_t1

anatomy_directory = Path("work/anat")
native_image = nib.load(anatomy_directory / "T1_iso.nii.gz")  # 1 mm 三维网格
relative_field = nib.load(anatomy_directory / "T1_to_MNI_warp.nii.gz")
linear_matrix = np.loadtxt(anatomy_directory / "T1_to_MNI_linear.mat")
extraction_mask = nib.load("resources/oxford_t1/MNI152_T1_1mm_brain_mask.nii.gz")
inverse_result = invert_t1(native_image, relative_field, linear_matrix,
                           extraction_mask, device="cuda:0")
inverse_result.save(anatomy_directory / "MNI_to_T1_warp.nii.gz")
print(inverse_result.qc)
```

- `native` 决定输出 T1 网格。`forward` 是定义在 MNI152 1 mm 网格、末轴长度为 3 的相对位移，按 FSL scaled mm 从模板取样到个体。`linear` 是个体到模板的 4 × 4 初始矩阵。`extract` 是同模板网格的 Oxford 脑掩膜。`device` 指定 PyTorch 设备，默认第一个可见 GPU。
- `image` 是个体网格上的反向相对位移，float32、毫米。`valid_fraction` 表示映回模板范围的个体网格比例。`qc` 另列模板脑在个体视野内的比例、两个方向的 P50、P95、P99、最大残差及到达迭代上限的点数。全网格未逐点收敛时保留标志，按覆盖率大于 95%、模板脑和个体网格回环 P99 分别小于 0.6 和 0.1 mm 验收。Jacobian 质控检查 Oxford 区域，标量均方差沿用标准脑掩膜。
- `mra.process` 读取 `source` 原始三维 TOF、`anat` 本访视解剖目录、`template` 标准 T1 路径、`work` 新输出目录和 `prefix` 访视前缀。默认 `support_rule="nearest"` 按原软件最近邻投影。可独立设为 `boundary`，额外纳入三线性采样达到 0.5 的脑掩膜边界点。保留模型响应阈值 0.1 和 10 体素下限，不在血管图上补线。模式写入 `mra/qc.json`。文件详见 [MRA 说明](MRA.md)。

```bash
# 在项目环境中运行，输入需经访视选择，使用完整的 FNIT 外部测量字典
engine=$(python -c 'from pathlib import Path; import fnit.head_fnit as h; print(Path(h.__file__).parent / "engine")')
python "$engine/src/anat.py" --session "$selected_visit" --stage t1 \
    --assets "$assets" --out "$work/anat"
# 独立的敏感性检查使用新目录。整条 pipeline 默认仍按 nearest 处理
python "$engine/src/mra.py" --source "$tof" --anat "$work/anat" \
    --template "$assets/MNI152_T1_1mm.nii.gz" --work "$work/edge_qc" \
    --prefix sub-example_ses-01 --support-rule boundary
```

```bash
# 独立对照所用的原软件步骤。HEAD 的逆场为数值求逆，标准十例另用 invwarp
bet T1_iso T1_bet -R -m
flirt -in T1_bet -ref "$brain" -dof 12 -cost corratio -omat linear.mat
fnirt --in=T1_iso --aff=linear.mat --config="$config" --ref="$template" \
    --refmask="$gd7" --interp=spline --fout=forward --cout=coeff
invwarp --ref=T1_iso --warp=coeff --out=inverse
applywarp --rel --ref=T1_iso --in="$extract" --warp=inverse --interp=trilinear --out=soft
fslmaths soft -thr 0.5 -bin T1_mask
```

## 两例精度和时间

比较两次访视相同输入，时间单位为秒。初始掩膜对照 BET，最终掩膜对照模板回投。形变差为 Oxford 模板脑内 1,959,699 个取样点的平均欧氏距离。MNI T1 相关在标准掩膜内两端共同支持域计算。

| 项目 | A 旧版 | A 新版 | B 旧版 | B 新版 |
|---|---:|---:|---:|---:|
| 初始掩膜 Dice | 0.923487 | 1 | 0.914535 | 1 |
| 最终掩膜 Dice | 0.997912 | 0.999694 | 0.998717 | 0.998314 |
| 最终掩膜差异体素 | 6,251 | 917 | 3,844 | 5,048 |
| 形变差均值，mm | 0.13555 | 0.02431 | 0.14029 | 0.13153 |
| 形变差 P95，mm | 0.45381 | 0.06823 | 0.40331 | 0.31930 |
| MNI T1 强度 r | 0.994898 | 0.999818 | 0.994663 | 0.998777 |
| Jacobian r | 0.996789 | 0.999879 | 0.993756 | 0.999017 |
| T1 输入至 FAST 结束 | 106.35 | 48.75 | 90.31 | 65.42 |
| 其中估场至重采样 | 36.24 | 29.68 | 46.73 | 32.04 |

原软件缺少单独 T1 墙钟日志。原 1 mm T1 到脑图写出的文件时间戳差约 2,909 / 3,840 秒，不能直接计算加速比。新流程中第一例网格准备耗时下降较多，含读写及共享负载影响。固定原软件输入及仿射时，两例最终形变差均值仍为 0.01967 / 0.11800 mm。B 的残差主要保留在非线性拟合阶段，最终掩膜重叠略降。尚无证据把残差归到方向或坐标单位错误。

### 仅 A 有 TOF

固定旧刚体时，分别使用两种掩膜均保留 0/26 个关键候选。固定对照刚体时，均保留 26/26。局部约 0.189 mm 的刚体差使最近邻取样跨越脑掩膜边界。只在这一例将分割、刚体、非线性场交叉替换，按六种替换顺序平均，旧版 MNI Dice 损失中三者分别占约 1.54%、73.66%、24.80%。对照图不进入 FNIT 生产计算。

| 方法 | 原空间 Dice | T1 Dice | MNI Dice | 最大连通分量 | 分支秒 |
|---|---:|---:|---:|---:|---:|
| 参照 | 1 | 1 | 1 | 85.43% | 217.26 |
| v13 | 0.993968 | 0.849562 | 0.819475 | 49.62% | 44.17 |
| 新版默认 | 0.995407 | 0.875201 | 0.866458 | 49.57% | 55.67 |
| 新版边界对照 | 0.995493 | 0.875201 | 0.866587 | 85.86% | 46.82 |

默认规则保留 21/26 个候选，最短路径只保留 2/3，仍然断开。边界对照保留 25/26 和 3/3，两个主要分量相连。候选数从默认的 342,603 增至 343,870。无人工血管标注，不能据连通率判断新增体素均为真实血管。分支计时合并原始、T1 和 MNI 路径，计入 I/O 和制图。单次计时不代表边界对照计算更快。

### 标准十例与版本记录

v13 的通用逆变换和本版 HEAD 专用逆变换复用了相同正向形变和初始仿射，对照已有 FSL 逆场。十例平均脑内位移差从 0.005515 降至 0.004260 mm，超过 0.1 mm 的点数均值从 1,161.8 降至 35.6，掩膜 Dice 从 0.999945 到 0.999945。GPU 反解均值 0.605 → 0.522 秒。原版 invwarp 存档均值 267.26 秒，含读取系数和写盘，与 GPU 内存计时范围不同。初始化另测十例，均通过，不具有同输入原软件初始化参照。通用 invwarp 的默认行为保留。

### 资料

[FNIRT 形变与坐标约定](https://fsl.fmrib.ox.ac.uk/fsl/docs/registration/fnirt/user_guide.html)、[FLIRT](https://fsl.fmrib.ox.ac.uk/fsl/docs/registration/flirt/index.html)、[Oxford BIP](https://git.fmrib.ox.ac.uk/fsl/bip)、[Smith，2002](https://doi.org/10.1002/hbm.10062) 和 [Alfaro-Almagro 等，2018](https://doi.org/10.1016/j.neuroimage.2017.10.034)。

