# 运动校正参考和 FEAT 强度标定

[返回功能表](../API_REFERENCE.md) · [真实数据复测](../../validation/feat/README.md)

## 1. 功能

没有单独的参考图时，`motion_reference` 从 BOLD 序列提取 20 卷，选出最接近典型强度分布的一卷，刚体配准后求均值。给定已校正且未掩膜的序列，`feat_scaling` 用严格时间掩膜估计所有时间点共享的乘数。两步互相独立，适合没有额外参考图的多中心采集。运行时只使用 PyTorch、NumPy、nibabel 和 FNIT 内部实现。没有模型权重。

```mermaid
flowchart LR
 A["原始 BOLD"] --> B["选择稳定卷"]
 B --> C["20 卷刚体校正与样条重采样"]
 C --> D["三维参考"]
 E["运动和畸变校正后的 BOLD"] --> F["时间均值与 BET 掩膜"]
 F --> G["全图第 2 和第 98 百分位数"]
 G --> H["全时程通过阈值的体素"]
 H --> I["计算全局中位数和缩放乘数"]
```

## 2. Python 调用与参数

```python
from pathlib import Path
import nibabel as nib
import numpy as np
import torch
from fnit.feat import motion_reference, feat_scaling

# 参考图和强度标定使用不同阶段的输入。保留原始 BOLD 的全部时间点。
device = torch.device("cuda:0")
torch.backends.cuda.matmul.allow_tf32 = True
raw_bold = nib.load("bold.nii.gz")
reference, reference_info, motion = motion_reference(raw_bold, device=device)
nib.save(reference, "reference.nii.gz")
np.savetxt("motion.par", motion)

# 这里读入已经配准回参考网格的原始强度，尚未应用分析掩膜。
aligned_bold = nib.load("realigned.nii.gz")
bold_signal = torch.as_tensor(np.ascontiguousarray(aligned_bold.dataobj, dtype=np.float32), device=device)
statistics, brain_mask, strict_mask = feat_scaling(bold_signal, aligned_bold.affine)
scaled_signal = bold_signal * statistics["multiplier"]
print(reference_info["reference_anchor_1based"], statistics["median"])
```

| 参数 | 含义和约束 |
|---|---|
| `image` | nibabel NIfTI 对象，按 X、Y、Z、时间排列。至少 20 个时间点，三维全脑，空间单位 mm。默认取 11 到 30 卷，只有 20 到 29 卷时取最后 20 卷。|
| `device` | 计算设备，默认 `cuda:0`。示例在同一卡上创建并计算所有张量。|
| `data` | 有限的四维 float32 CUDA 张量。传入未屏蔽的 4D 图像。时间维至少为 2，适用全脑覆盖。|
| `affine` | 4×4 有限、可逆的体素到世界空间矩阵，提供体素尺寸和左右方向。|

参考函数返回三维 float32 NIfTI、记录窗口和锚点的字典、形状为 20×6 的运动数组。列依次为三轴旋转（弧度）和三轴平移（mm）。窗口及锚点编号从 1 开始。最大帧间位移采用 50 mm 头半径。参考图与输入的空间仿射一致。

标定函数返回统计字典、三维布尔脑掩膜、三维布尔严格掩膜。时间均值上使用 0.3 的脑提取比例。先把脑掩膜外的信号按零计入全图分位数。阈值为 P02 + 0.1 × (P98 − P02)。严格掩膜保留最小信号为正且达到阈值的体素。对入选的所有体素和时间点取排序后从零开始第 ⌊N/2⌋ 项，得到 `median`。乘数为 `10000 / median`。统计字典保留 p02、p98、threshold、median、multiplier、掩膜体素数、卷数和表面拟合记录。下游可以单独应用 T1 约束的分析掩膜。

## 3. 命令行

```bash
python -m fnit.feat reference --input bold.nii.gz --out reference_run --device cuda:0
python -m fnit.feat scale --input realigned.nii.gz --out scaling_run --device cuda:0
```

第一个参数选择步骤。`--input` 为对应 NIfTI 文件，`--out` 为新目录，`--device` 选择 CUDA 设备。参考步骤写入 reference.nii.gz、motion.par 和 qc.json。标定步骤写入 bet_mask.nii.gz、strict.nii.gz、scaled.nii.gz 和 qc.json。空掩膜、无效数据或输出目录已存在时退出并返回错误。缩放图保留输入空间与时间轴。

## 4. 对应原软件

以下命令只用于验证。锚点取窗口内从零开始的编号。代码见 [reference.py](../../validation/feat/reference.py)，其中按同一规则独立计算锚点。

```bash
first_volume=10
frame_count=20
anchor=$(python -c 'import json; q=json.load(open("reference_run/qc.json")); print(q["reference_anchor_1based"]-q["reference_volumes_1based"][0])')
fslroi bold.nii.gz window "$first_volume" "$frame_count"
mcflirt -in window -refvol "$anchor" -out aligned -plots -spline_final
fslmaths aligned -Tmean reference -odt float
fslmaths realigned -Tmean mean_func -odt float
bet2 mean_func bet -f 0.3 -n -m
fslmaths realigned -mas bet_mask masked -odt float
read -r lower upper <<< "$(fslstats masked -p 2 -p 98)"
threshold=$(awk -v lo="$lower" -v hi="$upper" 'BEGIN{print lo+0.1*(hi-lo)}')
fslmaths masked -thr "$threshold" -Tmin -bin strict -odt char
median=$(fslstats realigned -k strict -p 50)
fslmaths realigned -mul "$(awk -v med="$median" 'BEGIN{print 10000/med}')" scaled -odt float
```

## 5. 精度与时间

[标准 10 例表格、计时区间与脑图生成方法](../../validation/feat/README.md)。测试覆盖参考图和标定，不能推断静息态连接矩阵的精度。

## 6. 版本记录

旧版 `grand_mean_scale` 需要调用者提供已有掩膜。当前版本补充参考窗口和掩膜估计，两者可分别调用。原接口保持兼容。

## 7. 参考

- [FSL FEAT 手册](https://fsl.fmrib.ox.ac.uk/fsl/docs/task_fmri/feat/user_guide.html) 和 [FEAT 源码](https://git.fmrib.ox.ac.uk/fsl/feat5)。
- [MCFLIRT 源码](https://git.fmrib.ox.ac.uk/fsl/mcflirt) 和 [BET 源码](https://git.fmrib.ox.ac.uk/fsl/bet2)。
- Jenkinson M 等，NeuroImage 2002，17:825–841，[刚体配准与运动校正](https://doi.org/10.1006/nimg.2002.1132)。
- Smith SM，Human Brain Mapping 2002，17:143–155，[脑提取](https://doi.org/10.1002/hbm.10062)。

### 统一入口

```python
from fnit import FNIT_bold_reference, FNIT_feat_scaling

# raw_bold 和 bold_signal 的构造见上文
reference_image, reference_info, motion_trace = FNIT_bold_reference(raw_bold)
statistics, bet_mask, strict_mask = FNIT_feat_scaling(bold_signal, aligned_bold.affine)
```

```bash
FNIT_bold_reference --input bold.nii.gz --out reference_result
FNIT_feat_scaling --input realigned.nii.gz --out scale_result
```
