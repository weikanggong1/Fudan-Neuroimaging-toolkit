# 功能像预处理辅助函数

[参数、命令行与原软件对照](../../../docs/feat/README.md) · [真实数据复测](../../../validation/feat/README.md)

```python
import nibabel as nib
from fnit.feat import motion_reference

bold_image = nib.load("bold.nii.gz")
reference_image, qc, motion_parameters = motion_reference(bold_image)
nib.save(reference_image, "reference.nii.gz")
```

`motion_reference.py` 负责选取帧与窗口内配准。`feat_scaling.py` 从未掩膜的 float32 CUDA 张量估计全局乘数。`temporal.py` 提供给定掩膜的强度标定和高通滤波。
