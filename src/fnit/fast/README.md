# TorchFAST 源码目录

对脑提取后的单帧 T1w 估计 CSF、GM、WM 部分体积和乘性偏置场。输入可为路径或 nibabel 影像，八幅输出保留输入网格；不需要权重，不调用 FSL。CPU 使用 PyTorch，CUDA 顺序扫描使用项目 Conda 环境中的 Triton。

```python
from fnit.fast import TorchFAST

fast = TorchFAST(
    device="cuda:0",  # 计算设备
    threads=1,  # CPU 线程数
    execution="auto",  # 在 CUDA 和 Triton 上用紧凑顺序计算
)
result = fast(
    image="T1_brain.nii.gz",  # 脑提取后的 T1w
    mask=None,  # 省略时以正输入体素为脑区；显式 mask 需同网格
)
result.pve_gm.save(path="T1_brain_pve_1.nii.gz")  # GM 部分体积
result.bias_field.save(path="T1_brain_bias.nii.gz")  # 乘性偏置场
result.restored.save(path="T1_brain_restore.nii.gz")  # input / bias_field
```

对应单被试命令：

```bash
fnit fast -i T1_brain.nii.gz -o results/T1_brain --execution auto --device cuda:0 -b -B
fast -t 1 -n 3 -b -B -o results/T1_brain T1_brain.nii.gz
```

第一条调用本包；第二条是原 FSL 的对应命令。输入是脑图，输出前缀为 results/T1_brain；-b/-B 保存偏置场及校正图，同时生成三张 PVE 和分类图。独立影像接口默认 auto。CPU 或没有 Triton 时采用 tensor。指定 fsl 可使用旧版顺序参考实现。

| 文件 | 分工 |
|---|---|
| `pipeline.py` | nibabel 输入检查、内部 X 翻转、输出影像与网格 |
| `algorithm.py` | 三组织 HMRF-EM、bias、混合类型和 PVE |
| `_fsl_scan.py` | glibc 连续随机流、18 邻域原顺序波前、单次 ICM、逐项卷积 |
| `_ordered_cuda.py` | 脑区紧凑索引、顺序 HMRF 后验和偏置校正 |
| `_cuda_random.py` | 按块生成同一 glibc 序列 |
| `_cuda_icm.py` | 固定后继值，按原顺序依赖更新混合标签 |
| `_cuda_pve.py` | 部分体积似然积分和组织比例选择 |

[10 人 H200 对照](../../../validation/fast_invwarp_20261213/README.md)中，混合标签 Dice 为 0.999959，最大 PVE 分类 Dice 为 0.999989。偏置场和校正图 MAE 略高于旧版。输出回传使用 PyTorch 可复用的锁页内存。

全部参数、输出合同、当前模板空间图、原命令及文献见[专属说明](../../../docs/fast/README.md)。已有上游参考和改写受 [FSL 6.0 非商业许可](../../../licenses/FSL-6.0.txt)约束。
