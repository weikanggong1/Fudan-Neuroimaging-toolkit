# TorchBEDPOSTX 源码目录

[全脑验证与复测入口](../../../validation/bedpostx/whole_brain/README.md)包含完整前景、三纤维默认模型、方向误差和参考异常值分析。

`TorchBEDPOSTX` 是单被试 Python API，读取 FSL 风格的 DWI、脑掩膜、b-value 和 b-vector，写出概率纤维追踪所需的方向与纤维分数后验样本。CUDA 路径使用 float32，允许 TF32。较长的链用 CUDA 图重复执行单跳采样，不依赖 Inductor 编译。运行时不调用 FSL。

```python
from fnit.bedpostx import TorchBEDPOSTX

result = TorchBEDPOSTX(
    device="cuda:0",  # 运行设备：第一张可见 CUDA GPU
    nfibres=3,  # 模型：每个体素最多三条纤维
    model=2,  # 模型：多壳层 Gamma 扩散率
    burnin=1000,  # MCMC：burn-in 跳数
    njumps=1250,  # MCMC：正式采样跳数
    sample_every=25,  # MCMC：保存间隔
    ard_weight=1.0,  # 先验：次要纤维 ARD 权重
    chunk_size=4096,  # 资源：每批体素数
    seed=8665904,  # 随机性：固定随机种子
    threads=1,  # CPU 线程数
)(
    subject_dir="/absolute/path/subject",  # 输入：单被试目录
    output_dir="/absolute/path/subject.bedpostX",  # 输出：后验目录
    overwrite=False,  # 写盘策略：不覆盖已有文件
)
```

命令行为 `fnit bedpostx --subject-dir SUBJECT --output-dir SUBJECT.bedpostX --device cuda:0`，独立入口 `fnit-bedpostx` 参数相同。输入文件、全部参数、输出结构、FSL 对应命令和真实数据验证见 [TorchBEDPOSTX 完整说明](../../../docs/bedpostx/README.md)。[H200 配对复测](../../../validation/bedpostx/optimizations/20261213_h200/README.md)覆盖十人的 512 体素裁剪、两种采样长度及另一个双壳单例，未评估全脑耗时。

## HEAD 接口

[可选参数、适用条件、调用及同输入验证](../../../docs/head_fnit/NATIVE.md) · [多模态处理与实际用时](../../../docs/head_fnit/README.md)
