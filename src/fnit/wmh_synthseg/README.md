# WMH-SynthSeg

`FNIT_WMHSynthSeg` 读取单幅三维 T1w 或 FLAIR，返回解剖和白质高信号分割、软体积以及可选的病灶概率图。使用官方模型权重，推理不调用 FreeSurfer。完整参数、示例、原版命令和参考文献见[功能说明](../../../docs/wmh_synthseg/README.md)。

- `model.py` 实现与权重匹配的 3D U-Net。训练、梯度计算和容器钩子保留标准模块调用。
- `spatial.py` 完成 RAS 重排和 1 mm 重采样。
- `pipeline.py` 完成预处理、原图和镜像双向推理与输出。标签和概率图使用处理后网格及新的 float32 NIfTI 头。

默认 `crop=False` 保留完整视野。CUDA 全视野推理在末级解码器对完整空间做分组归一化，再分块卷积。分块不会裁剪影像。`crop=True` 使用单独的定位与裁剪流程。CPU 和裁剪推理沿用原有调度。调用成功或失败后都会恢复分块状态及精度设置。

2026-12-15 移除未分块的 CUDA 全视野推理。旧脚本可保留 `full_view_blocks=True` 或 `--full-view-blocks`。构造函数拒绝 `False`，命令行不再接受关闭分块的参数。[调度和钩子测试](../../../tests/wmh_synthseg/test_memory_lifetime.py)使用小型模型。

2026-12-14 在 H200 上用 FP32 卷积复测全视野分块实现，十人的硬标签均与原版逐体素相同。[逐人结果、耗时与显存记录](../../../validation/wmh_synthseg/README.md)对应当时的实测版本。
