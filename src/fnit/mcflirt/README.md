# FNIT_mcflirt

输入四维 BOLD 和可选的同网格三维参考。默认以中间帧为参考，按 8/4/4 mm 三阶段估计逐帧刚体矩阵。启用 `meanvol=True` 或 `-meanvol` 后，用第一遍校正图的均值作为第二遍参考，直接重采样原始帧。

CUDA 默认使用 [PyTorch 调度](./_fast_cuda.py)和[融合内核](./_motion_kernels.py)。8 mm 阶段依次传递初值，两个 4 mm 阶段按帧并行。最终三线性重采样按批执行，最终样条由独立的 PyTorch 采样器处理。CPU 保留 Numba 采样和有序归约。CUDA 运行需要 [Conda 环境](../../../environment.yml)中的 NVRTC，长序列按 4 GiB 与空闲显存四分之一中的较小预算分块上传，NCC 工作区单独按 4 GiB 分块。跨块保留全局帧号、重心、矩阵与初值传递。主机内存仍需容纳完整序列。

输出路径指定 `.nii` 时保存未压缩影像，指定前缀或 `.nii.gz` 时保存压缩影像。双遍模式的 `_mean_reg` 参考图沿用校正图扩展名。`-mats` 保存 `.mat/MAT_*`，`-plots` 保存六列运动参数 `.par`。

[功能说明、调用示例和 H200 对照](../../../docs/mcflirt/README.md) · [验证记录](../../../validation/linear_registration/README.md)
