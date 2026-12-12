# TorchMCFLIRT

单被试三阶段 BOLD 运动校正。输入四维 NIfTI 和可选三维参考，可输出校正影像、FSL input→reference 矩阵及 `.par`。默认以中间帧或指定参考配准。启用 `meanvol=True` 或 `-meanvol` 时，先将各帧对齐并求均值，再将原始各帧配准到这张均值 EPI。指定输出前缀后，`_mean_reg.nii.gz` 保存第二遍使用的三维参考，`.mat/MAT_*` 保存最终各帧变换（需 `-mats`）。

CUDA 采样复用 TorchFLIRT 的精确 float32 运算，将 MCFLIRT 的行范围、逐次坐标累加、三线性采样、边界降权和参考值读取合并为一个 Triton kernel；NCC 计数和归约、三阶段 Brent 求解及逐帧初值传递沿用已有实现。同一次调用复用各帧重心；完整 float32 数据满足 4 GiB 和空闲显存四分之一的缓存限额时，三个阶段共用已上传帧，否则逐帧上传。

六自由度搜索复用未改变角度的 CPU 旋转矩阵及固定 voxel size 的采样矩阵。CUDA 每次调用、每个参考分辨率保留一份工作区，用 graph 重放原 NCC 归约；motion-only 最终样条采样也重放原 PyTorch 运算。三线性最终采样沿用既有路径。全部缓存只在本次调用中使用；RMS 位移在请求输出时计算。

以上是默认路径。指定 `run(..., fast_cuda=True)` 或 CLI 的 `--fast-cuda` 时，使用 [GPU 融合搜索](./_fast_cuda.py)和[自有 CUDA 内核](./_motion_kernels.py)。8 mm 阶段保留帧间初始化，两个 4 mm 阶段按帧并行。最终三线性采样按批完成，最终样条仍走默认采样实现。快速路径显式指定 `.nii` 时，校正图和可选的 `_mean_reg` 参考图都以未压缩格式保存。

项目 [Conda 环境](../../../environment.yml)已包含 Triton 和 CUDA NVRTC。CPU 优先使用已有的 Numba 实现，默认 CUDA 采样在无法导入 Triton 时使用 PyTorch 张量路径。

详细参数、Python 与命令行示例、原实现和真实数据对照见 [功能说明](../../../docs/mcflirt/README.md)；[H200 单遍与双遍实测](../../../validation/linear_registration/README.md) · [历史 benchmark](../../../validation/mcflirt/README.md)。
