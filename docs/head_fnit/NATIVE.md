# FNIT_Head_fnit 使用的子函数参数

HEAD 复用公开的 FNIT 函数。下列选项显式开启，原有调用保留默认行为。输出的文件名、数组顺序和原空间几何沿用各自接口。环境、输入和完整流程耗时见[主说明](README.md)。

| 接口 | 新参数与行为 |
|---|---|
| [TOPUP](../../src/fnit/topup/README.md) | `prepare_ukb_topup` 和 `run_ukb_topup` 的 `keep_odd_slices=False` 沿用偶数层网格。开启时保留未裁剪的反向 b0 对。存在奇数维度时，拟合使用九个不降采样的级别。 |
| [扩散流程](../../src/fnit/dmri_pipeline/README.md) | `topup_keep_odd_slices=False` 将上述选择传给 TOPUP。用于原始 DWI、掩膜与场均须保留相同层数的情况。 |
| [EDDY](../../src/fnit/eddy/README.md) | `second_level="linear"` 用线性二级模型，`none` 关闭。`outlier_jacobian="discrete"` 保留离散差分，`mirror_cubic` 用镜像边界的三次样条。`restore_retracted=False` 控制是否恢复撤销异常判定的原始信号。`fov_replacement=False` 控制替换是否使用共同视野。准备和执行函数的 `cuda_b0_mean=False` 控制 b0 均值是否在 CUDA 上计算。 |
| [AMICO NODDI](../../src/fnit/amico_noddi/README.md) | `AMICONODDIConfig(cuda_signal=False)` 可选择在 CUDA 上进行有效体素 b0 归一化、负信号截断和主方向计算。输入为同序梯度、校正后多壳数据和掩膜，输出模型参数与方向图。 |
| [BEDPOSTX](../../src/fnit/bedpostx/README.md) | `cuda_summary=False` 控制对后验样本求均值和计算方向张量主轴的位置。开启需 CUDA。主轴具有正负号对称性。 |
| [皮层网格](../../src/fnit/recon_all/README.md) | `run_mesh_recon` 的 `local_mesh_repair=False` 默认关闭。启用后仅在已有配对修复仍有相交时，检查局部三角形及邻域，无法消除则停止。`pial_refinement=None` 默认不追加细化。HEAD 在存在同网格 FLAIR 时将其构造的回调放在最终形态统计之前。 |

## 调用

```python
from fnit import FNIT_dMRIPipeline, FNIT_bedpostx
from fnit.eddy import EDDYConfig
from fnit.amico_noddi import AMICONODDIConfig

device = "cuda:0"
diffusion = FNIT_dMRIPipeline(device=device, topup_keep_odd_slices=True)  # 保留完整采集层
eddy_config = EDDYConfig(
    niter=8, fwhm_mm=(10., 8., 4., 2., 0., 0., 0., 0.),  # 每轮平滑宽度
    second_level="linear", restore_retracted=True, fov_replacement=True,
    outlier_jacobian="mirror_cubic", output_fov="fsl_cpu",  # 单壳对照设置
)
noddi_config = AMICONODDIConfig(cuda_signal=True)  # 多壳分支
posterior = FNIT_bedpostx(device=device, cuda_summary=True)  # 后验样本汇总
```

这些参数用于 Python 接口和内部计算。联合运行见[完整命令行](README.md#命令行)，原软件侧相应阶段为 TOPUP、EDDY、AMICO、BEDPOSTX 及 recon-all。分步原命令、输入结构、输出和论文见各接口链接，单独的 GPU 均值操作和局部网格重试没有对应原软件命令。

## 修复与验证

- 原流程直接裁剪奇数层可能使场与原始扩散网格错位。两次真实访视分别保留 69、65 层，准备后的 b0 对同冻结输入逐体素一致，耗时 6.59 和 1.07 秒。关闭后为 68、64 层，相应裁剪区域一致。
- 逐例检查单个真实 DWI 体积的两种 Jacobian 变换，针对原始默认实现及已验证的独立样条实现，四项输出最大绝对差均为零。单次计算约 0.010 至 0.011 秒。完整 EDDY 还包含异常检测及迭代优化。
- 一例多壳数据的 200,777 个脑内体素重新计算主方向，计入正负号对称后与冻结结果最大差为零，方向计算 0.109 秒。未单独测出 BEDPOSTX 后验汇总相对原软件的耗时。
- 在一次真实配对网格残留相交的输入上，局部修复触及 502 个顶点，四类剩余问题计数均为零。重放用时 1.146 秒，与已验证白质面坐标最大差为 0 mm。10 例标准 T1 中该路径未触发，不用于估算新分支加速。
- 当前版本为可选接口整合，早期的固定流程验证和两次完整访视对照见[基准记录](README.md#验证)。这些检查分别验证了格式、已知输入数值和保留旧默认值的兼容性。

