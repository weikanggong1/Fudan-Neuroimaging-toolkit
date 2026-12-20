# TOPUP 与 EDDY 的体素轴一致性

## 影响范围

供 AP 和 PA 的 NIfTI 位于同一网格、使用反向相位编码的扩散序列。这里用影像仿射矩阵左上 3×3 部分的行列式区分两种存储顺序。判断针对 NIfTI 的第一个体素轴，即数组第 0 维，不能只看文件名里的 AP、PA 或左右标签。

此前，正行列式影像的 TOPUP 场系数已经按 FSL 体素顺序存储，EDDY 却把展开的场直接用于原始数组。若场沿第一轴不对称，校正位移就会落到错误位置。修复后，EDDY 把 DWI 和脑掩膜一起翻到 FSL 体素顺序，再施加场和运动。写出时恢复校正图原有的数组顺序和仿射。使用这条路径时，`data.eddy_qc.json` 中包含 `canonical_x_flip=true`。

| 输入或输出 | 正行列式且使用 TOPUP 时的处理 |
|---|---|
| NIfTI DWI 及脑掩膜 | 同时反转第一轴，第四维帧序不变 |
| 从 BIDS 或 AP/PA JSON 生成的相位编码参数 | 将两端的 `i` 和 `i-` 对换一次，保留 `j` 和 `j-` 及读出时间 |
| 直接传入的 FSL `datain` 和 `acqp` | 沿用与场系数配套的参数文件 |
| TOPUP 场系数、运动参数、EDDY 运动和涡流参数 | 始终在 FSL 体素坐标下解释 |
| FSL/BIDS 格式的 bvec | 保持已有方向约定，只施加运动校正所需的旋转 |
| 校正后 4D DWI | 恢复原始数组顺序并沿用输入仿射 |
| 离群切片编号 | 第一轴重排不改变第三轴的层号 |

负行列式的计算方式保持不变。无 TOPUP 时仍按原来的流程处理。本次修复不负责推断扫描仪坐标、纠正错误的 qform/sform，或为不同网格的 AP、PA 做配准。

## CPU 接口回归

在仓库根目录运行下列测试。

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest -q tests/eddy/test_topup_storage.py \
  tests/dmri_pipeline/test_dmri_pipeline.py::test_bids_pair_converts_pe_axes_once_without_changing_bvecs
```

八项测试覆盖非对称场、非零初始运动、非对称掩膜、各向异性体素和 BIDS 相位编码正负号。i、j 相位方向的两种存储方式在同一网格中得到逐元素一致的校正图、运动参数、旋转梯度、两种 RMS 和三种离群矩阵。测试使用小型坐标样例、固定种子和一轮拟合，未启用壳间配准。这些测试验证接口及坐标关系，速度和精度需由真实影像另测。

## 真实数据验证方案

1. 分别从标准扩散组和 ON-Harmony 选择有反向相位编码的一次完整访视。记录原图、仿射、梯度文件、采集参数、脑掩膜、软件版本和权重校验值。每个版本都使用独立的输出目录。
2. 在新的工作目录生成物理等价副本。对 AP、PA 同时反转第一轴。设该轴长度为 `nx`，构造 4×4 单位矩阵 `F`，令 `F[0,0]=-1` 且 `F[0,3]=nx-1`。新仿射为 `A @ F`。若 qform、sform 已启用，分别做同样的右乘并保留各自的代码。原始影像及头信息保持不变。核对反转前后两端体素的世界坐标。
3. 保留符合 FSL/BIDS 约定的 bvec、bval 和帧序。在新副本的 JSON 中互换 `i` 与 `i-`，保留 `j` 与 `j-`。重新生成采集参数时，两个存储版本最终应得到相同的 FSL `acqparams.txt`。若直接使用已有的 TOPUP 场系数、运动与采集文件，请整套复用，不再改动方向。
4. 首先固定 TOPUP 系数、运动及索引，在两种存储顺序下运行相同的 EDDY 配置。直接传入的脑掩膜也应按第一轴反转并更新仿射。固定相同的 GP 种子、参考帧、八轮调度和输出视野。分别比较修复前、修复后的存储一致性。
5. 再从两套原始 AP/PA 独立运行完整管线，依次对照 b0 选择、TOPUP 场和运动、脑掩膜、旋转梯度、校正图、DTI 和 NODDI 指标。比较前将空间影像恢复到共同物理网格。场系数和参数表维持原约定。标准空间图已经在同一模板网格，不再按原始输入方向反转。
6. 报告校正图的相关系数、平均和最大绝对差、掩膜 Dice、非零扩散梯度的平均及 P95 角差、参数差和完整墙钟。固定掩膜内保留单边缺失体素。分别记录配对重排测试与独立原软件对照，单次重排不能评价跨扫描仪重复性。

## 约定与原始资料

[FSL 扩散 FAQ](https://fsl.fmrib.ox.ac.uk/fsl/docs/diffusion/faq.html) 解释 bvec 的放射学体素约定。[BIDS MRI 规范](https://bids-specification.readthedocs.io/en/v1.11.0/modality-specific-files/magnetic-resonance-imaging-data.html) 定义梯度和相位编码方向。[TOPUP 用户指南](https://fsl.fmrib.ox.ac.uk/fsl/docs/diffusion/topup/users_guide/index.html) 说明如何在 TOPUP 和 EDDY 间使用同一份采集参数。实际调用见 [TOPUP](../../../docs/topup/README.md)、[EDDY](../../../docs/eddy/README.md) 和[扩散管线](../../../docs/dmri_pipeline/README.md)。
