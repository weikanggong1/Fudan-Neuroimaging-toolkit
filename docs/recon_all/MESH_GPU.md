# T1w 网格模型、模板及早期实验

[当前重建入口与资源安装](README.md#resources) · [261 项文件及各阶段说明](MESH_EXTENDED.md) · [默认入口实测](../../validation/standard/expanded/mesh_default/README.md)

FNIT 使用 PyTorch 实现体积网络和表面网络的推理。两侧共用一套 ico7 三角网格连接关系，每侧 163,842 个顶点、327,680 个三角面。固定资源确定模型参数与初始几何。每人的白质面和软脑膜面由个体 T1w 生成，跨被试比较应考虑球面配准和掩膜，不能仅按顶点编号判断脑区对应。

## 外置资源和使用条件

按原作者发布的用途使用模型。两套网络限非商业学术研究。权重和模板不随 FNIT 分发。安装程序按[固定版本、字节数和 SHA-256](../../src/fnit/recon_all/mesh_assets.py)核验下列文件。

| 文件 | 用途 | 原始来源 |
| --- | --- | --- |
| `transunet3d.safetensors` | 体积标签预测、初始定位和 DK 分区种子 | [ScaleSurfer v8](https://huggingface.co/rphammonds/scalesurfer-v8/tree/5764b690df77604c76db0565eb371b1926cc81b6) |
| `meshnet.safetensors` | 预测白质面和软脑膜面的形变 | [ScaleSurfer surface](https://huggingface.co/rphammonds/scalesurfer-surface/tree/9a7e38505d4621a88ac931beddb033e30ba173de) |
| `fsaverage_ico.npz` | 规则二十面体球面网格和连接关系 | [原作者模板](https://github.com/voytekresearch/scalesurfer/tree/b102700ed680c2b051e9627b10b33bab5a3a663d/scalesurfer/surface/templates) |
| `fsaverage_label_centroids.npz` | 标签质心，用于初始位置拟合 | [原作者模板](https://github.com/voytekresearch/scalesurfer/tree/b102700ed680c2b051e9627b10b33bab5a3a663d/scalesurfer/surface/templates) |

这四项放入 `assets_dir`。另需在 `weights_dir` 准备 112 项分割、解剖预处理、图谱和变换资源。详细步骤和离线校验见[统一安装说明](README.md#resources)。

### 白质分区的低信号修正

此前 [GPU 白质投射](../../src/fnit/recon_all/mesh_wm_labels_gpu.py)只处理白质标签 2 和 41，会把 77 等原标签直接带入 `wmparc`。v17 起与 [FNIT 的独立白质分区实现](../../src/fnit/recon_all/surf2volseg_wm_python.py)一致。77 按 tkReg RAS 的 x 坐标分侧，x ≤ 0 属左侧，78、79 分属左、右侧。在距白质面 5 mm 内查找满足法向条件的同侧标注顶点。无合适顶点时用 5001 或 5002，87 至 89 直接归为所在侧的未知区。此修正只改变 `wmparc`，低信号评价仍以 `aseg` 的 77 为准。详见[三例实测](MESH_EXTENDED.md)。

## 早期实验存档

2026-12-12 的 v6 试验只覆盖 138 项中的 61 项，没有完成球面配准，已从重建入口移除。下表及脑图仅对应当时的两次实验。程序与调用方式见[历史记录](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/blob/a1e66d96f56bfe487965e641d14c519974f30aba/docs/recon_all/MESH_GPU.md)。现有单人和批量调用都会生成 261 项科研文件。

使用 [OpenNeuro ds000114](https://openneuro.org/datasets/ds000114/versions/1.0.2) 中 sub-06 和 sub-07 的 ses-test 三维 T1w。两例同时用于开发和比较，外部模型是否见过相同样本未知。这些结果不能验证其他人群上的表现。完整指标、输入哈希和分步计时见[汇总 JSON](../../validation/recon_all/optimizations/20261212_h200_mesh/summary.json)。[06 全量报告](../../validation/recon_all/optimizations/20261212_h200_mesh/06-mesh.json)和[07 全量报告](../../validation/recon_all/optimizations/20261212_h200_mesh/07-mesh.json)均列出了所有缺失项。

### 整例用时及显存

单张共享 H200，PyTorch 2.10.0a0+b558c986e8.nv25.11、CUDA 13.0、Triton 3.6.0、Python 3.12、NiBabel 5.4.2、safetensors 0.6.2。使用节点现有环境及项目独立依赖目录，本次未在主页锁定的 PyTorch 2.5.1 环境复测。每例启动一个新进程，用当时的单例命令测量含导入、校验、读写、计算和退出的时间。磁盘编译缓存已存在，下载和离线对照单独执行。

| 指标 | sub-06 | sub-07 |
| --- | ---: | ---: |
| FreeSurfer 8.2.0 完整历史记录，秒 | 5735.36 | 6138.30 |
| FNIT 实验入口 CLI，秒 | 21.290 | 22.054 |
| FNIT 函数内计时，秒 | 18.740 | 19.564 |
| 标准文件 | 61/138 | 61/138 |
| PyTorch 分配 / 保留峰值，GB | 15.30 / 18.15 | 15.30 / 18.15 |

显存按十进制 GB 计，统计当前进程的 PyTorch 分配器，不含全部 CUDA 上下文。参考实现和实验入口的输出范围及硬件条件不同，不能据此计算完整重建加速倍数。没有同机 FreeSurfer 单步计时，以下分步对照使用已验证的 FNIT 算子。

| 内部阶段，秒 | sub-06 | sub-07 |
| --- | ---: | ---: |
| 预检与校验 | 0.504 | 0.429 |
| 导入和构像 | 2.945 | 3.087 |
| SynthSeg | 3.343 | 3.364 |
| 胼胝体及写盘 | 1.316 | 1.201 |
| 三维分区网络 | 0.916 | 0.872 |
| 双侧变形、精修和相交处理 | 3.448 | 3.728 |
| 左 / 右标注与表面写盘 | 0.315 / 0.307 | 0.309 / 0.294 |
| 左 / 右形态测量 | 0.440 / 1.290 | 1.286 / 1.275 |
| 左 / 右平滑、膨胀与曲率 | 1.081 / 1.128 | 0.928 / 1.152 |
| 皮层带及标签融合 | 1.316 | 1.266 |
| 白质分区 | 0.368 | 0.355 |

### 从原始 T1w 到 FreeSurfer 配对结果

两例构像与参考的几何及体素完全一致。对相同网格上两端非零标签的并集取逐类 Dice 算术平均，仅一端存在的标签记为零。不做二次插值或按体积加权。[06 逐区结果](../../validation/recon_all/optimizations/20261212_h200_mesh/06.json)和[07 逐区结果](../../validation/recon_all/optimizations/20261212_h200_mesh/07.json)还给出了单区体素数、标签交集和区域厚度偏差。

| 指标 | sub-06 | sub-07 |
| --- | ---: | ---: |
| SynthSeg 宏 Dice，32 类 | 0.9999998 | 1.0000000 |
| aseg.presurf 宏 Dice，37 类 | 0.9961 | 0.9980 |
| aseg 宏 Dice，37 / 38 类 | 0.9904 | 0.9665 |
| aparc+aseg 宏 Dice，103 / 104 类 | 0.8877 | 0.8912 |
| wmparc 宏 Dice，171 类 | 0.8640 | 0.8831 |
| ribbon 宏 Dice，4 类 | 0.9413 | 0.9443 |
| DK 厚度 MAE，68/68 区，mm | 0.1399 | 0.1124 |
| 厚度平均有符号偏差，FNIT 减参考，mm | +0.1089 | −0.0020 |
| 单区最大绝对厚度差，mm | 0.454 | 0.385 |
| 区域面积平均绝对百分比误差 | 7.29% | 7.48% |

两例 SynthSeg 标签分别差 2 和 0 个体素。GPU 以双精度对软概率求和，颅内容积分别为 1,629,902.75 和 1,385,184.235 mm³，参考为 1,629,142.8 和 1,384,672.1 mm³。分区、白质和部分区域的厚度仍有明显差异。较早的[完整 FNIT 流程](../../validation/recon_all/optimizations/20261016_accelerator-a-1_cbaffa_two_case/README.md)在相同两例上的厚度 MAE 为 0.0182 和 0.0326 mm。当前快速流程的精度低于该记录。

| 双向表面距离，均值 / 第 95 百分位 / 最大值，mm | sub-06 | sub-07 |
| --- | --- | --- |
| 左白质面 | 0.195 / 0.577 / 5.398 | 0.198 / 0.556 / 6.512 |
| 右白质面 | 0.221 / 0.656 / 7.884 | 0.196 / 0.580 / 6.287 |
| 左软脑膜面 | 0.230 / 0.740 / 4.043 | 0.229 / 0.745 / 5.597 |
| 右软脑膜面 | 0.241 / 0.833 / 4.896 | 0.219 / 0.710 / 5.044 |

离线评估以每个顶点到另一网格最近三角面的距离为样本，合并两个方向。八个候选表面的欧拉示性数均为 2，自相交及同侧白质面与软脑膜面间的严格相交均为 0。该检查不计共面及相切。合并左右皮层带前两侧仍重叠 99 和 103 个体素，按既有规则优先左侧。平均表面距离小于 0.25 mm，但局部距离可接近 8 mm。

固定相同中间输入，分别用原有 FNIT CPU 函数复算三张 ribbon、aseg.presurf、aseg、aparc+aseg、wmparc，每例 7 张图的标签逐体素一致。调用原有 FNIT GPU 文件接口复算，四个半球共 655,368 个顶点厚度完全一致，DK 表格各数值列也一致。其他浮点图存在舍入差异。见[06 算子核对](../../validation/recon_all/optimizations/20261212_h200_mesh/06-stages.json)及[07 算子核对](../../validation/recon_all/optimizations/20261212_h200_mesh/07-stages.json)。固定中间量的核对不包含模型预测误差。

### 脑图

每张图的上、中两行分别为 FreeSurfer 和 FNIT，青色为白质面，橙色为软脑膜面。最后一行的红色标出 aparc+aseg 标签不一致的体素。

![sub-06 三视图和标签差异](../../validation/recon_all/optimizations/20261212_h200_mesh/06.png)
![sub-07 三视图和标签差异](../../validation/recon_all/optimizations/20261212_h200_mesh/07.png)

## 早期更新与基准记录

下表列出 2026-12-12 在同两例上的开发迭代。版本号仅用于这次试验。各列按 sub-06 / sub-07 排列。

| 版本和变更 | 文件数 | CLI 秒 | 68 区厚度 MAE，mm |
| --- | ---: | --- | --- |
| v1 初始体积分区和网格变形 | 26 | 13.458 / 14.755 | 0.1661 / 0.1451 |
| v2 皮层内多点投票和体素化 | 30 | 15.228 / 14.060 | 0.1400 / 0.1124 |
| v3 SynthSeg、膨胀和曲率 | 60 | 20.563 / 20.379 | 0.1399 / 0.1124 |
| v4 胼胝体及白质标签更新 | 61 | 22.022 / 21.570 | 0.1400 / 0.1124 |
| v5 最近点和方向约束 | 61 | 21.514 / 21.183 | 0.1399 / 0.1124 |
| v6 固定法向量归约次序 | 61 | 21.290 / 22.054 | 0.1399 / 0.1124 |

在 sub-06 上重新启动进程并指定空 Triton 缓存，v5 两次 aparc+aseg 相差 31 个体素，右软脑膜面顶点坐标的最大分量差为 0.348 mm。v6 将浮点原子累加改为按固定相邻面次序求和，复跑用时 24.856 秒。核对 mri 顶层全部 10 张体积图和两侧 white、pial 顶点坐标，差异均为 0。这里只验证了一个被试在同一环境下的两次执行。

另修复既有 [Triton 编译器选择](TRITON_RUNTIME.md)对 3.6 私有接口的依赖，保留 3.1 的校验逻辑。当前网格路线直接调用 [Triton 去噪](ANTS_DENOISE_CUDA.md)。

## 参考文献、源码和许可

- Fischl B. FreeSurfer. *NeuroImage*, 2012. [论文](https://doi.org/10.1016/j.neuroimage.2012.01.021)，[固定版本 recon-all](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/scripts/recon-all)。
- Fischl B, Dale AM. Measuring the thickness of the human cerebral cortex from magnetic resonance images. *PNAS*, 2000. [论文](https://doi.org/10.1073/pnas.200033797)。
- Desikan RS 等. An automated labeling system for subdividing the human cerebral cortex on MRI scans into gyral based regions of interest. *NeuroImage*, 2006. [论文](https://doi.org/10.1016/j.neuroimage.2006.01.021)。
- Billot B 等. SynthSeg. *Medical Image Analysis*, 2023. [论文](https://doi.org/10.1016/j.media.2023.102789)，[原作者源码](https://github.com/BBillot/SynthSeg)。
- Hammonds 等，Voytek Lab 的 [ScaleSurfer 架构与模板](https://github.com/voytekresearch/scalesurfer/tree/b102700ed680c2b051e9627b10b33bab5a3a663d)，[体积模型](https://huggingface.co/rphammonds/scalesurfer-v8)和[表面模型](https://huggingface.co/rphammonds/scalesurfer-surface)。模型和模板的使用条款与代码许可不同，见[第三方说明](../../THIRD_PARTY_NOTICES.md)。
- 公开数据来自 [OpenNeuro ds000114](https://openneuro.org/datasets/ds000114/versions/1.0.2)，见[数据说明和 CC0 许可](https://raw.githubusercontent.com/OpenNeuroDatasets/ds000114/1.0.2/dataset_description.json)。[FNIT 重建入口](../../src/fnit/recon_all/mesh_recon_gpu.py)，[离线评估](../../tools/evaluate_recon_gpu.py)。
