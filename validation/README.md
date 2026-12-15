# 验证索引

## 三模态标准基准（2026-12-13）

[运行说明](standard/README.md) · [速度与精度](standard/RESULTS.md) · [逐例耗时](standard/timings.csv) · [逐输出指标](standard/scores.csv)。同访视 T1w、DWI 和任务态 BOLD 共 10 人，23 项共 230 组配对。另有独立 1 例的 [TOPUP、缩减 EDDY 和 NODDI](standard/advanced_dwi.md)。[其他接口](standard/extensions.md)逐项说明额外数据和参考要求。

> 当前调用名称以[统一 Python API](../docs/API_REFERENCE.md)为准。子目录保留各次测量的结果与输入记录。已退役的对照程序和源码快照请在[归档版本](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/tree/75e0d53b9ad0e4a1e15932caef2f5850d7c61a48/validation)中按原路径查阅；2026-10-16 的接口统一和隐私整理没有重跑这些 MRI benchmark。脱敏副本的原始与发布文件身份见[整理记录](documentation/public_api_20261016/README.md)。

## 多模态 CPU 与最新 GPU 对照（2026-10-04）

本轮在 compute-a-10/compute-a-8 完成同 1/8 线程预算的官方功能与速度检查，并汇总与生产源码匹配的最新 H100 完整调用。输入、输出精度、完整进程及分步骤耗时、GPU allocation 和尚未达速度目标的配置见[本轮汇总](multimodal_cpu_20261004/README.md)。CPU 进程、GPU API 和共享负载观察分别记录；下方既有报告保留各自的测量源码和历史范围。

## fMRI CPU 官方对照与 GPU 回归（2026-10-04—06）

本轮完整功能、源码范围与同线程 CPU 时钟见[五项任务汇总](fmri_cpu_20261004/README.md)。MCFLIRT／BBR、PICA／AROMA／混杂回归、MS-HBM 和 MSM 的完整 GPU 旧新对照分别记录实际源码和共享负载。时间处理与采样参考的[13 项完整官方 helper 比较](../docs/fmri/CPU_HELPER_BENCHMARK_20261005.md)已完成；float32 STC 的 RMSE 约为 1.9×10⁻⁵，旧 int16 存储协议另列。volume 默认使用 robust BOLD reference，默认关闭 STC；最终合并源码的完整 volume 及尚待取回的 surface 聚合继续单列验收。下方既有 fMRI 表格保留各自历史测量范围。

本页只索引当前发布代码采用的证据。机器可读报告记录候选源码或调用链的 SHA-256、输入边界、参考软件版本、计时范围和限制。真实数据报告保留实际测量源码 hash。FLIRT 的最新证据见 [GPU 批量优化](flirt/gpu_batch.current.public.json)；[早期 12-DOF 源码范围核对](runtime_dependencies/flirt_profile_source_equivalence.public.json)仅覆盖旧串行分支。其他保留的继承链有 [SynthMorph registration linear 路径](runtime_dependencies/synthmorph_linear_source_equivalence.public.json)和 [FNIRT/SynthMorph/dMRI 报告的公共包入口](runtime_dependencies/package_entry_source_equivalence.public.json)。这些记录不能写成当前 hash 的完整多例重跑，也不能外推到未列出的配置。

此前 MCFLIRT 的源码来源、许可、元数据、文档与公开报告共 74 项已通过[源码分发包内容核对](mcflirt/source_distribution.public.json)。该记录只验证列出的文件在 sdist 中与工作树逐字节相同，不代表完整仓库 release 验收或运行时数值等价。

官方程序只用于生成参考结果。FNIT 候选运行不调用已安装的 FSL、FreeSurfer、SPM、MRtrix3、AFNI、DIPY 或工作流封装包。没有人工真值的比较衡量的是与参考实现的一致性，不代表生物学准确度。

## sMRI 与通用配准

| 功能 | 当前真实数据报告 | 输出一致性结论 | 时间、显存与示意图 |
|---|---|---|---|
| [SynthSeg+](../docs/synthseg_plus/README.md) | [公开 T1w 对照](synthseg_plus/README.md) | GPU 合并图逐体素一致率 0.9999758；CPU 仅 6 个体素不同，软体积最大差 0.293 mm³ | 官方与 FNIT 的 CPU/GPU 完整命令计时、GPU Python 调用计时、逐标签报告及切面图 |
| [segment_4_subregions](../docs/subregions/README.md) | [四结构完整复测](subregions/segment_4_subregions/stability_fix/README.md) | 原始 T1 / 官方同阶段输入分别报告逐核 Dice、硬/软体积与六层脑图 | 丘脑加权 Dice 0.9110 → 0.9605；完整计时、显存和源码/输出核对 |
| [SynthStrip](../docs/synthstrip/README.md) | [当前真实 SBRef/T1 控制](fmri/synthstrip_geometry_control.public.json) | 原 conform/网络输入逐元素相同，同预测回采样 mask 相同；独立 GPU 推断仍有少量边界差异 | 控制 7.61/4.83 s，排除 conform/写盘；完整调用另见 volume；新增当前模板脑图 |
| [SynthMorph](../docs/synthmorph/README.md) | [12 例 GPU](synthmorph/report.real.current.gpu.json)、[12 例 CPU](synthmorph/report.real.current.cpu.json)与[公开 T1w 示例](synthmorph/public_example.current.json) | moved image 与 RAS-mm pull warp 接近参考；测量 hash 通过 linear-only 证明继承，nearest 另有定向测试 | 两份报告使用同一计时边界；没有 fresh current-hash 全量重跑；功能页展示公开配准图 |
| [WMH-SynthSeg](../docs/wmh_synthseg/README.md) | [3 例公开 FLAIR GPU 与 1 例 CPU](wmh/report.public.json) | 标签、WMH、软体积及 NIfTI 合同与 FreeSurfer 参考近似一致 | 报告含 GPU/CPU 时间和峰值显存；功能页展示 WMH overlay |
| [SynthSeg](../docs/synthseg/README.md) | [3 例公开 T1w](synthseg/report.public.json) | shape、affine、int32、qform/sform 合同一致；标签与软体积近似一致 | 报告含 GPU/CPU 时间和峰值显存；功能页展示标签与差异 |
| [SynthSR](../docs/synthsr/README.md) | [12 例 T1w 与公开 FLAIR 示例](synthsr/report.public.json) | shape、affine、uint8 合同一致；输出与 FreeSurfer CPU 参考近似一致 | 报告含 GPU/CPU 时间和峰值显存；功能页展示合成 T1w |
| [TorchFAST](../docs/fast/README.md) | [当前顺序实现，同原 T1_brain](fast/report.public.json) | execution=fsl 三张 PVE r≥0.999999991、三张分类图逐体素相同；少量 PVE 相差一档 0.01，bias/restore 另报误差 | GPU 返回八图 10.95 s，原 CPU 命令 150.00 s；边界及共享负载不同，附当前 MNI GM 图 |
| [FastVBM](../docs/fast_vbm/README.md) | [原始 T1→13 幅输出，两分支](fast_vbm/README.md) | 对同一 FSL 完整链，FNIRT / SynthMorph 调制 GM r=0.865489 / 0.616679；两分支均未数值等价 | 进程内含保存 901.93 / 607.16 s；原始 FSL 命令合计 3195.14 s，边界及负载不同；附模板空间对照图 |
| [TorchFLIRT](../docs/flirt/README.md) | [GPU 批量优化](flirt/gpu_batch.current.public.json)、[GM CPU 10 例](flirt/report.cpu.current.json)与[原串行 H100 4 例](flirt/report.gpu.current.json) | 批量与串行在真实 b0→T1、T1→MNI152 及公开 T1w→T1w 的保存矩阵、影像、cost 和评价次数一致；对 FSL 的误差不变 | 公开 RTX 3060 cold/warm 为 59.39/59.08→17.34/15.72 s；H100 共享负载观察值、阶段时间、完整 profile 和边界见功能页 |
| [TorchFNIRT](../docs/fnirt/README.md) | [当前真实 FA matched-input 对照](fnirt/report.real.current.json) | coefficient、warped FA、两类 Jacobian 和标准网格合同分别核对；连续值差异超过浮点误差 | 报告含三阶段 FSL 与 FNIT 配准时间、显存；功能页展示真实 FA 对照 |
| [TorchApplyWarp](../docs/applywarp/README.md) | [真实 FA 与 intent-2007 coefficient warp](applywarp/report.real.current.json) | shape、affine、dtype 一致；连续值误差按 union support 报告 | 报告含三次 FSL/FNIT 计时和峰值显存；功能页展示 FA 与差值 |
| [TorchConvertWarp](../docs/convertwarp/README.md) | [真实 DWI 组合场](convertwarp/README.md)及[TBSS/MMORF pipeline 分支](probtrackx/README.md) | 默认 TBSS 系数场与 FSL 分量 MAE 1.98×10⁻⁶ mm；MMORF 转场后重采样 FA 与原 pipeline r≈1 | FSL TBSS 完整命令 49.73 s，FNIT Python 调用 10.02 s；MMORF FNIT 调用 7.27 s，计时边界不同 |
| [TorchInvWarp](../docs/invwarp/README.md) | [真实 TBSS/MMORF 同输入 FSL 对照](invwarp/README.md) | 脑内反场向量均差 0.0058/0.0670 mm，MNI 掩膜 Dice 0.9917/0.9912；不是逐体素等价 | FSL 完整命令 110.82/137.49 s，FNIT Python 调用 0.79/0.81 s；功能页展示两条真实掩膜图 |
| [PyTorch fslmaths 常用运算](../docs/fslmaths/README.md) | [真实 T1w、tensor 与 BOLD 配对对照](fslmaths/real_data_20260929.json) | 48 组裁剪块、5 组完整影像、2 组 BOLD 滤波和 3 组 3D/4D 混合运算逐体素比较 | 报告记录 FSL CPU、FNIT 拥挤 H100 的耗时，主要运算另记录 CUDA 峰值分配 |

## dMRI

| 功能 | 当前真实数据报告 | 输出一致性结论 | 时间、显存与示意图 |
|---|---|---|---|
| [TorchTOPUP](../docs/topup/README.md) | [真实 UKB 格式 AP/PA dMRI](topup/report.public.json) | Hz 场、校正图、运动参数与 FSL 文件合同逐项比较 | 报告含三次 FSL CPU/FNIT GPU 墙钟和显存；功能页展示场图与校正图 |
| [TorchEDDY](../docs/eddy/README.md) | [真实 UKB 格式 dMRI](eddy/report.public.json) | 对 `eddy_cuda10.2` 的 4D r=0.999738，14/15 离群切片重合；不是逐体素等价实现 | FSL GPU 10:21.19（进程），FNIT GPU 10:38.75（CUDA 初始化后调用）；切片图尚未公开 |
| [TorchDTIFIT](../docs/dtifit/README.md) | [真实 UKB 格式 dMRI](dtifit/report.public.json) | tensor、FA、MD、特征值、特征向量和 S0 的合同与数值分别报告 | 报告含三次 FSL/FNIT 墙钟；功能页展示 FA 与差值 |
| [TorchAMICONODDI](../docs/amico_noddi/README.md) | 同一真实 EDDY 校正 dMRI 的 [AMICO 全脑](amico_noddi/report.public.json)、[经典全脑](amico_noddi/classic_whole_brain.public.json)与[无 DIPY 核心证明](amico_noddi/no_dipy_equivalence.public.json) | AMICO 五图对 2.0.3 逐体素比较；经典模式另用 24 个真实体素对原版 MATLAB 拟合 | 两种模式均有全脑计时、峰值显存和输入/输出哈希；功能页展示当前参数图与差值 |
| [TorchMMORF](../docs/mmorf/README.md) | [当前双标量真实数据对照](mmorf/report.public.json) | T1、FA 两组标量与 DTI tensor 共享 warp；记录自动 PyTorchFLIRT、warp、Jacobian、两张 warped scalar 的配对精度 | 分别记录线性、非线性、官方 MMORF 时间及共享 GPU 负载；功能页提供当前对照图 |
| [dMRI 参数图 pipeline](../docs/dmri_pipeline/README.md) | [最新同 raw 的 TBSS＋AMICO 整链](dmri_pipeline/end_to_end_20261002.md)、[时间及源码](dmri_pipeline/report.end_to_end_20261002.public.json)；[BIDS/MMORF 历史](dmri_pipeline/README.md)另列 | 27 对图几何与有限值通过；脑 mask Dice 0.888，标准/骨架固定 ROI r=0.419–0.810 / 0.197–0.710，未数值等价；各实现重复两次的 27 张解码图逐值同 | 默认 TBSS＋AMICO 处理时间中位 FNIT 481.14 s、独立 FSL＋AMICO 2080.64 s；同 raw、同共享 H100、独立各阶段；含分阶段表及真实 FA/MD/OD 脑图 |
| [TorchBEDPOSTX](../docs/bedpostx/README.md) | [真实 dMRI ROI 与 crossing-fibre 检查](bedpostx/report.public.json) | 比较纤维数、fraction、方向轴和角度；采样随机流不同，不要求后验体积逐元素相同 | 报告含 FSL CPU、FNIT CPU/GPU 时间；功能页展示真实方向轴 |
| [TorchProbtrackX](../docs/probtrackx/README.md) | [默认追踪](probtrackx/report.default.latest.public.json)、[当前 GPU](probtrackx/report.current.latest.public.json)、[NbM→Cingulum 单 waypoint 加 avoid](probtrackx/cholinergic_nbm_cingulum.public.json)、[AC∪brainstem 合并排除](probtrackx/cholinergic_nbm_cingulum_union.public.json)及[轴位脑图](../docs/probtrackx/figures/nbm_cingulum_union_axial.png)、[matrix/target 汇总](probtrackx/README.md)与[MNI seed 两分支自动转换](probtrackx/README.md) | 比较密度、路径长度、稀疏矩阵和 ROI 矩阵；新约束组合优化前后真实全输入输出完全一致；合并排除后两种方法的 AC 内密度均为 0 | 原追踪报告含 FSL/FNIT CPU/GPU 计时；新约束组合热缓存 FNIT 109.64→11.84 s，共享 GPU 计时 |

## fMRI

| 功能 | 当前真实数据报告 | 输出一致性结论 | 时间、显存与示意图 |
|---|---|---|---|
| [TorchMCFLIRT](../docs/mcflirt/README.md) | [最新融合 cost GPU](mcflirt/gpu_optimization_latest.public.json)、[此前另一共享 GPU](mcflirt/gpu_optimization.public.json)、[原软件对照](mcflirt/full490_gpu.public.json) | 融合优化对冻结 FNIT 的矩阵、参数及运动 int32 图逐值同；对原 MCFLIRT 时间 r 均值0.999578、pull RMS均值0.00881 mm，尚未逐值同 | 最新共享 GPU 0 独立 API 278.454 s，此前共享 GPU 1 为159.275 s；含读取/估计/采样/类型转换，不含写盘，各45,972次cost；与完整FEAT分开计时 |
| [MELODIC/PICA](../docs/melodic/README.md) | [固定原490帧输入](fmri/ica_fixed_input.public.json) | 95成分/40步相同；时间/空间配对r中位数0.999999978/0.999999970，阈值Dice中位数0.999562 | GPU拟合与写出117.49 s，原完整命令651.87 s还含HTML；当前IC脑图 |
| [BIDS→MNI152 2 mm fMRI](../docs/fmri/README.md) | [当前验证汇总](fmri/README.md)、[最新 FNIRT 完整 API](fmri/mcflirt_optimization_api.public.json)、[原同步骤 clean 比较](fmri/mcflirt_optimization_native.public.json) | 最新 clean native/MNI 时间 r 均值 0.941029/0.939162；运动与冻结 FNIT 逐值同，独立完整 clean 尚未逐值同；SynthMorph/preproc 历史控制另列 | `cfb7beee` 同时生成 preproc＋clean：707.287 s，allocation/reserved 6.503/10.775 GB；原 clean 链2570.468 s范围不同；附最新 MNI 脑图 |
| [fsLR32k / 91k surface](../docs/fmri/surface.md) | [最新 GPU/并行完整验证](fmri/surface_gpu_parallel/README.md)、[全 490 帧官方精度](fmri/surface_gpu_parallel/parallel_vs_official_strict1.public.json)；[7102c187 历史](fmri/surface_e2e/README.md)、[MSMSulc](msm/README.md)及[共同输入投影](fmri/fmriprep/surface_stcoff_ca3df003_projection_paired.public.json)另列 | 旧版→新串行、新串行→并行的球面和全部时序严格相同；独立官方 CIFTI 时间 r 均值/中位数仍为 0.977911/0.997039，19 皮层下结构逐值同，球面及皮层尚未逐值同 | 旧版 `954ad19` 串行/新版 `9f9f63e` 串行/新版并行完整 API 436.245/343.056/243.695 s，排除 recon-all/volume；不同物理 H100，allocated 0.344/0.644/1.049 GB；本轮仅新增聚合报告，已公开脑图保留历史范围 |
| [MS-HBM 17 网络](../docs/mshbm/README.md) | [真实 fsLR32k 静息态时序](mshbm/report.public.json) | 输入 profile、网络标签和 Dice/ARI 按顶点比较 | 报告含 CBIG/FNIT 的匹配计时与内存；功能页展示网络标签与差异 |

## Postanalysis

| 功能 | 当前真实数据报告 | 输出一致性结论 | 时间、显存与示意图 |
|---|---|---|---|
| [字典学习 / DicL](../docs/dictionary_learning/README.md) | [独立效果与速度报告](dictionary_learning/README.md) | 真实1000人 VBM/FA/MD、同一float64 R500投影；字典与LASSO通过原容差，FA/MD的OMP30重建差2.44%/5.33%，未通过 | GPU完整拟合观测63.65秒、分配显存峰值2.31 GiB；历史CPU103.90秒，计时边界与共享负载不同，不能视为受控加速比 |
| [BigFLICA](../docs/bigflica/README.md) | [30,000人VBM/FA/MD完整掩膜独立CPU/GPU对比](bigflica/README.md) | mMIGP相对差6.07e-6；DicL匹配后相对差16%–30%；CPU/GPU有效成分仅17/13，均未通过C20验收 | 至失败墙钟153.04/112.55分钟；GPU DicL及FLICA均慢于CPU，VBM重建几乎为零；尚无最终C20 course和脑图一致性结果。 |
| [SuperBigFLICA](../docs/superbigflica/README.md) | [5,000 名真实 UKB、20 成分 H100 完整流程与 8 人原版连续模型比较](superbigflica/README.md) | 固定参数连续模型前向/损失/梯度通过；1,000 人测试反应时间 MAE 73.50 ms、r=0.1731；高血压 AUC=0.7226、balanced accuracy=0.6716；真实分类基准为二分类 | 50 轮训练，验证选第 5 轮；共享 H100 全流程 1517.16 s，PyTorch 峰值 allocation 1.03 GiB；120 张 NIfTI、冻结推理和五张真实图 |

recon-all 与 Connectome 的验证边界由各自功能页维护，不纳入本页审计表。

公开报告不含账号、私有绝对路径、源病例编号、权重或临床原图。可再分发样例及来源校验见 [T1w 示例](../examples/README.md)与 [FLAIR 示例](../examples/WMH.md)。独立环境求解与固定 NumPy wheel 的证据见[环境验证](environment/README.md)。
