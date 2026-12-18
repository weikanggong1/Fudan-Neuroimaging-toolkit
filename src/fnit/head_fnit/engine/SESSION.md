# FNIT 单次访视

本目录含受试者数据和处理记录。请在获准使用这些数据的环境内查看图像及表格。向外分享前请检查文件名、表头、图像头、表格内容和日志中的识别信息。

## 每次交付的 QC 图

打开 `qc/index.html` 查看本次访视的质控总览，点击任一 PNG 可查看原始尺寸。各图尺寸和 SHA-256 见 `qc/manifest.json`。总览显示同一 MNI 横断面，青色为 T1 脑区轮廓，橙色为该层的 WMH。TOF 显示原始网格的增强与候选投影、T1 叠加、视野范围和 1 mm 标准空间投影。总览与 TOF 图分别标注左右方向。保留现有 WMH、QSM、ASL、静息态配准和皮层图，缺失采集时只显示可用图。独立 TOF 运行也会生成本地页面。质控图属于访视数据，应随结果保存在获准的环境中。

## 核对处理状态

先看 `validation/delivery.json` 和 `idp/coverage.json`。在本目录运行 `sha256sum --quiet -c validation/files.sha256` 可逐个核对交付文件。输入选择及未运行的分支记录在 `validation/input_selection.json` 和 `validation/skipped.json`。

## 读表

`idp/coverage.json` 的 `table` 指向主表。每行包含编号、名称和数值。编号和名称共同确定唯一一行。每个网络节点的振幅、每条边的相关及偏相关各占一行，名称保留独立成分编号。相关和偏相关用原始相关系数表示，振幅为时间序列标准差。

`nan` 表示未得到该项数值。请查阅 `idp/missing.csv` 和 `idp/audit.json` 了解缺项及来源。匿名表可能只配置了部分分区，原生重建的详细统计仍在对应模态目录中。体积汇总规则见 `validation/volumes/`。采用 TH3 时，按皮层掩膜与解剖分区累计顶点体积后取整，结果可能与重建阶段的初始体积统计不同。

## 看图

- `mni/voxel_files.tsv` 给出标准空间图像、空间分辨率和文件校验值。扩散、骨架、纤维束和静息态功能像为 2 mm。标准灰坐标序列在 `mni/func/surface/rest.91k.dtseries.nii`。变换和系数保留在估计网格中。已非线性映射的扩散序列仅用于体素对照，请在原空间拟合模型。单壳 DTI 不生成多壳 NODDI 参数。
- `anat/`、`dwi/`、`gre/`、`func/`、`perf/` 存放各模态原空间结果。T1 采用 1 mm 估场，未做梯度非线性校正。存在配套 FLAIR 时，可在 T1 重建后细化软脑膜面。静息态功能像采用非激进 ICA-AROMA 去噪。
- `gre/QSM_vendor.nii.gz` 保留厂商原图，`gre/QSM_csf.nii.gz` 使用脑室脑脊液作为零点。区域汇总来自后者。结果保留扫描仪尺度，不能直接当作 ppb。请结合 `gre/qsm_reference.json` 和 `comparison/qsm_csf.png` 核查取样。
- ASL 请先检查 `perf/fit_qc.json` 的 `signal` 和 `calibrated`。缺少校准时，`perf/conditional/regions.csv` 仅列出条件估计或厂商描述值，单位见 `units`。无原始多延迟配对时不能估计 ATT。

## TOF 血管成像

`validation/mra_selection.json` 记录选片或跳过原因。可用时，`mra/` 内包含原始 TOF、采集覆盖、脑掩膜、VesselBoost 响应、血管候选、三维 Lee 骨架、双向矩阵和 T1 空间图。`metrics.csv` 记录原有五项测量，`metrics.json` 另含骨架点数和最大连通域占比。体积在原始网格统计。`mni/mra/` 保存 1 mm TOF、覆盖、响应和血管掩膜。只在有效视野内解读。

先看 `qc/11_tof_projections.png` 的三向投影，再看 `qc/12_tof_registration.png` 和 `qc/10_tof_mni.png`。候选可能包含静脉及其他高信号结构。响应未经概率校准，覆盖边界附近的少量体素可改变分支连通性。若已做与独立原软件的对照，还可查看 `comparison/mra/` 和质控图册内的重叠与连通性图。
