# FNIT 单次访视

本目录含受试者数据和处理记录。请在获准使用这些数据的环境内查看图像及表格。向外分享前请检查文件名、表头、图像头、表格内容和日志中的识别信息。

## 静息态信号

本版在原生 BOLD 中联合回归 WM、CSF 和 12 列头动，保留各体素均值。设计矩阵与审查记录见 `func/nuisance.tsv`、`func/nuisance.json`。标准空间以 `mni/func/*_desc-AROMA_bold.nii.gz` 为准。表面和灰坐标结果分别在 `func/surface/fsLR32k/` 与 `mni/func/surface/`，均使用回归后的序列。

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
- 非联影配对幅相可生成 `gre/QSM_recon.nii.gz` 和反演掩膜。检查 `gre/reconstruction.json` 中的相位方向、停止原因及覆盖率。黑质 QSM 和 T2* 均在 CSF 归零后 QSM 为正的区域取样。样本不足时区域值缺失。投影后的残余中心见 `comparison/qsm_residual.json`。
- `gre/QSM_vendor.nii.gz` 保存已统一到 ppb 的厂商图。输入为 ppb 时保留数值，为 ppm 时乘以 1,000。原始文件保留在输入目录。确认单位和来源可查看 `gre/QSM_vendor.json` 的 `Units` 与 `QSMProvenance`。`gre/QSM_csf.nii.gz` 以侧脑室脑脊液为零点。区域中位数、参考值及标准空间磁化率图均使用 ppb。未采集 QSM 或归零尚未完成时，主表内的对应项目为 `nan`。保留输入符号，未独立标定物理极性。请结合 `gre/qsm_reference.json` 和 `comparison/qsm_csf.png` 核查取样。
- ASL 请先检查 `perf/fit_qc.json` 的 `signal`、`calibrated` 和 `att_verified`。前者说明信号来源，后两项分别决定能否发布 CBF 和 ATT。缺少核准参数时，主表相应位置为 `nan`。`perf/conditional/regions.csv` 保留条件拟合及其逆方差加权均值，厂商图只给描述性均值。
- `perf/asl_signal_regions.csv` 逐区报告 5 个延迟的控制减标记信号及逐体素除以正 M0 后的均值，或单延迟厂商减影和未经标定的灌注信号。表中 `PLD_s` 来自各自序列的秒值，跨延迟拟合及未知延迟记作 `nan`。`Nvoxels` 统计 T1 网格内可用的体素数，少于 10 个时值为 `nan`。条件 ATT 与相对灌注仅在可靠拟合掩膜内作算术平均。无多延迟配对时不估计 ATT。

## TOF 血管成像

`validation/mra_selection.json` 记录选片或跳过原因。可用时，`mra/` 内包含原始 TOF、采集覆盖、脑掩膜、VesselBoost 响应、血管候选、三维 Lee 骨架、双向矩阵和 T1 空间图。`metrics.csv` 记录原有五项测量，`metrics.json` 另含骨架点数和最大连通域占比。体积在原始网格统计。`mni/mra/` 保存 1 mm TOF、覆盖、响应和血管掩膜。只在有效视野内解读。

先看 `qc/11_tof_projections.png` 的三向投影，再看 `qc/12_tof_registration.png` 和 `qc/10_tof_mni.png`。候选可能包含静脉及其他高信号结构。响应未经概率校准，覆盖边界附近的少量体素可改变分支连通性。若已做与独立原软件的对照，还可查看 `comparison/mra/` 和质控图册内的重叠与连通性图。
