# Fudan Neuroimaging Toolkit（FNIT）

[2026-12-15 · 默认 CUDA 重建与 H200 单人复测](validation/standard/expanded/mesh_default/README.md) · [其他功能去依赖实测](validation/standard/expanded/standalone/README.md)

# 本工具尚在开发验证阶段，多数函数未达到原软件精度，切不可作为真实分析使用的标准化工具

FNIT 提供 MRI 处理、连接组构建和群体分析的 Python API 与命令行工具。先选择功能页，按输入要求运行，再查看该功能的真实数据验证结果。

[一键运行三模态基准](validation/standard/README.md) · [10 人、23 项配对实测](validation/standard/RESULTS.md) · [补充双壳扩散对照](validation/standard/advanced_dwi.md)。可按函数、受试者或整个队列复测，并导出原软件与 FNIT 的独立用时。

## 安装

```bash
git clone https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit.git
cd Fudan-Neuroimaging-toolkit
conda env create -f environment.yml
conda activate fnit
python -c "import fnit, torch; print(fnit.__version__, torch.cuda.is_available())"
fnit --help
```

环境定义见 [environment.yml](environment.yml)。[单人重建](docs/recon_all/README.md)使用 CUDA 和固定网格模型。请先准备[权重、图谱和模板](docs/ASSETS.md)，无需编译 FreeSurfer 或配置其运行许可。

`FNIT_UKBconnectomePipeline` 在所选设备上用 PyTorch 完成 iFOD2/ACT 追踪，无需安装或编译 MRtrix3。详见[追踪手册](docs/connectome/TRACKING_OPERATORS.md)和[独立追踪的十人对照](validation/standard/expanded/connectome117/independent/README.md)。

## 统一接口

Python 和命令行使用相同的 `FNIT_` 名称。全部入口、输入方式和旧名称迁移见[公共 API 索引](docs/API_REFERENCE.md)；MSM、NODDI 和 MS-HBM 的方法选项见[方法说明](docs/API_METHODS.md)。

```python
from fnit import FNIT_flirt, FNIT_newmsm, FNIT_noddi
```

```bash
FNIT_flirt --help
fnit FNIT_flirt --help
FNIT_newmsm --method msmsulc --help
FNIT_noddi --method classic --help
```

模型类仍先构造再调用；文件函数直接返回原结果。配置与结果类型保留原名。
`FNIT_convert_space` 和 `FNIT_fMRISurface_pipeline` 使用更正后的拼写；旧计算入口暂作兼容，不作为新文档的主入口。

## 开始使用

以脑提取为例，先配置外置权重：

```bash
fnit-setup-weights --model synthstrip
FNIT_SynthStrip -i /data/sub-01_T1w.nii.gz \
  -o /data/results/sub-01_brain.nii.gz \
  -m /data/results/sub-01_mask.nii.gz --device cuda:0
```

```python
from fnit import FNIT_SynthStrip

brain_extraction_model = FNIT_SynthStrip(device="cuda:0")  # 加载已配置模型
brain_extraction_result = brain_extraction_model("/data/sub-01_T1w.nii.gz")  # 原始结构像
brain_extraction_result.image.save("/data/sub-01_brain.nii.gz")  # 保存脑图
```

Python 示例和参数说明见 [SynthStrip 手册](docs/synthstrip/README.md)；其他功能的输入、输出、Python 和 CLI 示例均在下表链接中。

权重、图谱、模板和固定构建源码按[运行资源安装](docs/ASSETS.md)从 [assets-v1 Release](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/releases/tag/assets-v1) 获取。个人 FreeSurfer 许可证由用户自行申请。

## 功能

### 通用与配准

| FNIT 函数 / 类 | 对应原软件包函数 / 命令 | 用途 |
|---|---|---|
| [FNIT_fslmaths](docs/fslmaths/README.md) | FSL `fslmaths` | 对 NIfTI 影像执行算术、滤波、形态学和时间统计。 |
| [FNIT_flirt](docs/flirt/README.md) | FSL `flirt` | 估计或应用刚性与仿射变换。CUDA 默认使用快速配准。[H200 配准和 BBR 实测](validation/linear_registration/README.md) |
| [FNIT_fnirt](docs/fnirt/README.md) | FSL `fnirt` | 估计形变场，输出配准影像、样条系数和 Jacobian。[H200 实测与脑图](validation/nonlinear_registration/README.md) |
| [FNIT_applywarp](docs/applywarp/README.md) | FSL `applywarp` | 将已保存变换应用于影像。 |
| [FNIT_convertwarp](docs/convertwarp/README.md) | FSL `convertwarp` | 合并仿射与形变并转换场的表示。 |
| [FNIT_invwarp](docs/invwarp/README.md) | FSL `invwarp` | 在指定网格上计算位移场的反场。 |
| [FNIT_convert_space](docs/space_conversion/README.md) | CBIG `CBIG_RF_projectMNI2fsaverage` / `CBIG_RF_projectfsaverage2Vol_single`；Workbench `-metric-resample` | 在 MNI、fsaverage 和 fsLR 之间转换标量或标签脑图。 |
| [FNIT_mmorf](docs/mmorf/README.md) | FSL MMORF `mmorf` | 联合标量影像和扩散张量估计配准。 |

### 结构 MRI

结构 MRI 的功能范围、最新精度、耗时和资源记录见[本轮 sMRI 报告](validation/smri_cpu/README.md)。

| FNIT 函数 / 类 | 对应原软件包函数 / 命令 | 用途 |
|---|---|---|
| [FNIT_SynthStrip](docs/synthstrip/README.md) | FreeSurfer `mri_synthstrip` | 提取脑图、脑掩膜和脑边界距离场。 |
| [FNIT_SynthMorph](docs/synthmorph/README.md) | FreeSurfer `mri_synthmorph register` | 使用外置模型完成刚性、仿射或非线性配准。 |
| [FNIT_SynthSeg](docs/synthseg/README.md) | FreeSurfer `mri_synthseg` | 分割脑结构并统计体积。 |
| [FNIT_SynthSegPlus](docs/synthseg_plus/README.md) | FreeSurfer `mri_synthseg --parc` | 分割脑结构和皮层分区。 |
| [FNIT_SynthSR](docs/synthsr/README.md) | FreeSurfer `mri_synthsr` | 从结构影像合成 1 mm T1w 影像。 |
| [FNIT_WMHSynthSeg](docs/wmh_synthseg/README.md) | FreeSurfer `mri_WMHsynthseg` | 分割脑结构和白质高信号。 |
| [FNIT_fslfast](docs/fast/README.md) | FSL `fast` | 估计脑组织标签、部分体积分数和偏置场。 |
| [FNIT_first](docs/first/README.md) | FSL `run_first_all -b` | 在 1 mm 去偏脑图上拟合 15 个皮层下结构，输出标签、网格和体积。 |
| [FNIT_tbss_dti](src/fnit/dmri_pipeline/TBSS_DTI.md) | flirt + fnirt + tbss_skeleton | DTI 六图配准与骨架采样 |
| [FNIT_bold_reference](docs/feat/README.md) | mcflirt | 选取 20 卷并生成运动校正均值 |
| [FNIT_feat_scaling](docs/feat/README.md) | bet2 + fslstats | 从严格时间掩膜估计乘数 |
| [FNIT_Head_fnit](docs/head_fnit/README.md) | Oxford BIP 多模态流程，支持 [联影 DICOM 整理](docs/head_fnit/DICOM.md)、TOF-MRA 和 QSM（ppb） | 从 BIDS 访视生成结构、扩散、静息态、磁敏感、灌注及血管影像，导出体素图与逐项 CSV。 |
| [FNIT_Head_orig](docs/head_orig/README.md) | HEAD 原软件对照 | 独立验证脚本从 BIDS 运行原软件。FNIT 读取已完成的访视，生成与 GPU 流程同结构的影像、质控图和表格。 |
| [FNIT_sienax](docs/sienax/README.md) | FSL `bet -s`、`pairreg` 和组织体积积分 | 复用预先对齐的 FAST 部分容积图，计算五项组织体积和颅骨缩放系数。 |
| [FNIT_fs_segment_subregions](docs/subregions/README.md) | FreeSurfer `segment_subregions` | 从 T1w 分割脑干、丘脑、海马和杏仁核亚区。 |
| [FNIT_mri_robust_register](docs/robust_register/README.md) | FreeSurfer `mri_robust_register` | 支持 CPU 和 CUDA 刚性及仿射配准。粗层刚体配准已完成 10 人 GPU 比较，完整 GEMS 仍待验收。 |
| [FNIT_recon_all](docs/recon_all/README.md) | FreeSurfer `recon-all` | 从 T1w 生成 261 项网格、分区和统计结果。支持局部网格修复与 T1w 边界厚度校正。[网格与厚度十人对照](docs/recon_all/MESH_THICKNESS.md) · [DU15、MSC 球面和个体网络配对验证](docs/recon_all/SPHERE_MSHBM.md)。 |
| [FNIT_fslvbm](docs/fast_vbm/README.md)（含 [UKB v1.5 参考配方](docs/ukb_vbm/README.md)） | FSL `fast` + `fsl_reg` + `fslmaths`；UKB `bb_struct_init` / `bb_vbm` | 生成标准空间组织图、Jacobian 和调制灰质图。 |

两套 HEAD 流程默认对静息态信号进行 [WM、CSF 和 12 项头动回归](docs/head_regress/README.md)。MNI 和 fsLR 使用同一次回归的结果。

HEAD 数据转换可参考[联影 DICOM 的 ASL 配对与标定核查](docs/head_asl/README.md)、[联影 QSM 的 ppb 核验](docs/head_qsm/README.md)和[非联影多回波 QSM 重建](docs/head_qsm/RECONSTRUCTION.md)。

### 功能 MRI

| FNIT 函数 / 类 | 对应原软件包函数 / 命令 | 用途 |
|---|---|---|
| [FNIT_mcflirt](docs/mcflirt/README.md) | FSL `mcflirt` | 估计 BOLD 逐帧运动并保存校正影像和参数。CUDA 默认使用融合搜索，支持长序列分块。[H200 单遍与双遍实测](validation/linear_registration/README.md) |
| [FNIT_fMRIVolume_pipeline](docs/fmri/README.md) | fMRIPrep volume；FSL `feat` / `melodic`、ICA-AROMA（组合流程） | 从原始 BIDS BOLD 与 T1w 生成原生和 MNI 空间的预处理与去噪时序。 |
| [FNIT_fMRISurface_pipeline](docs/fmri/surface.md) | fMRIPrep surface；Workbench `wb_command`（组合流程） | 自动准备 volume 和重建，生成 fsLR32k 时序及 91k CIFTI。 |
| [FNIT_newmsm](docs/msm/README.md) | newMSM `newmsm`（MSMSulc / MSMAll 配置） | 对皮层球面进行脑沟或多特征配准。 |
| [FNIT_melodic](docs/melodic/README.md) | FSL `melodic` | 对单被试 BOLD 进行空间 PICA 分解。 |
| [FNIT_mshbm](docs/mshbm/README.md) | CBIG `CBIG_MSHBM_parcellation_single_subject` | 从 BOLD 估计个体网络分区和连接矩阵。 |

### 扩散 MRI 与连接组

| FNIT 函数 / 类 | 对应原软件包函数 / 命令 | 用途 |
|---|---|---|
| [FNIT_topup](docs/topup/README.md) | FSL `topup` | 从反向相位编码影像估计和校正畸变。 |
| [FNIT_eddy](docs/eddy/README.md) | FSL `eddy_cuda` | 校正 DWI 运动与涡流并旋转梯度方向。 |
| [FNIT_dtifit](docs/dtifit/README.md) | FSL `dtifit` | 拟合扩散张量并生成 FA、MD 等参数图。 |
| [FNIT_noddi](docs/amico_noddi/README.md) | AMICO `Evaluation.fit`（NODDI）；NODDI Toolbox `batch_fitting_single` | 估计神经突密度、方向离散度和自由水比例。 |
| [FNIT_bedpostx](docs/bedpostx/README.md) | FSL `bedpostx` / `bedpostx_gpu` | 估计纤维方向及后验不确定性。 |
| [FNIT_probtrackx2](docs/probtrackx/README.md) | FSL `probtrackx2` / `probtrackx2_gpu` | 执行概率纤维追踪并生成路径密度与连接矩阵。 |
| [FNIT_dMRIPipeline](docs/dmri_pipeline/README.md) | FSL TOPUP / EDDY / DTIFIT / TBSS + AMICO 或 MMORF（组合流程） | 从原始 DWI 生成校正影像和原生、标准空间扩散参数图。 |
| [FNIT_UKBconnectomePipeline](docs/connectome/README.md) | MRtrix3 `dwi2response` / `dwi2fod` / `mtnormalise` / `tckgen` / `tcksift2` / `tck2connectome`（组合流程） | 从 DWI 与 T1w 构建单模板或两模板结构连接矩阵。 |

### 群体分析

| FNIT 函数 / 类 | 对应原软件包函数 / 命令 | 用途 |
|---|---|---|
| [FNIT_dictionary_learning / FNIT_dictionary_learning_streaming](docs/dictionary_learning/README.md) | scikit-learn `MiniBatchDictionaryLearning.fit` | 从数组或分块数据拟合稀疏字典。 |
| [FNIT_bigflica](docs/bigflica/README.md) | BigFLICA `BigFLICA.BigFLICA_cpu.BigFLICA` | 从多模态影像提取群体共享成分。 |
| [FNIT_superbigflica](docs/superbigflica/README.md) | SuperBigFLICA `SupBigFLICA_cpu.SupervisedFLICA` | 联合影像与表型学习共享成分并预测新被试。 |
| [FNIT_bwas](docs/bwas/README.md) | BWAS `BWAS_main.py` | 对逐体素功能连接开展表型关联和连接簇推断。 |

## 运行与结果

各功能页说明 CPU/GPU 支持、运行资源、输出格式与最新真实数据验证结果。

原版软件由独立对照程序运行。表面功能像和连接组使用已有解剖结果或 FNIT 重建。[默认重建](docs/recon_all/README.md)只运行 FNIT 的 CUDA 网格流程。[表面 fMRI 投影](docs/fmri/surface.md)仍需 Workbench 和同一网格的双侧中层面。FSL 原始源码仅作为[许可附件](licenses/fsl/README.md)分发，运行时不读取。

真实数据 benchmark 摘要见各功能页，详细记录见 [validation](validation)；图像示例见 [真实脑图索引](docs/figures/README.md)。具体算法仍在持续验证，是否适合某项分析应以对应功能的当前结果为依据。

最新 CPU/GPU 聚合结果与各子功能公开报告入口见 [统一 benchmark 索引](docs/BENCHMARK_INDEX.md)。

## 文档与许可

- [统一用户手册模板](docs/README_TEMPLATE.md)
- [运行资源安装与下载例外](docs/ASSETS.md)
- [模型权重配置与许可](docs/WEIGHTS.md)
- [本轮源码与文档核对记录](validation/documentation/readme_manual_20261005/README.md)
- [代码与依赖归属](THIRD_PARTY_NOTICES.md)

外部模型、模板和原始软件分别遵循原作者许可；Git 仓库和安装包不包含模型权重。

[20 卷参考与 FEAT 强度标定](docs/feat/README.md) · [三次样条估场](docs/fnirt/README.md) · [单壳六图 TBSS](src/fnit/dmri_pipeline/TBSS_DTI.md)
