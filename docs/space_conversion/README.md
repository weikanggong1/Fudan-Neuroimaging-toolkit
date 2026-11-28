# FNIT_convert_space

> 统一 Python 入口：[`FNIT_convert_space`](../API_REFERENCE.md)，从 `fnit` 导入。下文配置、结果类型和细分算子保留高级兼容接口。

| 项目 | 内容 |
|---|---|
| 输入 | 已在标准空间的NIfTI或双侧GIFTI及CBIG/HCP映射 |
| 输出 | 指定网格的皮层NIfTI或指定密度的双侧GIFTI |
| 对应原软件 | CBIG RegistrationFusion、Connectome Workbench |
| Python / CLI | convert_space / fnit-space-convert |
| CPU / GPU | 体积投影用 PyTorch 或 Numba；HCP 面积重采样用 Workbench CPU，CBIG 低密度最近顶点由 SciPy/NumPy 查表 |

## 1. 功能简介

`convert_space` 转换标准空间中的皮层标量图或整数标签图。MNI152 使用 NIfTI，fsaverage 和 fsLR 使用左右半球各一份 GIFTI。支持双半球单帧图和多帧图。

MNI152 到 fsaverage 使用 CBIG RF-ANTs 的每个目标顶点坐标采样。fsaverage 与 fsLR 之间按 HCP 2017 的球面对应关系和两侧平均顶点面积运行 Workbench `ADAP_BARY_AREA`。fsLR 与 MNI152 之间以全密度 fsaverage 为中间网格。表面回到 MNI152 时只填充 CBIG 皮层掩膜。体积到表面会丢失皮层深度信息，来回转换不能恢复原图。

从 MNI152 投到 fsaverage 时，FNIT 直接采样该密度的 RF-ANTs 顶点。以 fsaverage5、fsaverage6 为体积投影的起点时，先按 CBIG 的最近顶点规则升至全密度。原版反向 MATLAB 函数仅接收这两档和全密度。fsaverage4 回体积采用可复现的组合步骤，先用 Workbench 按面积升至全密度，再调用同一 CBIG 反向投影。

## 2. Python 调用

```python
from fnit import FNIT_convert_space

mni_image_path = "/data/MNI152_T1_1mm.nii.gz"  # 已配准到FSL MNI坐标的皮层图
conversion_assets_directory = "/data/fnit_space_assets"  # 已校验CBIG/HCP映射
surface_output_directory = "/data/out/fsLR32k"  # 左右GIFTI结果目录
left_surface_path, right_surface_path = FNIT_convert_space(
    source=mni_image_path, source_space="MNI152", target_space="fsLR",
    target_density="32k", assets_dir=conversion_assets_directory,
    output_dir=surface_output_directory, device="cuda:0", label=False,
)
```

### 输入数据格式

- **MNI152 输入**：一个已经配准到 FSL MNI152 坐标的 NIfTI，形状为 `(X,Y,Z)` 或 `(X,Y,Z,T)`；使用文件仿射将映射坐标转换到该输入网格。
- **表面输入**：按 `(左, 右)` 排列的 GIFTI。每帧为一个一维数据数组，两侧帧数一致；连续值为 metric/shape，整数标签设 `label=True`。
- **支持密度**：`fsaverage4/5/6/7` 分别对应 `3k/10k/41k/164k`，即每侧 2,562/10,242/40,962/163,842 个顶点；fsLR 的 `32k/59k/164k` 分别为 32,492/59,292/163,842 个顶点。
- **表面输出**：返回两侧文件路径；每帧一个 GIFTI 数据数组，保留输入帧顺序。
- **体积输出**：返回一个 NIfTI 路径，形状为 `(*reference.shape[:3],T)`；单帧去掉最后一维。连续图存为 float32，标签图存为 int32，掩膜外为零，仿射和网格与参考图一致。
- **参考网格**：未指定时使用 CBIG 256³、1 mm 网格；指定时可接入下游所需的 2 mm、0.5 mm 等网格。更细的输出网格不会增加原映射的解剖细节；半体素边界的赋值规则见第 5 节。

| 输入空间 / 输出空间 | MNI152 | fsaverage | fsLR |
|---|---|---|---|
| MNI152 | 此函数不提供体积间重采样 | 3k/10k/41k/164k | 32k/59k/164k |
| fsaverage | 默认或指定参考网格 | 换密度；同密度直接复制 | 32k/59k/164k |
| fsLR | 默认或指定参考网格 | 3k/10k/41k/164k | 换密度；同密度直接复制 |

### 输入参数

| 参数 | 必需 | 类型 | 默认值 | 含义 |
|---|---|---|---|---|
| `source` | 是 | 路径 / 左右路径元组 | 无 | 待投影的 MNI152 NIfTI 路径，或按左、右顺序排列的两份表面 GIFTI 路径。 |
| `source_space` | 是 | str | 无 | MNI152（也可写 MNI）、fsaverage、fsaverage4/5/6/7 或 fsLR，忽略大小写。 |
| `target_space` | 是 | str | 无 | 同上。两端都为 MNI152 时请使用体积重采样接口。 |
| `output_dir` | 是 | 路径 | 无 | 本次调用的多文件输出目录。 |
| `assets_dir` | 是 | 路径 | 无 | 已校验HCP/CBIG映射目录。 |
| `source_density` | 否 | str / None | `None` | 源表面密度。编号 fsaverage 隐含密度；单写 fsaverage 默认 164k。fsLR 须给出密度。MNI 端留空。 |
| `target_density` | 否 | str / None | `None` | 目标表面密度，规则同源端。显式密度须与编号相符。 |
| `reference` | 否 | NIfTI 路径 / None | `None` | 目标为 MNI152 时指定参考 NIfTI，决定输出网格和仿射。 |
| `device` | 否 | str / torch.device / None | `'cpu'` | 计算设备；显式 CUDA 不可用时报错。 |
| `label` | 否 | bool | `False` | False 为连续值；True 为整数标签。体积采样用最近邻，球面重采样按各标签累计的面积权重选择。 |
| `wb_command` | 否 | str / 路径 | `'wb_command'` | Connectome Workbench命令或可执行文件路径。 |

### 输出

```text
fsLR32k/
├── L.fsLR.32k.func.gii
└── R.fsLR.32k.func.gii
# 目标MNI时：space-MNI152_cortex.nii.gz
```

NIfTI返回一个Path；GIFTI返回(L,R)路径元组。连续值float32、体积label=int32，单帧体积(X,Y,Z)，多帧(X,Y,Z,T)，网格/affine沿reference。表面每帧一个顶点数组，左右帧数和顶点密度匹配；MNI默认CBIG256³/1mm皮层掩膜，掩膜外0。表面空间由对应球面定义，不使用volume affine。标签须是绝对值不超过 2²⁴ 的有限整数。表面标签输入沿用原 GIFTI 的名称和颜色；NIfTI 只提供编号，转出时以编号建立 GIFTI 标签表，0 为背景。

### 准备资源

```bash
fnit-setup-space-assets --output-dir /data/fnit_space_assets
```

目录含rf_ants/和hcp_2017/resample_fsaverage/。安装器按固定SHA优先选择已发布Release资源，保留固定CBIG/HCP来源回退，并用发布目录中的真实大小检查下载及缓存；资源范围见第7节。fsaverage5/6 回体积另用随软件安装的 7,625 字节几何选择表，记录原版公开球面对最近顶点的选择，SHA-256 为 `2dc4162ba6453674c3a738869e59239fb08f451ee1c91d6ccaec1902bd65d84c`。两侧球面分别重建并核对。[重建脚本](../../validation/space_conversion/build_mesh_neighbors.py) · [第三方许可说明](../../THIRD_PARTY_NOTICES.md)

体积输入须已在同一个FSL MNI模板坐标，函数不估计个体配准。

## 3. 命令行调用

```bash
fnit-space-convert \
  --volume /data/MNI152_T1_1mm.nii.gz \
  --source-space MNI152 --target-space fsaverage --target-density 41k \
  --assets-dir /data/fnit_space_assets --output-dir /data/out/fsaverage41k \
  --device cpu

fnit-space-convert \
  --left /data/L.fsaverage.41k.func.gii --right /data/R.fsaverage.41k.func.gii \
  --source-space fsaverage6 --target-space MNI152 \
  --reference /data/MNI152_ref_2mm.nii.gz \
  --assets-dir /data/fnit_space_assets --output-dir /data/out/mni2mm \
  --device cpu
```

纯 CPU 表面转换可显式设置总线程预算：

```bash
OMP_NUM_THREADS=8 fnit-space-convert \
  --left /data/L.fsaverage.41k.func.gii --right /data/R.fsaverage.41k.func.gii \
  --source-space fsaverage --source-density 41k --target-space fsLR --target-density 32k \
  --assets-dir /data/fnit_space_assets --output-dir /data/out/fsLR32k --device cpu
```

总预算为 1 时依次处理左、右半球；预算大于 1 时分给左右两个 Workbench 子进程，8 线程为 4+4。若调用进程已加载 PyTorch，同时遵循其较小的线程上限。未设置 `OMP_NUM_THREADS` 时沿用顺序调用及原环境。该并行分支仅用于两端都是表面的 `device="cpu"` 调用。

| CLI 参数 | Python 参数 | 含义 |
|---|---|---|
| `--volume / --left / --right` | `source` | NIfTI或(L,R)GIFTI |
| `--source-space / --target-space` | `source_space / target_space` | 空间名称 |
| `--source-density / --target-density` | `source_density / target_density` | 表面顶点密度 |
| `--reference` | `reference` | MNI目标网格 |
| `--assets-dir / --output-dir` | `assets_dir / output_dir` | 资源和输出目录 |
| `--device / --label` | `device / label` | 设备和整数标签 |

## 4. 原软件调用

下面的 MATLAB 例子将 MNI152 图投到 fsaverage6，再从两侧顶点值生成皮层体积。将 CBIG 工具函数、MARS 和 FreeSurfer MATLAB 目录加入路径。正向函数读取 `MRIread` 返回的结构。反向原函数需要原作者的 **.prop.mat 坐标文件**；FNIT 运行时使用其配套的 **.vertex.mat 顶点表**。两种文件的变量和用途不同。[CBIG 固定版本文件](https://github.com/ThomasYeoLab/CBIG/tree/v0.18.1-Update_stable_project_unit_test/stable_projects/registration/Wu2017_RegistrationFusion/bin)

```matlab
mapping_directory = fullfile(getenv('CBIG_CODE_DIR'), 'stable_projects', ...
    'registration', 'Wu2017_RegistrationFusion', 'bin');
warp_directory = fullfile(mapping_directory, 'final_warps_FS5.3');
left_map = fullfile(warp_directory, 'lh.avgMapping_allSub_RF_ANTs_MNI152_orig_to_fsaverage.mat');
right_map = fullfile(warp_directory, 'rh.avgMapping_allSub_RF_ANTs_MNI152_orig_to_fsaverage.mat');
reverse_coordinates = fullfile(warp_directory, 'allSub_fsaverage_to_FSL_MNI152_FS4.5.0_RF_ANTs_avgMapping.prop.mat');
cortex_mask = fullfile(mapping_directory, 'liberal_cortex_masks_FS5.3', 'FSL_MNI152_FS4.5.0_cortex_estimate.nii.gz');
input_volume = MRIread('/data/MNI152_T1_2mm.nii.gz');
[left_values, right_values] = CBIG_RF_projectVol2fsaverage_single( ...
    input_volume, 'linear', left_map, right_map, 'fsaverage6');
% 第一项输出是合并左右半球的皮层数值图。每次回投一帧。
[cortex_volume, hemisphere_segmentation] = CBIG_RF_projectfsaverage2Vol_single( ...
    left_values(1,:), right_values(1,:), 'nearest', reverse_coordinates, cortex_mask);
```

全密度正向也可直接调用 `CBIG_RF_projectMNI2fsaverage(nifti_path, 'linear', left_map, right_map)`。在自选参考网格上复现反向结果时，对上述 CBIG 标准体积执行 `wb_command -volume-resample canonical.nii.gz reference.nii.gz ENCLOSING_VOXEL output.nii.gz`。

HCP 2017 年的 fsaverage6 到 fsLR32k 左半球连续值命令为：

```bash
wb_command -metric-resample L.fsaverage6.func.gii \
  fsaverage6_std_sphere.L.41k_fsavg_L.surf.gii \
  fs_LR-deformed_to-fsaverage.L.sphere.32k_fs_LR.surf.gii \
  ADAP_BARY_AREA L.fsLR.32k.func.gii \
  -area-metrics fsaverage6.L.midthickness_va_avg.41k_fsavg_L.shape.gii \
                fs_LR.L.midthickness_va_avg.32k_fs_LR.shape.gii
```

右半球把 `L` 换为 `R`。反向交换源、目标球面及面积文件。标签图使用 `-label-resample`，按标签汇总面积权重。[Workbench 原版参数说明](https://www.humanconnectome.org/software/workbench-command/-label-resample)

## 5. 最新精度和运行时间

2026-11-28 使用 FSL MNI152 T1、Harvard–Oxford 图谱、HCP 平均顶点面积图和公开皮层分区，逐个比较了四档 fsaverage、三档 fsLR 与 MNI152 之间的全部 **38 种有向密度组合**。其中体积与表面有 14 种，两个表面空间之间有 24 种。比较对象是最终保存的顶点值和体素值，体积还核对网格与仿射。

| 验证项目 | 实测结果 |
|---|---|
| 体积与表面、两个代表性表面方向、双帧、0.5 mm 皮层局部网格和标签 | CPU 与 CUDA 各 19/19 通过。每个设备共 30 个输出，23,425,086 个数值与独立原版逐值相等；NIfTI 仿射和存储类型一致。 |
| fsaverage 与 fsLR 的全部密度组合 | 四档 × 三档 × 双向 × 连续图和标签图，48/48 组。核对双半球 6,701,312 个顶点值。标签图还核对每个编号的名称及 RGBA。 |
| Harvard–Oxford 体积标签 → fsLR32k | 两侧各保留 49 个实际取值（含背景 0），左、右半球分别有 27,849 和 27,966 个非背景顶点。 |
| 补充标签方向 | MNI152 → fsaverage5、fsaverage5 → MNI152、fsLR32k → MNI152 共三项。CPU 和 CUDA 各核对 1,825,742 个整数，均相同。每个输出都包含 48 个解剖区和背景。[标签结果](../../validation/space_conversion/space_conversion_labels_20261128.public.json) |

### 六个方向的端到端运行时间

| 真实输入与方向 | CBIG / Workbench（秒） | FNIT CPU（秒） | FNIT 选择 CUDA（秒） | 最大绝对差 |
|---|---:|---:|---:|---:|
| MNI152 T1 → fsaverage7 | 16.14 | 2.23 | 0.74 | 0 |
| fsaverage7 面积 → MNI152 默认网格 | 38.33 | 5.22 | 5.17 | 0 |
| MNI152 T1 → fsLR32k | 16.62 | 4.40 | 4.40 | 0 |
| fsLR32k 面积 → MNI152 2 mm | 38.33 | 5.57 | 5.72 | 0 |
| fsaverage6 面积 → fsLR32k | 1.61 | 1.17 | 1.88 | 0 |
| fsLR32k 面积 → fsaverage6 | 1.43 | 0.94 | 1.95 | 0 |

CPU 为 Xeon Gold 6254，GPU 为 RTX 3060。19 项主测限制 CPU 预算为 4 线程，48 项表面矩阵每例使用 1 线程。原版使用 MATLAB R2023b、CBIG 固定版投影函数及 Workbench 1.5.0。每例计时一次，包含文件读写；原版包含 MATLAB/Workbench 子进程启动，FNIT 从 Python 调用开始计时。各列在共享机器上取得。即使选择 CUDA，球面面积重采样仍由 CPU Workbench 执行。主测 PyTorch 峰值显存分配为 151.4 MiB。[逐例端到端与分步报告](../../validation/space_conversion/space_conversion_20261128.public.json) · [全部表面组合和每半球结果](../../validation/space_conversion/surface_pairs_final_20261128.public.json)

### MNI152 T1 → fsLR32k 的分步骤比较

| 步骤 | 原软件（秒） | FNIT CPU（秒） | FNIT 选择 CUDA（秒） |
|---|---:|---:|---:|
| RF-ANTs 体积采样至 fsaverage7（双侧） | 1.54 | 0.51 | 0.60 |
| 由 fsaverage7 重采样至 fsLR32k（左） | 1.75 | 1.99 | 1.91 |
| 由 fsaverage7 重采样至 fsLR32k（右） | 2.00 | 1.87 | 1.83 |

第一步的原版时间含 CBIG 函数与 MAT 保存，其余两行含各自的 Workbench 进程。独立比较第一步的 fsaverage7 和第二步的 fsLR32k，两侧保存值的最大绝对差均为零。表中的步骤包含在上表端到端时间内。

### 修复前后的差异

旧版在 MNI152 → fsaverage4 时先投全密度再按面积降采样。真实 T1 左右半球分别有 2,562/2,562 个值与 CBIG 不同，最大绝对差分别为 3,441.70 和 3,101.93。新版直接按目标顶点采样，两个半球误差都为零。正向连续图按 CBIG 使用双精度坐标和插值，最后转为 float32；视野外连续值为 NaN，整数标签为背景 0。反向投影按 Workbench 的 `floor(voxel + 0.5)` 处理自定义网格边界。

下图展示 HCP 的 fsaverage5 平均顶点面积投到 MNI152 2 mm。中、下两行使用相同色标，分别显示旧版和本版相对 CBIG 的绝对误差。另一幅脑图展示 Schaefer 100 区从 fsLR32k 到 fsaverage5 后的双半球分区。[绘图与复现步骤](../../validation/space_conversion/README.md)

![fsaverage5 到 MNI152 的原版与修复前后误差](assets/fsaverage5_mni_comparison.png)

![Schaefer 分区从 fsLR32k 到 fsaverage5 的双侧结果](assets/schaefer_32k_to_fsaverage5.png)


## 6. 最近版本和 benchmark

| 日期 | 变更 | 验证 |
|---|---|---|
| 2026-11-28 | 公共 Python / CLI 接受 fsaverage4–7；修复低密度正反向、连续值插值、半体素舍入与标签表 | 本页第 5 节列出原版、修复前后、CPU 和 CUDA 的真实数据结果。 |
| 2026-10-04，CLI 更新 | 纯 CPU 表面路径延迟加载 Torch/SciPy；在显式总预算下复用双半球并行 | 1/8 线程实际 CLI 预热+三次配对；双半球每次逐值一致；21 项真实输入输出门槛全部通过，Numba 设置恢复。1 线程 CLI 速度目标仍未达。 |
| 2026-10-04，CPU 融合版 | 回体积合并掩膜、顶点查表和赋值；修复整数参考图量化连续输出；添加原版 CBIG/Workbench 适配器 | 10 个主例预算组合和 20 个功能变体；默认与 2 mm 反向、标签、纯表面逐值相同；0.5 mm 扩展取整差异已完整定位。 |
| 2026-09-29 | RF-ANTs 正反向、HCP 面积校正、多密度 API | 当时的 WSL 实际模板/沟深图及内部计时保留于[历史验证记录](../../validation/space_conversion/README.md)。 |

## 7. 参考文献、原软件和资源

源码位置：[FNIT 公共接口与 CLI](../../src/fnit/space_conversion.py)、[CPU 数值实现](../../src/fnit/_space_conversion_cpu.py)。原 MATLAB 函数位于下列 CBIG `Wu2017_RegistrationFusion` 项目目录；表面转换使用 Workbench `-metric-resample/-label-resample`。

1. Wu J, et al. Accurate nonlinear mapping between MNI volumetric and FreeSurfer surface coordinate systems. *Human Brain Mapping* 39:3793–3808, 2018. [DOI](https://doi.org/10.1002/hbm.24213)；[CBIG RF-ANTs 原代码与映射](https://github.com/ThomasYeoLab/CBIG/tree/v0.18.1-Update_stable_project_unit_test/stable_projects/registration/Wu2017_RegistrationFusion)。
2. Coalson TS, Van Essen DC, Glasser MF. Resampling between FreeSurfer and HCP fsLR spaces, 2017. [HCP 官方操作说明](https://wiki.humanconnectome.org/docs/assets/Resampling-FreeSurfer-HCP_5_8.pdf)；[HCPpipelines 模板资产](https://github.com/Washington-University/HCPpipelines/tree/f8cac6892f88bdf889d644711ff038198eb81533/global/templates/standard_mesh_atlases/resample_fsaverage)。
3. Glasser MF, et al. The minimal preprocessing pipelines for the Human Connectome Project. *NeuroImage* 80:105–124, 2013. [DOI](https://doi.org/10.1016/j.neuroimage.2013.04.127)；[Connectome Workbench 原代码](https://github.com/Washington-University/workbench)。

4. Desikan RS, et al. An automated labeling system for subdividing the human cerebral cortex on MRI scans into gyral based regions of interest. *NeuroImage* 31, 2006. [DOI](https://doi.org/10.1016/j.neuroimage.2006.01.021)
5. Schaefer A, et al. Local-global parcellation of the human cerebral cortex from intrinsic functional connectivity MRI. *Cerebral Cortex* 28, 2018. [DOI](https://doi.org/10.1093/cercor/bhx179)

| 资源 | 用途 | 官方来源 | 大小 | SHA-256 | 许可与获取方式 |
|---|---|---|---|---|---|
| CBIG RF-ANTs正反向映射和皮层mask（4文件） | MNI152↔fsaverage | [CBIG固定tag](https://github.com/ThomasYeoLab/CBIG/tree/v0.18.1-Update_stable_project_unit_test/stable_projects/registration/Wu2017_RegistrationFusion) | [发布目录](../../src/fnit/_release_asset_catalog.json) | [逐文件固定SHA](../../src/fnit/space_assets.py) | 按CBIG资源许可；已发布项优先Release，保留固定作者来源回退。 |
| HCP2017球面和平均面积（34文件） | fsaverage↔fsLR/密度转换 | [固定HCP文件](https://github.com/Washington-University/HCPpipelines/tree/f8cac6892f88bdf889d644711ff038198eb81533/global/templates/standard_mesh_atlases) | [发布目录](../../src/fnit/_release_asset_catalog.json) | [逐文件固定SHA](../../src/fnit/space_assets.py) | 按固定HCP许可；已发布项优先Release，保留固定作者来源回退。 |

本页安装器校验全部固定SHA-256；命中发布目录的文件同时核验大小。完整安装步骤、许可和仍需原作者来源的例外见[统一安装说明](../ASSETS.md)。

[完整历史说明与调试证据](../../validation/space_conversion/readme_archive_20261005.md) · [返回主页](../../README.md)

<!-- 旧版文档锚点兼容 -->
<a id="1-安装和模板文件"></a> <a id="2-python-调用输入和输出"></a> <a id="输入和输出结构"></a> <a id="3-命令行调用"></a> <a id="4-原软件调用"></a> <a id="5-最新官方对照耗时和脑图2026-10-04"></a> <a id="完整进程配对"></a> <a id="本次优化后的实际表面-cli"></a> <a id="当前源码的-h100-检查"></a> <a id="内部调用和分步骤时间"></a> <a id="其余-20-个功能变体"></a> <a id="自定义-05-mm-网格的取整合同"></a> <a id="公开模板脑图"></a> <a id="功能范围和复现"></a> <a id="6-最近更新和-benchmark-记录"></a> <a id="7-参考文献和原实现代码库"></a>
