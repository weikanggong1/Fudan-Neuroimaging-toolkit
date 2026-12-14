# MNI152、fsaverage 与 fsLR 之间的空间转换

使用 `from fnit import FNIT_convert_space` 导入函数。先按**手中数据的空间**选行，再按**想得到的空间**选列。点击方向可直接复制完整的 Python 调用。

| 手中数据 ↓ / 目标 → | MNI152 体积 | fsaverage 表面 | fsLR 表面 |
|---|---|---|---|
| MNI152 体积 | — | [MNI152 → fsaverage](#mni-to-fsaverage) | [MNI152 → fsLR](#mni-to-fslr) |
| fsaverage 表面 | [fsaverage → MNI152](#fsaverage-to-mni) | 同空间可更换密度 | [fsaverage → fsLR](#fsaverage-to-fslr) |
| fsLR 表面 | [fsLR → MNI152](#fslr-to-mni) | [fsLR → fsaverage](#fslr-to-fsaverage) | 同空间可更换密度 |

## 1. 先确认输入空间与文件

`FNIT_convert_space` 转换已经位于标准空间的皮层连续数值图和整数分区图。体积与表面之间采用 CBIG RF-ANTs 的映射，fsaverage 与 fsLR 之间采用 HCP 2017 的球面和顶点面积。[FNIT 公共接口索引](../API_REFERENCE.md)

| 空间 | 传给 `source` 的文件 | 空间和密度的写法 |
|---|---|---|
| MNI152 | 一份已配准到 **FSL MNI152** 坐标的 `.nii` 或 `.nii.gz`。单帧形状为 `(X, Y, Z)`，多帧为 `(X, Y, Z, T)`。 | 写 `"MNI152"`，MNI 端省略密度。体素大小和方向从 NIfTI 仿射读取。 |
| fsaverage | 按 **(左半球路径, 右半球路径)** 传入两份 GIFTI 顶点数值图。连续图常用 `.func.gii` 或 `.shape.gii`，分区图用 `.label.gii`。 | 直接写 `"fsaverage4"`、`"fsaverage5"`、`"fsaverage6"` 或 `"fsaverage7"`。编号已指定密度。 |
| fsLR | 同样传两份按左、右排列的 GIFTI。每侧文件均须覆盖该密度的完整网格。 | 空间写 `"fsLR"`。作为输入时另写 `source_density`，作为输出时另写 `target_density`。 |

| 模板名 | `fsaverage4` | `fsaverage5` | `fsaverage6` | `fsaverage7` |
|---|---:|---:|---:|---:|
| 对应密度 | `3k` | `10k` | `41k` | `164k` |
| 每半球顶点数 | 2,562 | 10,242 | 40,962 | 163,842 |

fsLR 的 `"32k"`、`"59k"`、`"164k"` 分别有 **32,492、59,292、163,842** 个顶点/半球。fsaverage 和 fsLR 的 164k 网格顶点数相同，球面对应关系不同，请按数据来源指定空间。表面输入的每帧是一个一维 GIFTI 数据数组，两侧帧数相同。手中若是 CIFTI，请先按左右皮层分别导出到完整网格；`.surf.gii` 几何文件用于描述网格，待转换的数据应是各顶点的数值或标签。

### 准备转换资源

在已安装 FNIT 的环境执行一次下列命令。后面每段示例的 `assets_dir` 都指向这个目录。经过 fsLR 的示例需要环境中能运行 `wb_command`，fsaverage4 回投体积也需要它。

```bash
fnit-setup-space-assets --output-dir /data/fnit_space_assets
```

安装器优先下载 FNIT 固定 Release 的资源，并校验大小和 SHA-256。CBIG 的映射在 `rf_ants/` 下，HCP 球面和顶点面积在 `hcp_2017/` 下。fsaverage5/6 回体积另用随软件安装的 7,625 字节几何选择表，记录原版公开球面对最近顶点的选择，SHA-256 为 `2dc4162ba6453674c3a738869e59239fb08f451ee1c91d6ccaec1902bd65d84c`。两侧球面分别重建并核对。[重建脚本](../../validation/space_conversion/build_mesh_neighbors.py) · [第三方许可说明](../../THIRD_PARTY_NOTICES.md)

<a id="2-python-调用"></a>

## 2. 六个方向的 Python 调用

下面每段代码都能独立使用。示例中的 `L.func.gii` 和 `R.func.gii` 代表你已有的左右半球图，可直接填写它们原有的文件名。将 `/data/...` 替换为自己的路径。例中统一使用单帧连续图、`device="cpu"`；每个方向写入单独的输出目录，函数会创建目录。**目标为表面时解包成左、右两个路径，目标为体积时接收一个路径。**

<a id="mni-to-fsaverage"></a>

### 2.1 MNI152 → fsaverage6

把标准空间体素值取到 fsaverage6 的皮层顶点。例如，下面把一张 2 mm 的 FSL MNI152 T1 模板投到表面；换成同一空间的统计图可得到相应的顶点统计量。

```python
from fnit import FNIT_convert_space

mni_volume_path = "/data/MNI152_T1_2mm.nii.gz"  # 已配准的输入体积

output_left_fsaverage6_path, output_right_fsaverage6_path = FNIT_convert_space(
    source=mni_volume_path,
    source_space="MNI152",
    target_space="fsaverage6",
    assets_dir="/data/fnit_space_assets",
    output_dir="/data/out/mni-to-fsaverage",
    device="cpu",
    label=False,
)
```

**返回结果**　左右半球各一份 GIFTI，每侧 40,962 个顶点。输出文件为 `L.fsaverage.41k.func.gii` 和 `R.fsaverage.41k.func.gii`。要得到 fsaverage5，把 `target_space` 改为 `"fsaverage5"`，每侧输出 10,242 个顶点。[对应命令行](#cli-mni-to-fsaverage)

<a id="fsaverage-to-mni"></a>

### 2.2 fsaverage6 → MNI152

把左右两张 fsaverage6 表面图投回 MNI152 皮层体素。两份 GIFTI 是待投影的数值；这里的 T1 模板只提供输出网格。fsaverage5/6 先按 CBIG 的最近顶点规则升至全密度，再由 FNIT 按 RF-ANTs 顶点表回投。fsaverage7 可直接回投。fsaverage4 先经 Workbench 按面积升至全密度，再走相同的回投步骤。

```python
from fnit import FNIT_convert_space

left_fsaverage6_path = "/data/fsaverage6/L.func.gii"  # 左半球顶点值
right_fsaverage6_path = "/data/fsaverage6/R.func.gii"  # 右半球顶点值
mni_reference_path = "/data/MNI152_T1_2mm.nii.gz"  # 决定输出的网格与仿射

output_mni_path = FNIT_convert_space(
    source=(left_fsaverage6_path, right_fsaverage6_path),
    source_space="fsaverage6",
    target_space="MNI152",
    reference=mni_reference_path,
    assets_dir="/data/fnit_space_assets",
    output_dir="/data/out/fsaverage-to-mni",
    device="cpu",
    label=False,
)
```

**返回结果**　一个皮层 NIfTI。输出文件为 `space-MNI152_cortex.nii.gz`。使用例中 FSL 2 mm 模板时，单帧形状为 `(91, 109, 91)`，掩膜外为零。换用 fsaverage4、5 或 7 输入时，同时更换左右文件和 `source_space`。[对应命令行](#cli-fsaverage-to-mni)

<a id="mni-to-fslr"></a>

### 2.3 MNI152 → fsLR32k

从一张 MNI152 NIfTI 生成 fsLR32k 双侧图。函数先采样到全密度 fsaverage，再按 HCP 球面映射到 fsLR，一次调用即可完成。

```python
from fnit import FNIT_convert_space

mni_volume_path = "/data/MNI152_T1_2mm.nii.gz"  # 已配准的输入体积

output_left_fslr32k_path, output_right_fslr32k_path = FNIT_convert_space(
    source=mni_volume_path,
    source_space="MNI152",
    target_space="fsLR",
    target_density="32k",
    assets_dir="/data/fnit_space_assets",
    output_dir="/data/out/mni-to-fslr",
    device="cpu",
    label=False,
)
```

**返回结果**　左右半球各一份 GIFTI，每侧 32,492 个顶点。输出文件为 `L.fsLR.32k.func.gii` 和 `R.fsLR.32k.func.gii`。要输出 fsLR59k 或 fsLR164k，只需将 `target_density` 改成 `"59k"` 或 `"164k"` 并选用相应的输出目录。[对应命令行](#cli-mni-to-fslr)

<a id="fslr-to-mni"></a>

### 2.4 fsLR32k → MNI152

把 fsLR32k 的左右半球数值投到 2 mm MNI152 皮层网格。用 `source_density` 指明现有 GIFTI 的密度，用 `reference` 选择输出体素网格。FNIT 先把 fsLR 数据重采样到全密度 fsaverage，再按 CBIG 映射回投。

```python
from fnit import FNIT_convert_space

left_fslr32k_path = "/data/fsLR32k/L.func.gii"  # 左半球顶点值
right_fslr32k_path = "/data/fsLR32k/R.func.gii"  # 右半球顶点值
mni_reference_path = "/data/MNI152_T1_2mm.nii.gz"  # 决定输出的网格与仿射

output_mni_path = FNIT_convert_space(
    source=(left_fslr32k_path, right_fslr32k_path),
    source_space="fsLR",
    source_density="32k",
    target_space="MNI152",
    reference=mni_reference_path,
    assets_dir="/data/fnit_space_assets",
    output_dir="/data/out/fslr-to-mni",
    device="cpu",
    label=False,
)
```

**返回结果**　一个与参考模板形状、仿射相同的 NIfTI。输出文件为 `space-MNI152_cortex.nii.gz`。若省略 `reference`，输出改为 CBIG 默认的 `256 × 256 × 256`、1 mm 皮层网格。[对应命令行](#cli-fslr-to-mni)

<a id="fsaverage-to-fslr"></a>

### 2.5 fsaverage6 → fsLR32k

将 fsaverage6 上的左右半球数值重采样到 fsLR32k。源密度由 `fsaverage6` 指定，目标密度由 `target_density` 指定。整个转换在球面上完成。

```python
from fnit import FNIT_convert_space

left_fsaverage6_path = "/data/fsaverage6/L.func.gii"  # 左半球顶点值
right_fsaverage6_path = "/data/fsaverage6/R.func.gii"  # 右半球顶点值

output_left_fslr32k_path, output_right_fslr32k_path = FNIT_convert_space(
    source=(left_fsaverage6_path, right_fsaverage6_path),
    source_space="fsaverage6",
    target_space="fsLR",
    target_density="32k",
    assets_dir="/data/fnit_space_assets",
    output_dir="/data/out/fsaverage-to-fslr",
    device="cpu",
    label=False,
)
```

**返回结果**　左右半球分别从 40,962 个顶点变为 32,492 个顶点。输出文件为 `L.fsLR.32k.func.gii` 和 `R.fsLR.32k.func.gii`。例如，fsaverage5 → fsLR59k 使用两份 fsaverage5 输入、`source_space="fsaverage5"` 和 `target_density="59k"`。[对应命令行](#cli-fsaverage-to-fslr)

<a id="fslr-to-fsaverage"></a>

### 2.6 fsLR32k → fsaverage6

将两张 fsLR32k 表面图重采样到 fsaverage6。源端显式写 `source_density="32k"`，目标端直接写 FreeSurfer 模板名。

```python
from fnit import FNIT_convert_space

left_fslr32k_path = "/data/fsLR32k/L.func.gii"  # 左半球顶点值
right_fslr32k_path = "/data/fsLR32k/R.func.gii"  # 右半球顶点值

output_left_fsaverage6_path, output_right_fsaverage6_path = FNIT_convert_space(
    source=(left_fslr32k_path, right_fslr32k_path),
    source_space="fsLR",
    source_density="32k",
    target_space="fsaverage6",
    assets_dir="/data/fnit_space_assets",
    output_dir="/data/out/fslr-to-fsaverage",
    device="cpu",
    label=False,
)
```

**返回结果**　左右半球分别从 32,492 个顶点变为 40,962 个顶点。输出文件为 `L.fsaverage.41k.func.gii` 和 `R.fsaverage.41k.func.gii`。若目标是全密度 fsaverage，把 `target_space` 改为 `"fsaverage7"`，两侧各输出 163,842 个顶点。[对应命令行](#cli-fslr-to-fsaverage)

### 怎样改成自己的输入

- **分区或整数标签图**：在相应方向的调用中替换 `source` 为图谱，并把 `label=False` 改为 `label=True`。例如，Harvard–Oxford NIfTI → fsLR32k 直接使用第 2.3 节。输出为 `L.fsLR.32k.label.gii` 和 `R.fsLR.32k.label.gii`。体积采样按最近邻取值，球面重采样按每个标签的累计面积权重选取。编号须是绝对值不超过 2²⁴ 的有限整数。表面到表面的标签转换保留原 GIFTI 的标签名称和颜色；NIfTI 标签转出时按数值编号建表。
- **换一档表面密度**：`source_space="fsaverage6"` 等价于 `source_space="fsaverage", source_density="41k"`，目标端同理。单写 `"fsaverage"` 并省略密度时采用全密度 164k。改变源密度时也要换成该网格的输入文件。同一表面空间内换密度时，分别指定原网格和新网格，例如 `source_space="fsLR", source_density="32k", target_space="fsLR", target_density="59k"`。
- **多帧图**：调用方式相同。4D NIfTI 的第 4 维按顺序写为每半球的 GIFTI 帧。多帧表面回投体积得到 `(X, Y, Z, T)`；单帧体积为 `(X, Y, Z)`。连续图写成 float32，标签图写成 int32。
- **选择输出体素大小**：在第 2.2 或 2.4 节更换 `reference` 路径，输出沿用该文件的前三维和仿射。输入表面回投时只填充 CBIG 皮层掩膜。体积投到表面会合并皮层深度信息，来回转换不能恢复原体积。

### 函数参数

| 参数 | 何时填写 | 值与含义 |
|---|---|---|
| `source` | 必填 | MNI152 输入为一个 NIfTI 文件路径；表面输入为 `(left_path, right_path)` 两个 GIFTI 文件路径。接受字符串或 `Path`。 |
| `source_space`、`target_space` | 均必填 | 分别是输入和输出空间，取值见第 1 节。空间名忽略大小写，`"MNI"` 是 `"MNI152"` 的别名。体积间重采样请使用相应的体积重采样接口。 |
| `source_density`、`target_density` | 各自对应 fsLR 时必填 | fsLR 填 `"32k"`、`"59k"` 或 `"164k"`。编号 fsaverage 可省略；另给密度时必须与编号相符。MNI152 端省略。 |
| `output_dir` | 必填 | 存放本次转换结果的目录。文件名由目标空间决定；用不同目录区分输入图、方法或参考网格。 |
| `assets_dir` | 必填 | 第 1 节准备的映射资源根目录。 |
| `reference` | 输出 MNI152 时可选 | 已在 FSL MNI152 坐标系下的参考 NIfTI 路径，仅读取其网格及仿射。省略时采用 CBIG 默认 1 mm 网格。 |
| `label` | 可选，默认 `False` | 连续图用 `False`；整数标签用 `True`。 |
| `device` | 可选，默认 `"cpu"` | 例如 `"cpu"` 或 `"cuda:0"`。CUDA 用于支持的体积步骤；HCP 球面重采样由 CPU Workbench 执行。 |
| `wb_command` | 可选，默认 `"wb_command"` | Python 可传 Workbench 可执行文件的完整路径。命令行从 `PATH` 查找它。 |

## 3. 命令行调用

六条命令与第 2 节逐一对应，输入、计算和文件名相同。每条命令独立运行，终端会打印输出路径。标签图在相应命令末尾加 `--label`。

<a id="cli-mni-to-fsaverage"></a>

### 3.1 MNI152 → fsaverage6

```bash
fnit-space-convert \
  --volume /data/MNI152_T1_2mm.nii.gz \
  --source-space MNI152 \
  --target-space fsaverage6 \
  --assets-dir /data/fnit_space_assets \
  --output-dir /data/out/mni-to-fsaverage --device cpu
```

<a id="cli-fsaverage-to-mni"></a>

### 3.2 fsaverage6 → MNI152

```bash
fnit-space-convert \
  --left /data/fsaverage6/L.func.gii --right /data/fsaverage6/R.func.gii \
  --source-space fsaverage6 \
  --target-space MNI152 \
  --reference /data/MNI152_T1_2mm.nii.gz \
  --assets-dir /data/fnit_space_assets \
  --output-dir /data/out/fsaverage-to-mni --device cpu
```

<a id="cli-mni-to-fslr"></a>

### 3.3 MNI152 → fsLR32k

```bash
fnit-space-convert \
  --volume /data/MNI152_T1_2mm.nii.gz \
  --source-space MNI152 \
  --target-space fsLR --target-density 32k \
  --assets-dir /data/fnit_space_assets \
  --output-dir /data/out/mni-to-fslr --device cpu
```

<a id="cli-fslr-to-mni"></a>

### 3.4 fsLR32k → MNI152

```bash
fnit-space-convert \
  --left /data/fsLR32k/L.func.gii --right /data/fsLR32k/R.func.gii \
  --source-space fsLR --source-density 32k \
  --target-space MNI152 \
  --reference /data/MNI152_T1_2mm.nii.gz \
  --assets-dir /data/fnit_space_assets \
  --output-dir /data/out/fslr-to-mni --device cpu
```

<a id="cli-fsaverage-to-fslr"></a>

### 3.5 fsaverage6 → fsLR32k

```bash
fnit-space-convert \
  --left /data/fsaverage6/L.func.gii --right /data/fsaverage6/R.func.gii \
  --source-space fsaverage6 \
  --target-space fsLR --target-density 32k \
  --assets-dir /data/fnit_space_assets \
  --output-dir /data/out/fsaverage-to-fslr --device cpu
```

<a id="cli-fslr-to-fsaverage"></a>

### 3.6 fsLR32k → fsaverage6

```bash
fnit-space-convert \
  --left /data/fsLR32k/L.func.gii --right /data/fsLR32k/R.func.gii \
  --source-space fsLR --source-density 32k \
  --target-space fsaverage6 \
  --assets-dir /data/fnit_space_assets \
  --output-dir /data/out/fslr-to-fsaverage --device cpu
```

纯表面 CPU 转换时，可用 `OMP_NUM_THREADS=8 fnit-space-convert ...` 限定总线程数。8 线程可按左右半球分为 4+4，1 线程时两侧依次执行。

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

**2026-12-14**　[十人 CBIG MATLAB 原函数对照](../../validation/standard/expanded/cbig/README.md)覆盖 MNI152 灰质至 fsaverage7 的双侧投影。3,276,840 个顶点与原版双精度输出的 MAE 为 1.084 × 10⁻⁸，转换到 float32 后差异为零。包含文件写出时，同机原版、FNIT CPU、RTX 3060 单人中位数分别为 0.981、0.572、0.576 秒，逐人耗时比中位数分别为 1.715× 和 1.676×。另机 H200 归档用时 0.184 秒，只做数值核验。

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
| 2026-11-28，调用示例 | 为六个转换方向分别给出独立的 Python 和命令行示例 | 直接运行本文 6 段 Python 与 6 条 CLI。每种入口生成 10 个文件，共 2,099,074 个数值，与相同输入的 CBIG / Workbench 参考输出逐值相等；另核对了左右顺序、数据类型、形状及体积仿射。 |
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
