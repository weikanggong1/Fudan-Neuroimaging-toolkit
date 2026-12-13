# CUDA 组织、白质分区和全脑体积统计

[当前扩展模式](MESH_EXTENDED.md)对三例从 T1w 开始重新生成网格和体积，再对照 23 份统计文件。下文的 v6 单步试验保留用于说明强度来源及缺少上游数据的影响。

## 1. 功能和计算流程

`run_stats` 从 FNIT 已生成的分割、构像强度图和皮层表面计算三张统计表。它沿用[现有 FNIT 体积与强度统计](SEGMENTATION_STATS.md)的标签选择和部分容积规则，用 PyTorch CUDA 处理邻域、分区和三角面，不调用外部重建程序。NiBabel 负责影像和表面读写。

```mermaid
flowchart LR
    A[aseg 和 wmparc] --> D[标签体素数和强度统计]
    B[选择 norm、brain 或 orig] --> D
    D --> E[边界标签筛选和局部组织强度]
    E --> F[部分容积校正]
    C[左右白质面和软脑膜面] --> G[封闭曲面体积]
    A --> H[全脑与各组织体积]
    G --> H
    F --> I[aseg.stats 与 wmparc.stats]
    H --> I
    H --> J[brainvol.stats]
```

**分区体积。** 先找六邻域内有标签变化的体素。对每个边界点，候选组织来自 3×3×3 邻域，每个候选的局部强度均值来自 15×15×15 邻域。GPU 先按标签限定计算范围，再沿三个轴分别求和。若当前强度处在所属组织和另一候选的均值之间，取局部数量最多的合格候选，数量相同优先取编号小者。所属组织的体积分数为 `(当前强度 − 候选均值) / (所属均值 − 候选均值)`，剩余分数只计入直接相邻的候选组织。分数采用 float32，汇总采用 float64，原有 CPU 实现逐点顺序累加 float32。

**全脑体积。** 由每个三角面的面积、中心和单位法线求封闭面体积，每侧软脑膜面所围体积减去白质面所围体积得到皮层灰质体积。皮层下灰质、小脑、脑室、脉络丛及白质按 `aseg` 标签计数并乘体素体积。胼胝体体积按左右各半计入。该算法需要封闭、方向一致的表面。计算出体积并不能证明网格没有自相交。

## 2. Python 调用、输入和输出

```python
from pathlib import Path
from fnit.recon_all.mesh_stats_gpu import run_stats

statistics_report = run_stats(
    root=Path("/data/fnit/sub-06"),             # 已生成标签和表面的 FNIT 被试
    device="cuda:0",                            # 当前进程可见的目标设备
    weights_dir=Path("/data/fnit/weights"),     # 含两份已核验的统计标签表
)
print(statistics_report["intensity_source"], statistics_report["omitted_measures"])
```

| 参数 | 用途 |
| --- | --- |
| `root` | 必填，被试根目录。读取下表中的文件，写入其 `stats/` 子目录，会替换同名结果。独立参考应保存在另一目录。 |
| `device` | 必填，显式逻辑设备号 `cuda:N`。输入缺失、空间不一致或 CUDA 计算失败时抛出异常。 |
| `weights_dir` | 仅限关键字，默认 `None` 时读取 `FNIT_WEIGHTS_DIR`。按 FNIT [资源清单](../../src/fnit/recon_all/assets.py)校验 `ASegStatsLUT.txt` 和 `WMParcStatsLUT.txt` 的文件大小及 SHA-256。 |

| 被试目录中的输入 | 格式与处理方式 |
| --- | --- |
| `mri/aseg.mgz`、`mri/wmparc.mgz` | 同一构像网格的三维非负整数标签，支持当前 DK 编码 0 至 5002。体素体积来自 `aseg` 头部前三个体素尺寸的乘积。 |
| `mri/norm.mgz`、`mri/brain.mgz`、`mri/orig.mgz` | 至少存在一份，按列出的顺序选用第一份，要求与标签同网格、数值有限。文件名写入报告、强度列名和输入记录。构像原图与归一化图的强度标度不同，会影响部分容积校正。 |
| `surf/lh.white`、`surf/rh.white`、`surf/lh.pial`、`surf/rh.pial` | 四张 FreeSurfer 格式的三角面，顶点为表面 RAS 毫米坐标。 |
| `mri/brainmask.mgz` | 可选，值大于 0 的体素用于计算 `MaskVol`。不从其他图推测缺失的脑掩膜。 |
| `mri/transforms/talairach.xfm` | 可选，读取线性变换估计 `eTIV` 和相关比值。若含未指定半球的标签 77，还用该变换分配左右白质低信号灶。变换缺失且有标签 77 时，只报告双侧白质总体积。 |
| `stats/synthseg.tiv.dat` | 可选，读取首个数值，作为 SynthSeg 的 `sTIV`，单位 mm³，独立于 `eTIV`。 |

| 输出 | 内容 |
| --- | --- |
| `stats/aseg.stats` | 标签表中不超过当前最大标签的正编号，排除大脑皮层和白质 2、3、41、42。保留缺失组织的零行。 |
| `stats/wmparc.stats` | 白质分区标签表中的非空脑区。 |
| `stats/brainvol.stats` | 当前输入实际支持的全脑测量，以 `# Measure` 行写出。缺少 `MaskVol` 等字段时，要求全部 16 项的原版 FNIT 读取器会拒绝该表。 |

前两表每行依次为序号、标签、硬分割体素数、部分容积校正后的体积（mm³）、结构名、强度均值、样本标准差、最小值、最大值和极差。单体素区的标准差为 0。强度列按来源标为 `norm`、`brain` 或 `orig`。体积保留一位小数，强度保留四位小数。

返回的 JSON 兼容字典中，`tables` 记录总行数和非空行数，`brainvol` 与 `additional_measures` 是全局统计，`surface_signed_mm3` 保存各面带符号的体积，`timings` 是分步骤时间，`total_seconds` 含读写，`outputs` 是相对路径，`omitted_measures` 明确列出缺失项。[拓扑模块](MESH_TOPOLOGY_GPU.md)生成双侧 `surf/*.orig.nofix` 后，按三角网格的欧拉示性数计算 `lhSurfaceHoles`、`rhSurfaceHoles` 和 `SurfaceHoles`。缺少任一半球时，相应字段与总数列入缺失清单。没有缺失时状态为 `experimental`，有缺失时为 `experimental_partial`。

## 3. 命令行与离线对照

在主页 Conda 环境的仓库根目录执行。资源安装使用 FNIT 既有入口，只获取两份统计表。资源已具备时加 `--verify-only` 可仅做校验。

```bash
fnit-setup-recon-all-assets --dest /data/fnit/weights \
  --asset ASegStatsLUT.txt --asset WMParcStatsLUT.txt

PYTHONPATH=src python - <<'PY'
import json
from fnit.recon_all.mesh_stats_gpu import run_stats
report = run_stats("/data/fnit/sub-06", "cuda:0", weights_dir="/data/fnit/weights")
print(json.dumps(report, indent=2))
PY

PYTHONPATH=src python tools/compare_mesh_stats.py \
  /data/fnit/sub-06 /data/reference/sub-06 /data/check/sub-06-stats.json \
  --weights-dir /data/fnit/weights
```

[对照脚本](../../tools/compare_mesh_stats.py)的三个位置参数分别为已完成的 FNIT 被试目录、同一幅 T1w 对应的独立 FreeSurfer 被试目录和新建的 JSON 文件。省略 `--weights-dir` 时只读双方统计表。传入此选项时，另用 FNIT 原有 CPU 代码对相同分割和相同强度图复算。报告保存表格哈希、两端强度来源、共同及缺失标签、逐区误差和全局指标。对照过程不参与重建或标签选择。

## 4. 原软件对应调用

在独立 FreeSurfer 环境生成参考。整例可运行 `recon-all -s sub-06 -i /data/sub-06_ses-test_T1w.nii.gz -all -openmp 4 -seed 1234`。在其已完成的被试目录中，统计表对应以下命令，`brainvol.stats` 为原软件的全局体积记录。

```bash
cd "$SUBJECTS_DIR/sub-06"
mri_segstats --seed 1234 --seg mri/aseg.mgz --sum stats/aseg.stats \
  --pv mri/norm.mgz --empty --brainmask mri/brainmask.mgz --brain-vol-from-seg \
  --excludeid 0 --excl-ctxgmwm --supratent --subcortgray \
  --in mri/norm.mgz --in-intensity-name norm --in-intensity-units MR \
  --etiv --stiv stats/synthseg.tiv.dat --surf-wm-vol --surf-ctx-vol --totalgray \
  --euler --ctab "$FREESURFER_HOME/ASegStatsLUT.txt" --subject sub-06
mri_segstats --seed 1234 --seg mri/wmparc.mgz --sum stats/wmparc.stats \
  --pv mri/norm.mgz --excludeid 0 --brainmask mri/brainmask.mgz \
  --in mri/norm.mgz --in-intensity-name norm --in-intensity-units MR \
  --subject sub-06 --surf-wm-vol --ctab "$FREESURFER_HOME/WMParcStatsLUT.txt" \
  --etiv --stiv stats/synthseg.tiv.dat
```

## 5. 真实 T1w 结果与误差来源

### 单独核验统计计算

采用 [OpenNeuro ds000114](https://openneuro.org/datasets/ds000114/versions/1.0.2) 的 sub-06、ses-test。固定 v6 已生成的标签和表面，使用同一份 `orig.mgz` 计算。CPU 对照为 FNIT 原有 `_statistics`，GPU 为单张 NVIDIA H200。每组测量一次。两端表格中 45 个组织标签和 70 个白质标签全部匹配，只有至少一端非空的区域进入误差统计。

| 项目 | aseg | wmparc |
| --- | ---: | ---: |
| 非空区域 / 匹配标签 | 33 / 45 | 70 / 70 |
| 体素数及五个强度字段相同的非空区域 | 33 / 33 | 70 / 70 |
| 体积在 0.1 mm³ 显示精度下相同 | 28 / 33 | 67 / 70 |
| 体积平均绝对误差，mm³ | 0.079 | 0.004 |
| 体积最大绝对误差，mm³ | 2.2 | 0.1 |
| FNIT CPU 原函数，秒 | 19.064 | 12.405 |
| CUDA 阶段含读取分割图，秒 | 0.574 | 0.241 |

另计全脑测量 0.082 秒。三表 API 首次调用共 **2.017 秒**，含校验、加载、计算和写盘，PyTorch 分配峰值约 0.585 GB。CPU 计时只含统计函数，可能含首次 Numba 编译，不能从单次观测推断稳定速度比。不同的浮点累加顺序保留了小量体积差异。

### 同一原始 T1w 的独立 FreeSurfer 8.2 对照

下表对照 FNIT v6 自产分割、表面和构像强度与原软件独立结果。原软件使用 `norm.mgz`，FNIT 这次选用 `orig.mgz`，因此误差包含强度处理和上游分区差异。每个标签等权，百分误差排除参考体积为零的区域。

| 指标 | aseg，33 区 | wmparc，70 区 |
| --- | ---: | ---: |
| 区域体积平均绝对误差，mm³ | 708.25 | 466.58 |
| 绝对百分误差中位数 | 0.257% | 7.248% |
| 平均绝对百分误差 | 1.044% | 10.354% |
| 最大体积差所在区域 | 脑脊液，24 | 右外侧枕叶白质，4011 |
| 最大绝对误差，mm³ | 22,410.2 | 2,242.4 |

脑脊液体积为 425,470.6 与 403,060.4 mm³，解释了组织表中绝大部分绝对误差。强度来源不同，无法单独将差值归因于部分容积算法。脑图与整例计时见[从原始 T1w 生成网格和分区](MESH_GPU.md)。此次统计为 v6 输出上的分步实验，原软件未提供同一环境下单独统计阶段的实测墙钟。

| 全脑指标 | FNIT，mm³ | FreeSurfer，mm³ | 绝对百分误差 |
| --- | ---: | ---: | ---: |
| BrainSegVol | 1,535,153.7 | 1,538,666.0 | 0.228% |
| BrainSegVolNotVent | 1,123,684.8 | 1,127,200.0 | 0.312% |
| CortexVol | 482,741.2 | 466,584.1 | 3.463% |
| CerebralWhiteMatterVol | 444,499.9 | 468,573.0 | 5.138% |
| TotalGrayVol | 657,800.2 | 641,492.1 | 2.542% |

`brainvol.stats` 在本例中得到 15/16 个全局指标，缺少 `MaskVol`。没有 Talairach 变换和修正前表面，因此未给出 `eTIV`、对应比值和孔数。单例同输入核验只支持这一例的算法对照。

## 6. 版本记录

- 2026-12-13，在 v6 已生成的独立网格结果上完成 CUDA 统计初版，加入部分容积校正、实际强度来源与缺失字段报告。
- 既有 CPU 版本和早期单体素方差修正见[分割统计记录](SEGMENTATION_STATS.md)。

## 7. 参考文献与实现

- Fischl B. FreeSurfer. *NeuroImage* 2012，[DOI](https://doi.org/10.1016/j.neuroimage.2012.01.021)。
- [原版 mri_segstats](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/mri_segstats/mri_segstats.cpp)和[固定 recon-all 流程](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/scripts/recon-all)。
- FNIT [CUDA 统计](../../src/fnit/recon_all/mesh_stats_gpu.py)、[全脑体积算法](../../src/fnit/recon_all/brain_volume_stats_python.py)、[组织区统计](../../src/fnit/recon_all/segstats_aseg_python.py)、[部分容积与白质区统计](../../src/fnit/recon_all/segstats_wmparc_python.py)。
