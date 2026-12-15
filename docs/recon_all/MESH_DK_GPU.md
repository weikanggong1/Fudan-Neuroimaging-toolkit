# 用个体解剖和群体图谱细化 DK 皮层分区

**2026-12-14** [新一轮十例配对及脑图](MESH_PRECISION_1214.md)。同一批 ds000030、ds000114 各 5 人，网格流程从 9 人通过质控提高到 10 人。新版命令行中位数 98.73 秒。旧版和新版都通过的 9 人中，低信号合并 Dice 从 0.4667 升至 0.6077，召回率下降。

**2026-12-14** 此前的[十人配对、原版耗时及逐脑区结果](MESH_DK68.md)。下文保留前版开发试验。

## 1. 功能和流程

[扩展重建](MESH_EXTENDED.md)在完成球面配准后细化 Desikan–Killiany（DK）分区。每侧有 34 个脑区。先用 T1w 网络结果生成初始标签，配准结合这些初始标签、表面折叠特征与个体平滑白质面的几何约束。最终分区再结合本人的皮层范围、曲率和群体图谱。重建不需要参考被试及其结果。

```mermaid
flowchart TD
    A[皮层带内六点采样与邻域投票] --> B[初始 DK 标签]
    B --> C[结合沟深和曲率做球面配准]
    C --> D[在配准球上查找固定 DK 图谱]
    E[解剖分割和预备白质面] --> F[皮层范围与内嗅区边界]
    G[平滑白质面曲率] --> H[结合先验 曲率与网络标签打分]
    B --> H
    D --> H
    F --> H
    H --> I[邻域概率更新和分区质控]
    I --> J[表面标签 体积标签 与 68 区统计]
```

皮层范围来自本次的 `aseg.presurf` 与 `white.preaparc`。对内嗅区白质标签 3201 和 4201，在每个顶点沿法向从 −1 到 0 mm 每隔 0.1 mm 采样。按扫描空间中法向的左右和上下方向，补回符合条件的环回（gyrus ambiens）顶点。

用 `smoothwm` 的平均曲率执行五轮一环平滑，在 ico7 读取图谱先验，在 ico4 读取曲率分类模型。曲率乘 0.9，模型方差增加 0.005。无效图谱得分设为 −5。图谱得分经 softmax 转为概率后在全网格上做五轮一环平均，取下限 0.00001 后转回对数。排除编号 0 和 4。网络标签及其同样平滑五轮的独热编码权重各为 0.325。

仅在皮层内有图谱支持或有效种子的顶点初始化概率。温度为 1.5，邻点概率和乘 0.9，保留前轮概率的 40%，同步更新八轮。此时非皮层点不发送消息，五邻点填充的自身编号不重复计权。无支持顶点收到有效消息后才参与，剩余未定点用同侧配准球最近的已分类位置补齐。最后沿用十轮二环众数更新，并重新施加皮层掩膜。两侧分别核对网格面片顺序、图谱色表、皮层覆盖范围和 34 区完整性。

## 2. Python 调用、输入和输出

在[主页 Conda 环境](../../README.md)中按[网格流程](MESH_EXTENDED.md)准备权重。固定 Release 的 `average` 目录须含两侧 `DKaparc.atlas.acfb40.noaparc.i12.2016-08-02.gcs`。左侧 18,842,086 字节，右侧 18,610,793 字节。入口依照[资源目录](../../src/fnit/recon_all/assets.py)逐项核验长度与 [SHA-256](../../validation/recon_all/optimizations/20261213_h200_dice/asset-sha256.json)。

```python
import json
from pathlib import Path
from fnit import FNIT_recon_all

reconstruction = FNIT_recon_all(
    t1=Path("/data/sub-06_ses-test_T1w.nii.gz"),  # 单帧三维结构像
    subject_dir=Path("/data/fnit/sub-06"),        # 空的被试输出目录
    assets_dir=Path("/data/mesh"),               # 外置网格及网络
    weights_dir=Path("/data/weights"),           # 固定模型、模板和群体图谱
    device="cuda:0",                             # 进程内带编号的 CUDA 设备
    threads=4,                                   # CPU 线程预算
)
mesh_report = json.loads(Path(reconstruction["mesh_report"]).read_text())
print(mesh_report["dk"]["lh"], mesh_report["dk"]["rh"])
print(reconstruction["mesh_stage_seconds"]["dk_parcellation"])
```

开发者可在 `register_spheres` 返回后调用 `classify_subject(root, weights, initial, geometry, names)`。各项输入都来自正在运行的被试和固定资源。

| 参数 | 内容 |
| --- | --- |
| `root` | 当前输出目录，含同网格的 256³、1 mm LIA `mri/aseg.presurf.mgz` 与 `entowm.mgz`，以及左右 `surf/H.white.preaparc`、`H.smoothwm`、`H.sphere.reg`。H 为 lh 或 rh。 |
| `weights` | 扩展图谱根目录，除两侧 GCS 外需 `lib/bem/ic7.tri` 与 `ic4.tri`。 |
| `initial` | 左、右两个 CUDA int64 向量，各长 163,842。0 表示未知，1–35 中排除 4。 |
| `geometry` | 左右各一份 `mesh_metrics_gpu.measure_surfaces(white, pial, faces)` 返回的字典。两层表面分别为 163842 × 3 CUDA FP32 tkReg RAS 毫米坐标，三角面为 327680 × 3 CUDA int64 顶点编号。复用其中的一环、二环和有效邻点掩膜。 |
| `names` | 网格色表的 36 项名称，按索引排序，与两侧 DK 群体图谱核对。 |

返回左右分类张量和报告。报告的 `cortex` 是皮层顶点数，`ga_additions` 是新增环回顶点数，`changed_vertices` 是相对初始种子的变化数，`parcels` 是检出的非零脑区数，`total_seconds` 是双侧分类秒数。调用方写入 `label/H.aparc.annot`、`label/H.cortex.label`、`stats/H.aparc.stats` 及 `mri/aparc+aseg.mgz`。统计行含顶点数、面积（mm²）、体积（mm³）、厚度（mm）和曲率。表面分类也用于白质分区和 DKT 分类。

## 3. 命令行调用

```bash
# 前两个位置参数为输入结构像与空输出目录，其余选项同 Python
FNIT_recon_all /data/sub-06_ses-test_T1w.nii.gz /data/fnit/sub-06 \
  --assets-dir /data/mesh --weights-dir /data/weights --device cuda:0 --threads 4
```

## 4. 对应原软件

```bash
# 仅为说明历史基准，独立的 FreeSurfer 8.2 环境
export SUBJECTS_DIR=/data/fs
recon-all -s sub-06 -i /data/sub-06_ses-test_T1w.nii.gz -all -openmp 4 -seed 1234
```

## 5. 三例实测

[OpenNeuro ds000114](https://openneuro.org/datasets/ds000114/versions/1.0.2) 的 sub-06、07、08 依次如下。表面分区在参考白质面的最近顶点上核对，左右分别计算宏 Dice 后平均。体积分区还含非皮层组织。

| 指标 | sub-06 | sub-07 | sub-08 |
| --- | ---: | ---: | ---: |
| v16 DK 表面宏 Dice | 0.88680 | 0.90546 | 0.89429 |
| v18 DK 表面宏 Dice | 0.91452 | 0.92260 | 0.91677 |
| v18 aparc+aseg 宏 Dice | 0.90852 | 0.91509 | 0.91356 |
| v18 图谱分类，秒 | 3.716 | 3.864 | 3.808 |
| v18 DK 统计与写出，秒 | 0.825 | 0.849 | 0.877 |
| 原版 mris_ca_label 各图谱合计，秒 | 66.60 | 57.97 | 68.14 |
| v18 单卡 H200 整例，秒 | 108.161 | 105.498 | 114.196 |
| 原版历史整例，秒 | 5735.36 | 6138.30 | 5839.09 |

FNIT 单列 DK 分类，原版命令合计包含多种图谱，不能直接计算加速倍数。三例都参与开发，独立泛化尚未验证。详见[每例脑图和分步比较](MESH_EXTENDED.md)。

![sub-06 原版与 FNIT 分区、表面和厚度比较](../../validation/recon_all/optimizations/20261213_h200_dice/06.png)

## 6. 版本记录

v16 采用 T1w 网络标签和邻域投票。v17 引入解剖范围、配准球先验及曲率模型。v18 保留此方法，修正了缺陷图遗漏分离区域的问题。相对 v16，三例 DK 表面宏 Dice 平均从 0.89551 提高到 0.91796。厚度与面积的偏差分别见[逐指标对比](../../validation/recon_all/optimizations/20261213_h200_dice/v16-v18.csv)。

## 7. 实现与参考文献

- Desikan RS 等. An automated labeling system for subdividing the human cerebral cortex on MRI scans into gyral based regions of interest. *NeuroImage*, 2006. [论文](https://doi.org/10.1016/j.neuroimage.2006.01.021)。
- [原版 mris_ca_label](https://github.com/freesurfer/freesurfer/tree/d932c45b7941662ea380a05efef580568b98d41a/mris_ca_label) · [FNIT 的 GCS 读取](../../src/fnit/recon_all/gcsa_initial.py) · [GPU 分类](../../src/fnit/recon_all/mesh_dk_gpu.py) · [GPU 单元与真实输入测试](../../tests/recon_all/test_mesh_dk_gpu.py)。
