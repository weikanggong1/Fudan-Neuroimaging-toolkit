# 四套皮层分区的 TH3 灰质体积

## 功能

`roi_th3_gray_volume` 按皮层顶点所属分区汇总已有的 TH3 灰质体积图，输出每个区域的体积，单位 mm³。TH3 以白质面和软脑膜面的对应三角形组成棱柱，将棱柱分成三个四面体，体积按顶点分摊。已有的 `roi_gray_volume` 仍按三角形平均厚度与内外面面积计算。

## Python 调用

```python
from pathlib import Path
from fnit.recon_all.surface_roi_gpu import roi_th3_gray_volume

# 重建目录下应有 surf 和 label 两个子目录。
def left_gray_volume(reconstruction: Path) -> dict[str, float]:
    return roi_th3_gray_volume(
        vertex_volume=reconstruction / "surf/lh.volume",
        annotation=reconstruction / "label/lh.aparc.annot",
        cortex_label=reconstruction / "label/lh.cortex.label",
        device="cuda:0",
    )
```

| 参数 | 含义 |
| --- | --- |
| `vertex_volume` | 同一半球的 `.volume` 文件，N 个顶点的非负有限灰质体积，单位 mm³ |
| `annotation` | 同序 `.annot` 分区文件，标签索引和名称来自注释表 |
| `cortex_label` | 同一半球的 `.cortex.label`，只汇总皮层内顶点 |
| `device` | 计算设备，默认 `cuda:0` |
| `cache` | 可选的同设备 `SurfaceStatsCache`，多图谱读取可复用文件 |

返回 `{分区名: 体积}`。空分区、未知区、胼胝体和内侧壁不参与汇总。函数保留小数，按原版统计表核对时才对每区总量取整。输入文件必须来自同一重建与同一半球。长度一致不能证明顶点的解剖对应关系。

## 命令行

从已经核验的重建目录读取同侧文件。命令行仅依赖 FNIT 运行环境，参数与 Python 对应。额外的 `--output` 指定一个新 CSV 文件，已有文件不会覆盖。两列为 `region` 和 `gray_volume_mm3`，保留未取整的数值。

```bash
reconstruction=/data/reconstruction
python -m fnit.recon_all.th3 \
  --vertex-volume "$reconstruction/surf/lh.volume" \
  --annotation "$reconstruction/label/lh.aparc.annot" \
  --cortex-label "$reconstruction/label/lh.cortex.label" \
  --device cuda:0 --output left_gray_volume.csv
```

## 原软件和验证命令

参考使用 FreeSurfer 7.1.1 的 [mris_anatomical_stats](https://surfer.nmr.mgh.harvard.edu/fswiki/mris_anatomical_stats)。独立参考环境只使用网格副本和所属分区。参考和原生环境相互隔离。原版命令在副本的 `surf` 目录执行，以下变量仅为本地占位符，`SUBJECTS_DIR` 指向专用参考根目录，`subject` 是当前副本的目录名。

```bash
# 独立参考环境。每个半球分别运行四次，BA 使用其原有的注释选项。
for hemi in lh rh; do
  for atlas in aparc aparc.DKTatlas aparc.a2009s BA_exvivo; do
    mask=(-cortex "../label/$hemi.cortex.label")
    if [[ $atlas == BA_exvivo ]]; then mask=(); fi
    mris_anatomical_stats -th3 -mgz "${mask[@]}" \
      -f "../stats/$hemi.$atlas.stats" -b \
      -a "../label/$hemi.$atlas.annot" -c "../label/$hemi.$atlas.ctab" \
      "$subject" "$hemi" white
  done
done
```

```bash
# FNIT 环境。两个变量指向本地输入根目录，命令只将汇总 JSON 写到标准输出。
python validation/recon_all/verify_th3.py --native "$native_root" --reference "$reference_root" --device cuda:0
```

- `--native` 下每例是独立目录，内含 `recon`，保留该次原生重建的 `surf`、`label`、`mri` 和 `stats`。
- `--reference` 下每例与原生目录同名，直接含 `surf`、`label`、`mri` 和原软件独立生成的 `stats`。如在该例目录另存 `半球.图谱.time.json`，包含数值 `status` 和 `seconds`，且 80 个调用的退出码均为零，可汇总原版耗时。
- `--device` 指定 CUDA 设备。脚本先核对两边网格及关联输入摘要，再按半球、图谱和区域名称配对。输出包含区域数、MAE、最大绝对差、整数完全一致的数量与比例，以及总耗时和单例耗时中位数。该脚本只比较已有文件，不调用外部软件。

## 同输入验证

使用 [OpenNeuro ds000114](https://openneuro.org/datasets/ds000114) 的十例真实 T1 重建网格，每例汇总双侧 DK 68 区、DKT 62 区、Destrieux 148 区和 BA 28 区。图谱之间覆盖范围重叠。测试环境为 NVIDIA H100 PCIe 和 FreeSurfer 7.1.1。比较单位为区域，误差以原软件整数列 `GrayVol` 为基准。这里验证的是给定网格上的末端统计，未比较不同软件重建几何的准确性。

| 图谱 | 区域数 | 旧表 MAE mm³ | 旧表整数吻合 | TH3 MAE mm³ | TH3 整数吻合 |
| --- | ---: | ---: | ---: | ---: | ---: |
| DK | 680 | 46.2324 | 8 (1.18%) | 0.0000 | 680 (100.00%) |
| DKT | 620 | 49.6548 | 7 (1.13%) | 0.0000 | 620 (100.00%) |
| Destrieux | 1480 | 31.1284 | 11 (0.74%) | 0.0000 | 1480 (100.00%) |
| BA | 280 | 55.8393 | 4 (1.43%) | 0.0000 | 280 (100.00%) |
| 合计 | 3060 | 40.4997 | 30 (0.98%) | 0.0000 | 3060 (100.00%) |

| 阶段 | 十例合计 s | 单例中位数 s |
| --- | ---: | ---: |
| 读取旧分区表 | 0.0282 | 0.0027 |
| 按旧公式重算并汇总 | 1.5855 | 0.1472 |
| 按 TH3 顶点图汇总 | 1.1397 | 0.1130 |
| 独立原版统计命令 | 1265.4535 | 126.1328 |

旧表读取只包含读取与解析，旧公式重算包括白质面、软脑膜面和厚度图。TH3 汇总复用已有顶点体积图。原版每例 8 个独立命令还计算面积、曲率等列，包含进程启动和文件读取。各阶段计时范围不同，不能据此计算端到端加速比。

## 更新与来源

本次增加独立的 TH3 汇总函数。旧公式和既有输出保持原状。原生体积图可由 `vertex_th3_volume` 产生。原软件实现见 [FreeSurfer 7.1.1 源码](https://github.com/freesurfer/freesurfer/blob/v7.1.1/mris_anatomical_stats/mris_anatomical_stats.cpp)。区域定义和体积算法应与所需的原软件版本及选项匹配。


- [验证程序](../../validation/recon_all/verify_th3.py) 只接收已有的同网格文件和统计表。汇总时间包括读取、GPU 汇总及结果回传。
- [Fischl 等，2004，皮层自动分区](https://doi.org/10.1093/cercor/bhg087)。
