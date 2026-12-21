# FNIT_recon_all 网格修复与皮层厚度

2026-12-21 · [调用与参数](README.md) · [完整组级数据](../../validation/recon_all/optimizations/20261221_thickness/summary.json) · [独立评分脚本](../../validation/recon_all/score_cortical_thickness.py)

**标准 10 人全部通过，9 次曾因相交失败的扫描全部完成。** 在标准组，更新前后得到相同的白质面、软脑膜面和配准球面。结合白质面顶点分布和 T1w 边界信号后，68 区皮层厚度相对 FreeSurfer 的平均绝对误差下降 3.18%。区域灰质体积的平均绝对误差升高 2.35%。

## 标准十人对照

使用 [OpenNeuro ds000114 v1.0.2](https://openneuro.org/datasets/ds000114/versions/1.0.2) 前 10 名被试的 ses-test 原始 T1w，每人一幅。每人从空目录分别运行[更新前的 main](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/commit/eb3d2a139c10edd050f3f1bc65ab1f2ca9638977)和本次版本。对照为独立运行的 FreeSurfer 8.2.0（d932c45）存档。逐例核实 T1w 的 SHA-256、版本、完成标志、分区和用时。参考目录只用于离线评分。

| 相对 FreeSurfer 的指标 | 更新前 | 本次 |
| --- | ---: | ---: |
| 完成重建并通过网格质控 | 10/10 | 10/10 |
| 68 区厚度均值，mm（参考 2.37669） | 2.39429 | 2.37902 |
| 厚度平均绝对误差 MAE，mm | 0.09361 | **0.09063** |
| 厚度均方根误差 RMSE，mm | 0.12592 | **0.12279** |
| 厚度平均偏差，mm | +0.01760 | **+0.00233** |
| 每人 68 区厚度的空间相关 r | 0.93723 | **0.94063** |
| 白质面双向最近顶点平均距离，mm | 0.38444 | 0.38444 |
| 软脑膜面双向最近顶点平均距离，mm | 0.44204 | 0.44204 |
| DK 68 区体积宏 Dice | 0.87858 | 0.87858 |
| aseg / aparc+aseg / wmparc / ribbon 宏 Dice | 0.99123 / 0.91823 / 0.90598 / 0.95630 | 0.99123 / 0.91823 / 0.90598 / 0.95630 |
| 区域白质面面积 MAE，mm² | 93.23 | 93.23 |
| 区域灰质体积 GrayVol MAE，mm³ | **314.79** | 322.17 |

每人按半球和区域名称匹配 Desikan–Killiany（DK）图谱左右各 34 个脑区。对每区用 FNIT 的 `ThickAvg` 减去参考值。取差值的绝对值均值、平方均值的平方根、差值均值，分别得到 MAE、RMSE 和偏差。Pearson r 比较同一人的两组 68 区厚度。先算每人指标，再等权平均。`GrayVol` 沿用三角面面积和厚度的计算公式，随厚度一起变化。本次其平均偏差从 −105.47 变为 −157.85 mm³。

10 人中，6 人厚度 MAE 降低，7 人 RMSE 降低，8 人空间相关提高。按人配对重采样 10,000 次（种子 1221），新版减旧版的 MAE 均值差为 −0.00298 mm，95% 百分位区间为 −0.00684 至 +0.00115 mm。区间包含零。8 人参与边界强度与局部邻域的选择，这 8 人的 MAE 从 0.09315 降至 0.09122 mm。其余 2 人从 0.09543 降至 0.08829 mm。十人结果用于版本复测，独立样本仍有限。

![十人双侧皮层的 FreeSurfer 与 FNIT 平均厚度、逐区绝对误差和误差变化](../../validation/recon_all/optimizations/20261221_thickness/thickness.png)

**图 1｜各区厚度及误差，单位为 mm。** 四行依次为左侧外面、左侧内面、右侧外面、右侧内面。前两列用同一色标表示 FreeSurfer 与 FNIT 的十人区域均值。第三列先算每人的区域绝对误差，再对十人平均。第四列用更新前的区域 MAE 减去本次 MAE，青色表示改善，橙红色表示误差增大。42 区改善、26 区变差。左侧前扣带回吻侧从 0.2385 降至 0.2082，右侧岛叶从 0.1782 升至 0.2083。图中按共同 ico7 顶点顺序平均十人的 FNIT 膨胀面，以各顶点出现最多的 DK 标签着色。灰色为分区外区域，阴影表示起伏。图上一个区域对应一个统计值。

表面比较先由各自的 `orig.mgz` 将表面坐标转换到扫描仪 RAS 毫米空间。对每一侧、每一层，分别从两套网格的每个顶点查找另一网格的最近顶点，再对方向和半球等权平均。该距离包含三角网格采样密度差异。双侧 `white`、`pial`、`sphere`、`sphere.reg` 和 `area` 的新旧文件在十人中逐一通过 SHA-256 一致性检查。体积 Dice 为 $2|A\cap B|/(|A|+|B|)$，去掉背景，对标签等权平均，仅见于一边的标签计零。

## 完整运行和分步时间

每一对 FNIT 重建在同一张 H200 上顺序运行，5 人先跑新版，5 人先跑更新前版本。使用 4 个 CPU 线程、FP32/TF32 和独立的 FP64 网格复核。新进程从 Python 启动计至退出，包括模型加载、116 份资源验证、261 项输出写入及验证，不计排队、下载或离线评分。未清空操作系统文件缓存。FreeSurfer 在此前的 CPU 四线程批次运行。以下为十人平均秒数，阶段范围按各自实现列出。

| 阶段 | FreeSurfer 日志阶段 | FreeSurfer | 更新前 | 本次 |
| --- | --- | ---: | ---: | ---: |
| 拓扑处理 | Fix Topology 中的 mris_fix_topology | 208.46 | 3.85 | 3.78 |
| 表面精修 | WhitePreAparc、WhiteSurfs、T1PialSurf | 824.26 | 2.26 | 1.95 |
| 球面配准 | Surf Reg | 378.32 | 2.91 | 2.81 |
| 双侧厚度，FNIT 含邻接表与边界校正 | thickness 中的 mris_place_surface | 41.01 | 1.78 | 1.51 |
| 输出后的独立网格复核 | 无单列对应项 | — | 10.35 | 8.64 |
| **完整命令** | **recon-all -all** | **3783.74** | **91.76** | **90.69** |

FreeSurfer 阶段取 `recon-all.log` 中相应 `FSTIME` 的双侧耗时。各阶段算法和边界有差异，厚度已计入形态学阶段。表中仅列部分步骤。按十人总用时计算，本次 FNIT 与 FreeSurfer 的时间比为 **1∶41.72**。完整命令中位数依次为 3981.41、94.84、91.70 秒。新旧 FNIT 每人平均相差 −1.07 秒，配对重采样 95% 区间为 −5.99 至 +3.58 秒。双侧厚度步骤十人均加快。新版峰值分配 15.30 GB，峰值保留 18.15 GB。

## ON-Harmony 2.0.1 补充测试

**网格失败复测。** 用同样两个 FNIT 版本从原始 T1w 重新处理 4 人的 9 次历史失败扫描。更新前 8 次因初始表面自交而退出，1 次在拟合校正前白质面时退出。本次 9/9 均完成，18 个半球通过网格质控，每次生成 261 项输出。以扫描为单位平均，用时 90.00 秒，厚度 MAE 为 0.11275 mm，空间相关为 0.94923，DK 宏 Dice 为 0.87997。白质面与软脑膜面的双向最近顶点平均距离分别为 0.37361 和 0.47476 mm。此组按失败记录选取，不能据此估计未筛选人群的失败率。

**固定表面复测。** 另取未用于选择厚度参数的 10 名旅行被试，读取[已成功重建的历史版本](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/commit/5355afe06ce00da8ff6a264dc9912578ced53f4b)输出，固定几何、面积、分区和原始双向距离，只重算厚度校正和区域均值。每人取首个可配对扫描，MAE 从 0.22314 降到 0.11618 mm，10 人均降低。此处比较校正前后，未重新计时整条流程。

同一批 10 人合计 78 次可配对扫描，每人覆盖 3 至 6 个站点。先在同一人同一站点平均重复扫描，再计算区域误差并对站点、被试等权平均。厚度 MAE 从 0.23482 降到 0.11885 mm。对同一人同一区域的两个站点均值 $x,y$，相对差为 $200|x-y|/(x+y)$，单位为 %。对所有区域和站点对平均，再对人等权平均。相对差从 2.45% 降至 2.17%，FreeSurfer 为 2.98%。该指标衡量站点间波动，不能单独判断解剖准确性。

## 从 T1w 到皮层厚度

[重建入口、数据格式与全部参数](README.md#python)保持不变。对单次三维 T1w，使用一个空的输出目录。网络权重和图谱用 `weights_dir`，网格模型和几何模板用 `assets_dir`。已有资源仍按原清单校验。

```mermaid
flowchart LR
    A[原始 T1w] --> B[构像、分割和初始表面]
    B --> C{局部相交或拟合翻转}
    C -->|有| D[限制位移并局部回退]
    C -->|无| E[白质面和软脑膜面精修]
    D --> E
    E --> F[双向距离、局部面积和 T1w 信号]
    F --> G[顶点厚度及区域统计]
    G --> H[全半球几何检查和文件校验]
```

```python
from pathlib import Path
import nibabel as nib
from fnit import FNIT_recon_all

subject_dir = Path("/data/fnit/sub-06")
reconstruction_report = FNIT_recon_all(
    t1=Path("/data/sub-06_ses-test_T1w.nii.gz"),  # 单帧三维结构像
    subject_dir=subject_dir,                      # 独立空目录
    weights_dir=Path("/data/weights"),            # 网络权重和图谱
    assets_dir=Path("/data/mesh"),                # 表面模型及几何模板
    device="cuda:0",                              # 一张可见显卡
    threads=4,                                    # CPU 线程数
)
assert reconstruction_report["mesh_validation"]["status"] == "passed"
left_thickness_mm = nib.freesurfer.read_morph_data(subject_dir / "surf/lh.thickness")
print(left_thickness_mm.shape)  # (163842,)
```

### 网格修复

1. 初始表面自交时，在缺陷周围平滑。每次更新相对修复起点的位移上限为 1.45 mm，验收限值保留 1.5 mm。白质面拟合完成第 20 次回退后先检查结果，必要时最多再回退 6 次。新增回退最多涉及 2% 的顶点。
2. 若分离两层表面后仍有局部相交，检查分离后的局部修复结果。局部几何不合格时，可从分离前的坐标重试。每次修复相对该次输入限制在 2 mm、2% 顶点以内。用三角面有向面积约束原缺陷外的面片，按固定顺序合并共享顶点的修正量。
3. 全半球复查白质面与软脑膜面的自交和两面之间的双向相交。输出后独立检查每侧的 163,842 个顶点、327,680 个三角面、面序、闭合边、有限坐标和 Euler 特征数 2。任一检查不通过即报告失败。无向边用一对有序端点组成的 64 位整数计数，减少排序开销。

### 厚度计算

在同一侧网格上搜索最多 20 跳，借助软脑膜面法线筛选方向，取白质面到软脑膜面及反向距离的均值 $t$，每个方向最多 5 mm。GPU 复用已访问顶点的标记，每一批使用独立序号，维持原来的邻域顺序。以下步骤仅在常规 T1w 重建中使用。

- 沿白质面外法线在 −0.5、0、+0.5 mm 采样白质面拟合用的归一化影像，得到 $I_-$、$I_0$、$I_+$。当 $I_- - I_+ > 4$、$0 < I_- \leq 125$、$I_+ > 0$、$45 < I_0 < 115$ 且 $t > 1$ mm 时保留该采样。
- 以半球内有效 $I_0$ 的中位数 $m$ 和斜率 $g=I_- - I_+$ 估算边界位移。位移为 $(I_0-\min(m,80))g/(g^2+28^2)$，限制在 ±0.32 mm。中位数从 75 到 80 时，信号项的权重从 0 线性升到 1，区间外取相应端点。以上常数适用于 FNIT 内部归一化标度。
- 以顶点和一环邻点作局部平均，分别传播分子和分母。面积项为 12 步后白质面面积加权的厚度均值减去顶点等权均值。边界项为 5 步后面积加权的位移均值乘信号权重。将面积项减去边界项，限制在 ±0.35 mm，加到原始厚度上。1 到 1.5 mm 之间逐渐增加校正权重。有效覆盖不足一半、无局部面积支持或无有效信号的顶点保留几何厚度。最终范围为 0 至 5 mm。

校正直接写入左右 `surf/*.thickness`。`stats/lh.aparc.stats` 与 `stats/rh.aparc.stats` 的 `ThickAvg` 为各区顶点算术均值，精确到 0.001 mm。区域 `GrayVol`、其他图谱的厚度统计和依赖厚度的灰白质对比度也会随之更新。`surf/*.volume` 仍按两层表面的 TH3 几何计算。校正本身不移动表面。

## 命令与复核方法

```bash
# FNIT 环境。为命令行示例另建输出目录
time FNIT_recon_all /data/sub-06_ses-test_T1w.nii.gz /data/fnit/cli/sub-06 \
  --weights-dir /data/weights --assets-dir /data/mesh --device cuda:0 --threads 4

# 在独立的 FreeSurfer 8.2.0 环境用同一输入生成参考
export SUBJECTS_DIR=/data/fs
recon-all -i /data/sub-06_ses-test_T1w.nii.gz -s sub-06 -sd "$SUBJECTS_DIR" -all -openmp 4

# 在 FNIT 仓库根目录评分。每位被试追加一组 --pair，前者为 FNIT，后者为参考
python validation/recon_all/score_cortical_thickness.py --surfaces \
  --pair /data/fnit/cli/sub-06 /data/fs/sub-06
```

[评分脚本](../../validation/recon_all/score_cortical_thickness.py)读取完成报告、两侧分区表、顶点厚度和标注。每人每套流程使用独立目录，配对前须核实原始 T1w 一致。`--surfaces` 另读取两边的 `mri/orig.mgz`、`surf/*.white`、`surf/*.pial`，报告双向最近顶点距离。省略此选项仅比较区域统计。JSON 输出各指标的组均值。分区 Dice 可用[原有评估命令](README.md#4-原软件与独立评分)复核。

[实现与文献](README.md#7-参考文献与原实现) · [FreeSurfer recon-all 源码](https://github.com/freesurfer/freesurfer/blob/d932c45b7941662ea380a05efef580568b98d41a/scripts/recon-all) · [厚度测量方法](https://doi.org/10.1073/pnas.200033797) · [DK 图谱](https://doi.org/10.1016/j.neuroimage.2006.01.021)
