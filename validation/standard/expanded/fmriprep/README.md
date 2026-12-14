# 184 帧功能像连续流程的十人对照

在 [OpenNeuro ds000114](https://openneuro.org/datasets/ds000114/versions/1.0.2) 的十人测试访视中，使用同人的 T1w、原始手足口运动任务 BOLD、采集参数和已有 FreeSurfer 重建。FNIT 和 fMRIPrep 25.2.4 各自从原始影像生成体积与 CIFTI。两端均不重新运行解剖重建。每人保留 184 帧，TR 为 2.5 秒。对照预处理后的信号，未纳入后续去噪数据。

[逐例时间、精度与质控](subjects.csv) · [分步耗时](stage_times.csv) · [汇总](summary.json) · [21 个结构](structure_summary.csv) · [逐例逐结构](structures.csv) · [输入、命令与评分规则](PROTOCOL.md)

## 1. 一致性

每个位置计算 184 帧的时间相关系数，每人先在有定义的位置上求平均，再在 10 人间取中位数。NRMSE 为两端差值的均方根除以原版信号的均方根，所有位置都参与。每人按世界坐标与体素网格核验 MNI 数据，按结构、顶点和体素索引核验 91k 数据。相关系数衡量信号变化是否一致，NRMSE 同时反映信号幅值偏差。

| 范围 | 每人位置数 | 平均时间 r 的中位数 | NRMSE 中位数 | 十人中相关未定义的位置数 |
|---|---:|---:|---:|---:|
| 固定 MNI152NLin6Asym 2 mm 脑掩膜 | 228,483 | 0.799740 | 17.72% | 0 |
| CIFTI 全部 | 91,282 | 0.912664 | 5.90% | 5,942 |
| CIFTI 皮层 | 59,412 | 0.950732 | 4.75% | 5,942 |
| CIFTI 非皮层，含小脑和脑干 | 31,870 | 0.846051 | 9.96% | 0 |

十人共 912,820 条灰质时间序列。FNIT 和原版各有 5,834、5,820 条全零序列。任一端为常值的序列不参与相关系数，仍计入误差。21 个结构中，平均时间相关系数中位数最低的三处依次为 CEREBELLUM_RIGHT（0.7657）、CEREBELLUM_LEFT（0.7876）、PALLIDUM_RIGHT（0.8843）。非皮层结果已包含小脑和脑干。改用各人的官方 BOLD 脑掩膜作补充统计，MNI 的平均时间 r 中位数为 0.823514，NRMSE 为 16.58%。两种掩膜分别汇报。

![十人 21 个结构的相关系数和归一化误差](agreement.png)

### 首例为什么需要单独检查

首例的 MNI 平均时间 r 为 0.2655，91k 为 0.3756，其余九人的 91k 均高于 0.89。十人均保留在上表中。首例也是唯一由官方流程选用 `mri_coreg` 的样本。[fMRIPrep 25.2.4 的选择逻辑](https://github.com/nipreps/fmriprep/blob/25.2.4/fmriprep/workflows/bold/registration.py)比较初始配准与边界配准的六个测试点，最大位移差超过 15 mm 时退回初始配准。读取该例保存的两份变换，最大差为 15.09 mm，其余九人均选用 `bbregister`。

[逐例配准差异](registration.csv)显示，将两端配准及逐帧头动变换都换算为世界坐标下的反向采样变换后，首例六个测试点的最大位移差取 184 帧中位数为 12.97 mm，其余九人为 0.54–1.27 mm。该差异已出现在 BOLD 到 T1w 的定位环节。此处没有交换两套算法的变换后重算影像，无法把信号误差全部归因于某一项变换，也不能据此判断哪一端解剖定位更准确。

## 2. 两端时间

FNIT 使用单张 H200 和 CPU 上的 Workbench，两侧表面并行。fMRIPrep 在另一台主机的独立 CPU 环境运行，每人分配 6 个逻辑核，OpenMP 使用 4 线程。两端可用资源、并发负载和计时边界不同，因此只分列实测时间。每人的联合流程只计一次，体积时间已包括在其中。

| 时间范围 | 单人中位秒 | 单人中位分钟 |
|---|---:|---:|
| fMRIPrep 完整命令 | 5,261.300 | 87.69 |
| FNIT 完整进程，含导入、校验及写出 | 344.574 | 5.74 |
| FNIT 联合接口，含体积和表面 | 323.807 | 5.40 |
| FNIT 嵌套体积接口 | 107.458 | 1.79 |

FNIT 峰值已分配显存最大为 8.667 GB。第 9、10 人体积接口用时 305.11、507.57 秒，两例均保留。第 10 人的单次重采样及写出用时 153.93 秒，MNI 重采样 95.13 秒。多个阶段均有波动。

## 3. 分步计时

下表逐人读取 FNIT 阶段时钟与原版工作流日志，再取中位数。双侧操作用同一操作两个半球耗时的较大值。原版两次模板配准为两个节点耗时之和。原版的节点与 FNIT 的接口范围有差异，部分操作可重叠，不应将各行相加或直接计算分步倍数。

| 原版节点范围 | 原版秒 | FNIT 阶段范围 | FNIT 秒 |
|---|---:|---|---:|
| FAST | 63.739 | FAST | 12.211 |
| MCFLIRT | 27.080 | FEAT 核心处理，含运动校正 | 9.032 |
| bbregister | 31.258 | 边界配准细化 | 0.534 |
| 两套模板标准化 | 4,010.415 | FNIRT 至单套 MNI 模板的非线性配准 | 8.798 |
| MSMSulc 较慢一侧 | 2,084.887 | 双侧 MSMSulc 准备与配准 | 52.785 |
| 体积至表面投影 | 9.452 | ribbon 投影 | 15.968 |
| 表面度量扩张 | 30.480 | 表面度量扩张 | 98.981 |
| 生成 CIFTI | 5.731 | 组装 CIFTI | 6.975 |

## 4. 质控与复验

[逐项复核](audit.json)覆盖 210 条结构记录、21 组统计和 20 个半球质控。十人的 CIFTI 时间轴和脑模型顺序都一致，未重排位置。两端 T1w 原生网格的物理坐标在十人中均未完全匹配，因此没有额外插值或报告 T1w 逐体素精度。MNI 主指标保留同一固定模板网格。

- FNIT 冻结在 [aea578c4](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/tree/aea578c4)。两端校验了每人 3 份原始输入和 16 份既有解剖文件。10 例官方输出全部通过日志成功标志、崩溃文件、退出码、影像头和逐项内容校验。首次官方尝试中有 1 个 Atropos 节点异常，使用全新目录从头重试该例。失败耗时及产物未计入。正式十例的日志各有两处 Python 多进程退出清理临时目录时的 Directory not empty 异常。十人均有工作流成功标记，未发现影像节点失败或崩溃文件。
- 5 人出现表面三角形翻面警告，左、右半球分别新增 15、10 个。按预定报告模式保留这些受试者的信号和时钟。逐人警告见 subjects.csv 的 L_qc、R_qc、L_folds 和 R_folds。
- 采用同一版评分器，NumPy 1.26.4、nibabel 5.4.2。配对按清单执行。评分与图表生成不计入流水线用时。下列命令在本目录执行，输入 ROOT 和 SCORES 见[复测协议](PROTOCOL.md)，REPORT 指向新的导出目录。

```bash
python export_scores.py --scores "$SCORES" --manifest pairs.json --output "$REPORT"
python stage_times.py --root "$ROOT" --scores "$SCORES" --manifest pairs.json --output "$REPORT/stage_times.csv"
python plot_scores.py
```

[绘图程序](plot_scores.py)默认读取本目录的公开表格。要绘制另一次完整导出，可指定 `python plot_scores.py --directory "$REPORT"`。此处评价软件输出的一致性。

## 5. 配准差异复核

[独立核查程序](registration_check.py)只读已生成的矩阵、影像头和回执。在独立参考环境中运行，使用其中的 NiTransforms 读取 FreeSurfer LTA。需要保留原版工作目录和已验收的评分回执。程序将 FNIT 的 FLIRT 矩阵与 ITK 的 LPS 坐标都换算为 RAS 毫米坐标。输出列依次是标准样本编号、官方选择、官方两个候选变换的最大位移差、两端最终配准变换的最大位移差、头动变换的逐帧最大差中位数，以及配准和头动合成后的逐帧最大差中位数。

```bash
python registration_check.py --runs "$ROOT/runs/finish2226" --bids "$ROOT/data/standard_v1" \
  --manifest pairs.json > "$REPORT/registration.csv"
```
