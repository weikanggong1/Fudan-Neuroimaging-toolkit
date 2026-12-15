# 多壳 DWI 结构连接组分段对照

当前入口已经改为 PyTorch 独立追踪。完整测试见[十人端到端对照](independent/README.md)。本页用于定位追踪前后两段的误差。

2026-12-14 至 12-15，在 [OpenNeuro ds003138 1.0.1](https://openneuro.org/datasets/ds003138/versions/1.0.1) 的 10 名参与者上分别测量追踪前的信号建模、固定流线后的权重和矩阵计算。每人使用同一份校正后的 DWI、梯度、脑掩膜和结构分区。[逐人结果](results.json)与[无需影像的统计复核程序](verify.py)可直接查看。

**追踪前耗时中位数为 184.59 秒，逐人中位加速 2.40 倍。固定流线后为 17.27 秒，逐人中位加速 2.68 倍。** 两段均从同一输入独立计算。MRtrix3 在 CPU 上完成全部 10 人，含追踪的耗时中位数为 497.12 秒。当时冻结版本的追踪引擎使用项目固定源码构建的 MRtrix `tckgen`，本次由独立参考生成共享轨迹。FNIT 两个分段都不调用追踪器，未测量独立追踪或整条流程的速度与精度。

**修复后复验**见[原生 GPU 完整响应与受影响两例的 FOD 复测](THRESHOLD_RECHECK.md)。修复后十人九类组织掩膜计数 90/90 与原版一致。第 6 和第 9 人归一化 FOD 的 MAE 分别降至 2.65e-10 和 2.87e-10。下方第 1 至第 5 节保留冻结版原始结果。

## 1. 使用的数据及对照方法

```mermaid
flowchart TD
    A[校正 DWI、旋转梯度、T1 分区、脑掩膜] --> B[FNIT PyTorch 建模与解剖]
    A --> C[独立 MRtrix3 建模与解剖]
    B --> D[核对 FA、5TT、GMWMI、响应和 FOD]
    C --> D
    C --> E[独立原版 iFOD2 与 ACT 追踪]
    E --> F[同一 TCK、FOD、5TT、FA、84 区图]
    F --> G[FNIT SIFT2、逐流线 FA、四个矩阵]
    F --> H[独立 MRtrix3 SIFT2、逐流线 FA、四个矩阵]
    G --> I[逐流线与逐边比较]
    H --> I
```

- 使用原版 EDDY 已校正的 120 × 120 × 68 × 117 DWI 和旋转后的方向。b 值分别为 0、1,000、2,000、3,000 s/mm²，对应 3、20、30、64 帧。各人的四壳信号全部参与。
- 同人 T1 用 FNIT SynthSegParc 生成体积分区，模型与标签文件已按 FNIT 资源清单校验大小与 SHA-256。FNIT TorchFLIRT 用平均 b0 做 6 自由度刚体配准。T1 和 DWI 脑掩膜重叠 Dice 范围为 0.96720–0.97177。保留原始 T1 网格，把分区、五组织像及灰白质交界图的仿射映射到 DWI 世界空间。84 区顺序见[节点表](../../../../src/fnit/connectome/data/fs_aparc84.tsv)。未运行 `recon-all`，不评价原版皮层重建。
- 共同输入的 EDDY、结构分区、配准和图谱整理不计入时间。两端独立计算张量和 FA、五组织像（5TT）、灰白质交界（GMWMI）、Dhollander 响应及三组织 MSMT-CSD，白质最高阶数为 8。信号建模和归一化分别使用掩膜六邻域膨胀两次和腐蚀两次的结果。
- 独立 MRtrix3 3.0.4 运行在同机 CPU，每条命令 2 线程，追踪 1 线程。每人按 iFOD2 与 ACT 尝试 10,000 个种子，随机种子取 0，最大长度 250 mm，最大角度 45°，阈值 0.1，每步采样 3 点，幂次 0.5。
- 下游两端读取逐文件 SHA-256 一致的参考流线、归一化白质 FOD、五组织像、FA 和图谱。分别计算 SIFT2 权重、精确体素采样的逐流线平均 FA 及双端径向搜索半径 4 mm 的矩阵。输出保留自连接。除计数外，三个矩阵按 SIFT2 权重汇总。FBC 在本报告中为边所含流线的 SIFT2 权重总和，两端都没有额外乘 μ，平均长度和平均 FA 再除以边权重之和。

## 2. 耗时

FNIT 使用单张 H200，允许 TF32，保留主分支的 float32 张量及 float64 求解器。两端均包含各段读入与写盘，FNIT 另包含主机与设备间的数据传输和 CUDA 同步。Python 包导入、文件校验与评分在计时外。每个 FNIT 单项按同步后的函数计时，原版单项包含启动独立命令和文件 I/O，矩阵项包含四条命令。因此单项比值会受到调用方式影响。前段和后段使用**逐人耗时之比的中位数**，各列时间也独立取中位数。

| 步骤 | FNIT 秒 | MRtrix3 秒 | 逐人加速中位数 | FNIT 较快 |
|---|---:|---:|---:|---:|
| 拟合张量和 FA | 0.18849 | 4.18074 | 22.658× | 10/10 |
| 5TT | 0.00423 | 4.30525 | 997.595× | 10/10 |
| GMWMI | 0.00102 | 0.58644 | 581.663× | 10/10 |
| Dhollander 响应 | 0.91247 | 21.75173 | 24.194× | 10/10 |
| MSMT-CSD | 177.62338 | 411.12316 | 2.303× | 10/10 |
| 三组织归一化 | 0.10115 | 2.29983 | 22.376× | 10/10 |
| **追踪前全段** | 184.58848 | 444.29505 | 2.396× | 10/10 |
| SIFT2 | 16.59039 | 45.24872 | 2.715× | 10/10 |
| 逐流线平均 FA | 0.01883 | 0.02306 | 1.185× | 8/10 |
| 四种矩阵 | 0.02358 | 0.94243 | 39.962× | 10/10 |
| **固定流线后全段** | 17.26714 | 46.22583 | 2.677× | 10/10 |

两段实测的 PyTorch 显存保留峰值为 18.83 GB，按 10⁹ 字节计。此值来自 PyTorch 设备分配器，不涵盖设备上下文及其他进程。CPU 原版追踪本身的耗时中位数为 7.06 秒。

## 3. 精度

体素指标在共同脑掩膜内计算。五组织像与灰白质交界图仅取任一端有信号的体素。白质 FOD 比较每体素全部 45 个实球谐系数。下表给出各人绝对误差均值（MAE）及 Pearson 相关系数的中位数，最后一列取全批最大绝对误差。

| 追踪前输出 | 跨人有限值总数 | MAE | Pearson r | 最大绝对误差 |
|---|---:|---:|---:|---:|
| FA | 1,856,814 | 7.7348e-13 | 1.000000000000 | 0.0014125 |
| 五组织像 | 75,342,400 | 0 | 1.000000000000 | 0 |
| 灰白质交界 | 3,138,297 | 0 | 1.000000000000 | 0 |
| 白质响应 | 240 | 1.8203e-10 | 1.000000000000 | 8.4023e-09 |
| 灰质响应 | 40 | 1.0445e-12 | 1.000000000000 | 0.36024 |
| 脑脊液响应 | 40 | 1.34e-12 | 1.000000000000 | 0.55634 |
| 原始白质 FOD | 83,577,015 | 3.9179e-13 | 1.000000000000 | 0.00016196 |
| 归一化白质 FOD | 83,577,015 | 3.0478e-10 | 1.000000000000 | 0.00021308 |

两端 FA 在 453 个位置都为 NaN，两端非有限值位置不匹配共 0 个。仅在两端均有限处计算误差。归一化白质 FOD 单人最低相关系数为 0.999999993395958。

参考共接受 14,575 条流线。FNIT 与参考分别将 14,463 和 14,463 条流线的两个端点分配到图谱节点。逐边比较 84 区矩阵的非对角上三角，每人 3,486 个位置。主表只取任一端非零的边，避免共同零值抬高相关性。完整非对角上三角、两端共同非零边、对角线均在逐人结果里另列。

| 固定流线后的输出 | 流线或有效边总数 | MAE | Pearson r | 最大绝对误差 |
|---|---:|---:|---:|---:|
| SIFT2 权重 | 14,575 | 0.00067777 | 0.999981147 | 0.10944 |
| 逐流线平均 FA | 14,575 | 4.1877e-07 | 0.999999998 | 0.00075188 |
| 计数 | 3,211 | 0 | 1.000000000000 | 0 |
| FBC | 3,211 | 0.00091706 | 0.999994382 | 0.10781 |
| 平均长度（mm） | 3,211 | 0.0058635 | 0.999999882 | 1.369 |
| 平均 FA | 3,211 | 2.7553e-05 | 0.999999671 | 0.002101 |

计数矩阵 34,860 个非对角元素中有 0 个不一致，840 个对角元素中有 0 个不一致。FBC 有效边的最低单人相关系数为 0.999920829。

![10 人平均 FBC 矩阵与逐人绝对误差的均值](fbc.png)

左、中图为原版和 FNIT 的 10 人平均 FBC，右图先逐人取绝对误差再平均。三图均排除自连接，灰色表示零。左右半球各 42 个节点。

## 4. 复核与复测

在本目录执行 `python verify.py` 可用 Python 标准库复算配对中位数、分母、支持集 Dice 和速度比。逐文件复测需要原始数据和对应环境。

每个受试者在 JSON 数组中占一项。清单路径可以是绝对路径或相对清单自身的路径。下面给出字段结构，示例中 `DWI_to_T1` 的单位矩阵只适用于已经在同一世界坐标系的输入。其他情况必须传入本人的实测配准矩阵。

```json
[
  {
    "dwi": "case01/corrected.nii.gz",
    "bvals": "case01/bvals",
    "bvecs": "case01/rotated_bvecs",
    "brain_mask": "case01/brain_mask.nii.gz",
    "t1_brain": "case01/t1_brain.nii.gz",
    "t1_segmentation": "case01/parcellation.nii.gz",
    "atlas_dwi": "case01/atlas_dwi.nii.gz",
    "DWI_to_T1": [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
  }
]
```

- `dwi` 需要 117 帧校正 DWI，`bvals` 需要 117 个值，`bvecs` 为 3 × 117 的 FSL 旋转方向。三维 `brain_mask` 需与 DWI 具有相同体素网格。
- `t1_brain` 为去颅骨 T1，`t1_segmentation` 为同网格的三维 FreeSurfer 编码分区。`atlas_dwi` 为世界坐标已映射到 DWI 空间的三维连续标签图，背景为 0，区域为 1 至 84。`DWI_to_T1` 是将 DWI 的 RAS 毫米坐标映射到 T1 RAS 毫米坐标的 4 × 4 刚体变换。
- `--manifest` 指定上述 JSON，`--output` 为新建或已有同输入结果目录，已有输出不会被覆盖。`--cases 1 3` 可只运行清单第 1 和第 3 行，省略则运行全部。下述每个测量命令需选相同的病例。
- `--reference-bin`、`--lut` 仅用于独立原版对照，分别传入 MRtrix3 3.0.4 的二进制目录和合法取得的 FreeSurferColorLUT.txt。独立原版脚本可通过 `--reference-python` 指定运行 MRtrix 脚本的 Python，默认使用当前解释器。

```bash
# 先在 FNIT 环境设置单卡、同一清单及空的结果路径。
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
common=(--manifest cases.json --output paired_results)
python benchmark.py pre "${common[@]}"

# 原版命令独立执行，全部参数见 reference.py。
python reference.py "${common[@]}" --reference-bin "$MRTRIX_BIN" --lut "$FREESURFER_LUT"

# 在相同流线上独立计算权重和四矩阵，再进行原始文件及统计复核。
python benchmark.py post "${common[@]}"
python benchmark.py score "${common[@]}"
python verify.py paired_results/results.json --expected 10
python figure.py paired_results
```

`pre` 生成分区与信号建模结果，`post` 生成权重、逐流线 FA 和四个矩阵，`reference` 目录保存全部官方命令和输出。评分写入 `results.json`。最后一条绘图命令按此次 10 人协议校验。若仅运行单人或子集，复核时将 `--expected` 改成实际人数并略去绘图。Python 中的具体调用和同步计时见 [benchmark.py](benchmark.py)，统计定义见 [metrics.py](metrics.py)。含路径的中间文件与输入图像应保存在本地。

## 5. 梯度核验及版本记录

在首例具有负行列式的 DWI 上，试运行时把 `RealignTransform=false` 同时用于影像与 `-fslgrad` 导入，导致官方读入的世界坐标方向与默认导入设置不同。首人的方向分量最大差 1.594，归一化白质 FOD 相关仅 0.322。已排除旧配置的原版参考和所有依赖这些参考的下游结果。最终协议使用原版 `mrinfo -fslgrad … -config RealignTransform true -dwgrad` 单独提取梯度，再给建模命令传同一 `-grad` 表，关闭影像网格自动重排。FNIT 仍从旋转后 bvecs 独立换算方向。逐帧核验的新协议最大差为 3.8858e-15，读回 FOD 文件头记录的梯度表最大差为 4.9982e-11。

分段结果针对 [FNIT aea578c4](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/tree/aea578c4ca101acc8b760c424dc2e8d07432b7c3/src/fnit/connectome)，保留原有 PyTorch 数值实现。[旧单例双图谱测试](../../../connectome/native_tracking_20261009/README.md)的硬件、数据和输入阶段不同，本表未混入其时间。

## 6. 固定 SDM 的阈值诊断

这一轮只修改阈值搜索，用 CPU 预先计算的同一份 SDM 在两种设备上重放。它用于隔离阈值本身的误差。直接从 DWI 在 H200 计算 SDM 时第 6 人仍有偏差，最终方案还修复了分壳均值的累加精度。最终验收见[修复报告](THRESHOLD_RECHECK.md)。

定位时固定同一信号衰减图（SDM）和非白质掩膜，分别代入两端的 FA，得到相同的初分计数。对第 6 人中心化后的 65,458 个非白质体素，单独用原版 `mrthreshold` 留下逐体素掩膜。原版分出 11,050 个脑脊液体素，旧版分出 11,026 个。原代码用 float32 保存黄金分割搜索位置，比较的是未除以输入标准差的 float64 代价。按[原版相关性目标函数](https://github.com/MRtrix3/mrtrix3/blob/3.0.4/core/filter/optimal_threshold.h#L136-L203)和[黄金分割搜索](https://github.com/MRtrix3/mrtrix3/blob/3.0.4/core/math/golden_section_search.h#L49-L88)核对后，修改搜索点为 float64，按两端缩进后的区间选择起始点。单次试验先把阈值转为 float32，以 float64 计算完整相关系数，再将代价转回 float32 比较。这样在两个候选值的目标函数极为接近时也能复现原判断。所有样本使用相同公式。

| 核验项 | 修改前 | 修改后 |
|---|---:|---:|
| 8 项组织掩膜计数均与官方一致的人数 | 8/10 | 10/10 |
| 与官方一致的计数项数 | 73/80 | 80/80 |
| 第 6 人首次脑脊液阈值 | 0.80630511 | 0.80448812 |
| 第 6 人同输入掩膜差异体素 | 24 | 0 |
| 第 9 人细化脑脊液体素数（官方 5,489） | 5,513 | 5,489 |
| 第 9 人最终脑脊液体素数（官方 549） | 551 | 549 |
| 灰质响应最大绝对误差 | 0.36024 | 3.368e-11 |
| 脑脊液响应最大绝对误差 | 0.55634 | 1.4552e-11 |
| CPU 四次阈值计算（毫秒） | 22.046 | 24.212 |
| H200 四次阈值计算（毫秒） | 8.684 | 14.428 |

在 CPU 与 H200 上逐点比较修改前后的八种掩膜，只有第 6 和第 9 人发生变化。其余八人所有掩膜逐点一致。十人的 80 项计数来自原版 `dwi2response` 保存的日志，仅第 6 人初分掩膜有同输入的独立逐体素对照。每名参与者用冻结的 FNIT FA、同一批 DWI 派生的 SDM 和有效掩膜做四次阈值计算。在同一组分数图上预热后交替执行两版各 6 次，先在单人内取中位数再跨人取中位数。CPU 同时重估两种组织响应，H200 仅复核阈值与掩膜计数。独立 NumPy 直接求和与修复版的 40 次阈值最大差为 0。CPU 与 H200 修复版阈值最大差为 0。修复后，CPU 的四次搜索共增加 2.166 毫秒，H200 的四次搜索共增加 5.744 毫秒。

[CPU 报告](threshold_cpu.json) · [H200 报告](threshold_gpu.json) · [复算统计](verify_threshold.py) · [原始文件复测](threshold_review.py)。复核归档执行 `python verify_threshold.py`。本节仅修改阈值的中间文件 SHA-256 为 `24eb2b8e0fba22c986df0423c2b26c44f1a2809f75fbc218864fa78609fef96a`。

```bash
# 传入冻结版与仅修阈值的历史模块，两者只在阈值函数有差异。
options=(--manifest cases.json --output paired_results --before "$OLD_RESPONSE" --after "$NEW_RESPONSE")
python threshold_review.py "${options[@]}" --device cpu --fit --report cpu.json
python threshold_review.py "${options[@]}" --device cuda:0 --report gpu.json
```

`--fit` 打开响应复算，默认只复验阈值与掩膜计数。`--stored-sdm` 可传入同批缓存目录，省略时从 DWI 重算 SDM。`--cases` 可限定病例序号，`--mask-case` 指定单独比较掩膜的病例，配合 `--export-scores` 导出该例的 `score.nii` 和 `use.nii`。独立对照命令为 `mrthreshold score.nii independent.nii -mask use.nii -nthreads 2 -config RealignTransform false -config NIfTIUseSform true`。对照图已存在时传 `--independent-mask independent.nii` 核对逐体素差异。复测程序不会调用原版。


## 7. 方法来源

[阈值与归一化相关系数](https://github.com/MRtrix3/mrtrix3/blob/3.0.4/core/filter/optimal_threshold.h) · [黄金分割搜索](https://github.com/MRtrix3/mrtrix3/blob/3.0.4/core/math/golden_section_search.h) · [原版 MRtrix3 源码](https://github.com/MRtrix3/mrtrix3/tree/3.0.4) · [MRtrix3 论文](https://doi.org/10.1016/j.neuroimage.2019.116137) · [ACT](https://doi.org/10.1016/j.neuroimage.2012.06.005) · [SIFT2](https://doi.org/10.1016/j.neuroimage.2015.06.092) · [FNIT 用户文档](../../../../docs/connectome/README.md)
