# 结构连接组短测 · 共享流线的 FA 采样与三种未加权矩阵

2026-12-14，FNIT 源码 [aea578c4](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/tree/aea578c4ca101acc8b760c424dc2e8d07432b7c3/src/fnit/connectome)。[逐人结果和源文件摘要](results.json) · [复核程序](verify.py)。

## 范围

[117 帧多壳扩散的十人分段对照](../connectome117/README.md)单独使用 ds003138，包含追踪前建模、固定流线后的 SIFT2、四种连接矩阵和组织响应阈值复验。下面的单壳数据只评估未加权矩阵。

在 [OpenNeuro ds000114](https://openneuro.org/datasets/ds000114/versions/1.0.2) 的 ses-test 十人中，比较逐流线 FA 的精确体素采样和 84 区未加权连接矩阵。此批单壳数据缺少原任务要求的完整多壳建模与配套原版结果。为把下游计算与追踪的随机差异分开，给两端传入完全相同的真实 TCK、FA 和标签。未做新的 DWI–T1 配准，沿用扫描仪 RAS 毫米空间。此处指标只评价同输入采样和矩阵计算，不能判断解剖位置、纤维真实性或全流程精度。未评价 FNIT 追踪、iFOD2/ACT、SIFT2 权重和 FBC 矩阵。

1. 每人读取前次官方 FSL dtifit 的 FA 和 V1，形状为 128 × 128 × 72 和 128 × 128 × 72 × 3。检查 DWI、FA、V1 网格，按负行列式图像的方向矩阵将 V1 转为 RAS 方向，用 FA 缩放长度。FA ≥ 0.35 的体素进入播种掩膜。
2. 独立 MRtrix 3.0.4 CPU 单线程以 FACT 尝试 4,096 个种子，固定随机种子 441，阈值 0.15，最大夹角 45°，长度 10–250 mm。此步只准备共用测试输入。实际接受 8,438 条流线，两端均将 4,955 条的双端分配到标签。
3. 复用同人官方分区对应的 84 区图，核对 T1 来源、atlas 文件 SHA-256 和同机执行记录。两端各自从 TCK 和 FA 计算每条流线的平均 FA，再以 4 mm 径向搜索分配端点，输出对称矩阵。保留自连接，丢弃单端或双端未分配的流线。FNIT 仅读取共同输入用于计算，MRtrix 返回的 FA 和矩阵只进入评分。
4. 在同一台主机上先做独立参考，再测 FNIT。参考计时包含单独启动 tcksample 和三次 tck2connectome 的进程开销。FNIT 在 H200 上用同一 Python 进程，导入后以首人预热一次，实测包括读入流线、设备传输、采样、矩阵、写盘和 CUDA 同步。矩阵阶段沿用采样时载入的流线。FNIT 未更改默认计算精度，允许 TF32，分配峰值 197,603,328 字节。共同输入的准备、哈希和评分均在比较计时以外。

## 实测

耗时分别取十人中位数，倍数为逐人参考时间除以 FNIT 时间的中位数。参考由 CPU 执行，FNIT 侧包括 CPU 读写与 H200 计算。该数值反映固定三种输出下的调用方式，不代表纯 GPU 内核或完整结构连接组的加速比。

| 阶段 | MRtrix 秒 | FNIT 秒 | 耗时比 | FNIT 较快 |
|---|---:|---:|---:|---:|
| 逐流线采样以及读入 | 0.03407 | 0.05130 | 0.659× | 0/10 |
| 三种矩阵一起写出 | 0.41148 | 0.25451 | 1.556× | 8/10 |
| 两阶段合计 | 0.44988 | 0.31352 | 1.395× | 8/10 |

每个矩阵取含对角线的上三角，共 35,700 项。计数矩阵在全部 10 人逐项相同。有效边按该指标两端非零位置的并集统计，避免大片共同零值稀释误差。下表给出逐人有效项 MAE 的中位数，以及全批最大绝对差。

| 输出 | 有效项 | MAE 中位数 | 最大绝对差 |
|---|---:|---:|---:|
| 逐流线平均 FA | 8,438 | 1.2274 × 10⁻⁶ | 1.6057 × 10⁻⁴ |
| 连接条数 | 2,249 | 0 | 0 |
| 未加权平均长度，mm | 2,249 | 6.9972 × 10⁻⁷ | 5.3388 × 10⁻⁵ |
| 未加权平均 FA | 2,249 | 1.0353 × 10⁻⁶ | 1.6057 × 10⁻⁴ |

首人和第九人实测分别为 0.522× 和 0.286×，保留在统计中。共享负载及读盘可能影响时间，当前每人一次，不能据此推断慢例原因。

## 复核

在本目录运行以下命令即可用公开回执复核汇总，无需 GPU、原始数据或影像软件。

```bash
python -B verify.py results.json
```

若有私有结果，可另加 `--reference "$reference_directory" --candidate "$candidate_directory" --source "$project_root/src/fnit/connectome"`。复核程序逐人读取输入与输出摘要、原版退出码、采样向量和 CSV，检查 84 × 84 形状、有限性、对称性和误差，并比对四个候选源文件的 SHA-256。已在原执行节点完成该复核。轨迹、脑影像、矩阵和主机路径保留在私有目录。

### 复测入口

[参考程序](short_reference.py) 接收归档根目录、全新输出目录和编号列表。归档根目录下需要 `runs/standard_v1/batch*/sub-XX/FNIT_dtifit/1` 的官方输出与记录，`runs/connectome_1213/merged/cpu/sub-XX` 的标签与来源，以及 `workspaces/connectome_1213/mrref/bin` 中的原版程序。归档中的 input 记录需可定位原路径。

[候选程序](short_candidate.py) 依次接收 PyTorch 设备、上一步的参考目录和独立的新输出目录。将 project_root 设为固定提交的项目根目录。脚本读取实际导入的 assignment.py、tracking.py、tcksample_precise.py 和 sift2_mapping.py 的摘要。候选程序记录结果至 results.json。输出的 sample.txt 依 TCK 顺序列每条流线平均 FA，count.csv、mean_length.csv、mean_fa.csv 按标签 1–84 排列。

```bash
export MRTRIX_RNG_SEED=441 MRTRIX_CONFIGFILE=/dev/null
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CUDA_VISIBLE_DEVICES="" python -B short_reference.py "$archive_root" "$reference_directory" {1..10}
PYTHONPATH="$project_root/src${PYTHONPATH:+:$PYTHONPATH}" python -B short_candidate.py cuda:0 "$reference_directory" "$candidate_directory"
python -B verify.py "$candidate_directory/results.json" --reference "$reference_directory" --candidate "$candidate_directory" --source "$project_root/src/fnit/connectome"
```

对应的独立参考命令如下。共享输入的生成在参考程序中单列，未计入下游时间。

```bash
tckgen peaks.nii shared.tck -algorithm FACT -cutoff 0.15 -angle 45 -minlength 10 -maxlength 250 -seed_image seed.nii -seeds 4096 -select 0 -nthreads 1
tcksample shared.tck "$fa_image" sample.txt -precise -stat_tck mean -nthreads 1
tck2connectome shared.tck "$atlas_image" count.csv -symmetric -assignment_radial_search 4 -nthreads 1
tck2connectome shared.tck "$atlas_image" mean_length.csv -symmetric -assignment_radial_search 4 -scale_length -stat_edge mean -nthreads 1
tck2connectome shared.tck "$atlas_image" mean_fa.csv -symmetric -assignment_radial_search 4 -scale_file sample.txt -stat_edge mean -nthreads 1
```

原版实现见 [tcksample](https://github.com/MRtrix3/mrtrix3/blob/3.0.4/cmd/tcksample.cpp) 和 [tck2connectome](https://github.com/MRtrix3/mrtrix3/blob/3.0.4/cmd/tck2connectome.cpp)。参考文献为 Tournier 等，MRtrix3，NeuroImage 2019，[doi:10.1016/j.neuroimage.2019.116137](https://doi.org/10.1016/j.neuroimage.2019.116137)。
