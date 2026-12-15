# 对照 FreeSurfer 8.2.0 的 110 个脑亚区

[逐人速度、逐区精度和配对脑图](RESULTS.md)

`FNIT_fs_segment_subregions` 在 H200 上分割脑干、丘脑、海马和杏仁核。测试使用 [OpenNeuro ds000114 v1.0.2](https://doi.org/10.18112/openneuro.ds000114.v1.0.2) 的 `ses-test` T1，固定 `sub-01` 至 `sub-10`。原队列标记第 1 人为开发样本。本次还根据第 10 人诊断了网格问题，故以下十人均按回归测试解读。汇总中保留的原始分组只用于追溯。

| 模式 | FNIT 输入 | 独立参考 | 能回答的问题 |
| --- | --- | --- | --- |
| `stage` | 官方同次重建的 `norm.mgz`、`aseg.mgz`、`wmparc.mgz` | 同一台 H200 主机上的 FreeSurfer 8.2.0 CPU，重新运行三条 `segment_subregions` 命令 | 两侧前处理一致时的逐区精度、耗时和同机加速比 |
| `raw` | 一张原始三维 T1，FNIT 自行调用 PyTorch SynthSegPlus 产生粗标签与白质分区代理 | [独立的逐人原版参考](../subregions/ten_public_t1_20261002/benchmark_results.md)，从相同 T1 执行完整 `recon-all` 和三条子区命令 | 原始 T1 端到端精度及两侧各自时间，跨机结果不计算加速比 |

```mermaid
flowchart LR
    T[核对固定 T1 和权重] --> H[核对原版重建回执]
    H --> S[相同 norm / aseg / wmparc]
    S --> C[同机原版 CPU 分割]
    S --> G[FNIT H200 分割]
    T --> A[FNIT 原始 T1 模式]
    H --> B[已保存的原版全链输出]
    C --> P[同机逐人比较]
    G --> P
    A --> R[端到端逐人比较]
    B --> R
```

## 一次运行或选择一人

在项目根目录使用[项目的 Conda 环境](../../README.md)。独立 CPU 参考需要已配置的 [FreeSurfer 8.2.0](https://surfer.nmr.mgh.harvard.edu/fswiki/rel7downloads) 和有效许可。候选进程从环境里移除原软件路径变量，直接调用 [FNIT 的 PyTorch 接口](../../docs/subregions/README.md)。输入数据、图谱和权重均放在仓库外。

```bash
export PYTHONPATH="$PWD/src:$PWD"
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
data_root=/data/standard_v1
case_root=/data/ten_public_t1/cases
asset_root=/data/verified_assets
output_root=/data/benchmarks/subregions
mkdir -p "$output_root"

# 共享上游重建，独立复跑三条 CPU 命令和完整的一次 GPU 接口
python -m validation.gems_h200.run --mode stage --data "$data_root" \
  --cases "$case_root" --atlas-source "$FREESURFER_HOME" \
  --out "$output_root/stage"

# 仅评估一人的原始 T1，全流程 FNIT 候选不会读取该人的原版结构标签
python -m validation.gems_h200.run --mode raw --subject sub-01 --data "$data_root" \
  --cases "$case_root" --atlas-source "$FREESURFER_HOME" --weights "$asset_root" \
  --out "$output_root/raw01"
```

参数和数据结构如下。

| 参数 | 数据或行为 |
| --- | --- |
| `--mode` | `stage` 为默认模式，`raw` 为原始 T1 端到端模式。 |
| `--subject` | 接受一个或多个标准受试者编号，省略时运行全部 10 人。 |
| `--data` | [标准数据](../standard/README.md)的根目录，T1 位于 `sub-XX/ses-test/anat/sub-XX_ses-test_T1w.nii.gz`。 |
| `--cases` | [独立原版评估](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/blob/75e0d53b9ad0e4a1e15932caef2f5850d7c61a48/validation/subregions/ten_public_t1_20261002/run_official_subject.py)的 cases 根目录，逐人包含 `official/official_report.json`、`official/subjects/sub-XX/mri/` 和 `official/subregions/`。 |
| `--subjects` | 可代替 `--cases` 复用已整理的 `subjects` 目录。每人要有 `binding.json`、上述 3 个 `mri` 文件和 `subregions`。原始报告中的系统配置不会进入绑定文件。 |
| `--atlas-source` | 含 `average/{BrainstemSS,HippoSF,ThalamicNuclei}/atlas/` 的目录。先验证 [assets-v1](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/releases/tag/assets-v1) 目录、大小及 SHA-256 后生成 4 套图谱。 |
| `--weights` | `raw` 需要 [固定清单](../standard/weights.txt) 的 5 个 SynthSeg 模型和标签文件。 |
| `--out` | 新输出目录，已存在时拒绝覆盖。 |
| `--gpu-lock` | 可选的同卡互斥锁文件。仅包围 FNIT 进程，等锁时间不计入 API 耗时。 |
| `--prepare-only` | 仅准备图谱并核验受试者的 T1 和重建输入。 |
| `--native`、`--gpu` | 分别复用已有同机原版子区输出根目录和 FNIT 输出根目录，重新验证回执与文件。 |

已有原版结果时也可单独整理一人的输入。

```bash
python -m validation.gems_h200.bind --cases "$case_root" \
  --subjects "$output_root/subjects" --case sub-01
```

### 单个 Python 调用

```python
from pathlib import Path
from fnit import FNIT_fs_segment_subregions

mri = Path("/data/benchmarks/subregions/stage/subjects/sub-01/mri")
result = FNIT_fs_segment_subregions(
    t1=mri / "norm.mgz",                       # 一张已归一化的三维 T1
    coarse_segmentation=mri / "aseg.mgz",      # 同网格整数粗分割
    wmparc=mri / "wmparc.mgz",                 # 同网格整数白质分区
    atlas_root="/data/benchmarks/subregions/stage/atlas",
    device="cuda:0", threads=4, parallel_regions=False,
    output_dir="/data/benchmarks/subregions/standalone",
    save_highres=True, save_posteriors=False,
)
print(result.timings)                         # 计算和保存分别计时
```

输出包含原始输入网格上的 `subregions_native.nii.gz`、四张 `highres/*.nii.gz`、标签表 `labels.tsv`、软硬体积 `volumes.tsv` 及保留变换和分步时间的 `report.json`。独立脚本额外记录 `candidate.json`、`native.json` 和每人的 `scores/<mode>/sub-XX.json`。汇总 `results.json` 只保留数值、输入和回执的文件摘要。阶段模式另输出首位所选受试者的脑图。

### 对应原软件

```bash
# subjects_dir 是含 sub-01/mri 的受试者根目录
for structure in brainstem thalamus hippo-amygdala
do
  mkdir -p "$native_root/$structure"
  CUDA_VISIBLE_DEVICES="" segment_subregions "$structure" --cross sub-01 \
    --sd "$subjects_dir" --threads 4 --out-dir "$native_root/$structure" \
    --temp-dir "$scratch_root/$structure"
done
```

## 如何解读时间和精度

显存统计按阶段读取。本轮分结构串行拟合时，FNIT 在每个结构开始前会重置 PyTorch 分配器的峰值。`allocated_peak_gib` 取预处理与各结构报告的已分配峰值中的最大值。`gpu_reserved_max_bytes` 和汇总中的 `max_reserved_bytes` 只反映末次重置后至接口退出期间的保留显存，不能用于估计整个进程的峰值。

同机 CPU 时间为三个独立命令的实际进程耗时之和，包括启动与写盘，排除先前的重建。FNIT 时间从 CUDA 同步后的接口调用开始，包含预处理、四结构拟合、原生标签合并、写出和末次 CUDA 同步，排除启动 Python、准备图谱、等卡和评分。每人一次，先按人求 CPU 秒数除以 GPU 秒数，再汇总中位数。每项 4 线程，CPU 最多同时处理 4 人，GPU 使用单卡、TF32、20 GB PyTorch 分配器上限。共享主机可能有其他任务，保留首次编译耗时。

分数使用项目[原有的配对实现](../subregions/reproducibility_20261002/analyze_repeatability.py)。原生输出在该人的输入网格比较。高分辨率标签以原版网格的方向、间距和相位为基准，扩大至覆盖两侧图像，采用最近邻插值。右海马及杏仁核的官方标签只在评分时加 10000，与 FNIT 编号对齐。每个模式、每名受试者和每种网格保留全部 110 个区域。双侧均空记为不可评估，单侧空记 Dice 为 0。逐区通过要求同时满足 Dice ≥ 0.95 和硬体积相对差 ≤ 5%，相对差按两侧体积差的绝对值除以两者均值计算。

报告分别给出有效标签的等权平均 Dice、按两侧体积和加权的总体 Dice、以及与既有十人报告相同的按原版体积加权的六区域 Dice。按受试者汇总时每人等权。局部未通过的细小区域仍计入统计。这组结果衡量与原版软件的一致性，不能直接推断与人工标注的一致性。

原软件和参考文献见 [FreeSurfer 源码](https://github.com/freesurfer/freesurfer)、[海马与杏仁核](https://surfer.nmr.mgh.harvard.edu/fswiki/HippocampalSubfields)、[丘脑细核](https://surfer.nmr.mgh.harvard.edu/fswiki/ThalamicNuclei)、[脑干亚区](https://surfer.nmr.mgh.harvard.edu/fswiki/BrainstemSubstructures) 和[项目算法说明](../../docs/subregions/README.md)。
