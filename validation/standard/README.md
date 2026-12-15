# FNIT 三模态配对基准

[2026-12-15 · 默认 CUDA 网格重建的单人复核](expanded/mesh_default/README.md)　`FNIT_recon_all` 默认使用网格流程。独立检查覆盖 261 项输出。DK 68 区宏 Dice 为 0.868745，未达 0.99。该次单例不并入早期十人汇总。标准套件仍需[单独配置重建对照](extensions.md#个体分析与流程)。

[2026-12-15 · 独立求解器、白质编辑、曲率和网格重建](expanded/standalone/README.md)

历史对照使用当时绑定的源码和参数。已退出主线的实验脚本、失败尝试和冻结源码可以在[清理前的只读版本](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/tree/75e0d53b9ad0e4a1e15932caef2f5850d7c61a48/validation)复查。当前基准入口及已发表的原始计时、评分记录均保留。

**2026-12-15**　[十人独立连接组对照](expanded/connectome117/independent/README.md)　FNIT 用 PyTorch 完成 iFOD2/ACT，不调用 MRtrix3。校正 DWI 到四张矩阵的中位耗时为 109.69 秒，原版为 497.12 秒，逐人中位加速 4.82 倍。非自连接计数 r 为 0.7811，FBC r 为 0.6748，有效边 Dice 为 0.5983。原版换种子的对应值为 0.7799、0.6596 和 0.6001。

**2026-12-15**　[十人独立 fMRIPrep 连续对照与结构分项](expanded/fmriprep/README.md) · [多壳扩散追踪前及固定流线后计算](expanded/connectome117/README.md) · [Dhollander 响应精度修复与两例 FOD 复测](expanded/connectome117/THRESHOLD_RECHECK.md)。功能像两端在不同节点运行。连接组分段用时不含 FNIT 独立追踪。

**2026-12-14 原版入口复测**　[CBIG MATLAB 十人投影](expanded/cbig/README.md) · [BWAS 原版命令与 32 人全边对照](expanded/bwas_cli/README.md) · [共享流线的十人连接矩阵](expanded/connectome/README.md)。空间转换中归档 H200 与 MATLAB 的运行主机不同。BWAS 用整组时间。连接组按步骤列出范围。

**[最新对照设备和运行方式](GPU_REFERENCE.md)**　MMORF 仅对照官方 GPU。其余软件有官方 GPU 版本时优先用 GPU。设备、程序、输入和输出证据完整后才计入该协议。CPU、混合流程与 GPU 结果分别汇总。

**2026-12-13 单入口复测**　[亚区分割 10 人 × 两类输入](../gems_h200/RESULTS.md) · [newMSM 20 个半球](../../docs/msm/README.md#5-最新精度和运行时间) · [FAST 80 张图](../../docs/fast/README.md#5-最新精度和运行时间) · [VBM 复核](../../docs/fast_vbm/README.md#5-最新精度和运行时间) · [MMORF 与 EDDY 的十人和独立四人协议](independent/README.md)。各专项结果页列出本次时间和误差，早期覆盖表沿用各自测量时的提交。

[独立复测 MMORF 和 EDDY](independent/README.md)可在四名新参与者上单独执行一个函数，复现官方 GPU 与 FNIT H200 的配对计时、位移场和异常切片对比。

可单独复测[亚区分割](../gems_h200/README.md)、[连接组解剖步骤](../connectome_1213/README.md)和[字典学习](group.md)。连接组的解剖步骤只评估组织图、灰白质界面和图谱重编码，共享流线的 FA 采样和三种未加权矩阵见[分步复验](expanded/connectome/README.md)。这些结果不包括独立追踪。

用同一次访视的 T1w、DWI 和任务态 BOLD 对照 FNIT 与原软件。可运行固定队列、选一个函数或只测一名受试者。每次输出保留命令、逐例耗时、输出哈希和数值差异，失败项单列。

**12 月 13 日新增实测**　[三项 CUDA 入口](../gpu3_1213/README.md) · [五项结构像同机比较](../fsref_1213/README.md) · [双壳扩散十人评估](dwi10/README.md) · [完整帧、全脑后验、VBM 和表面评估](expanded/README.md) · [117 帧扩散流程](pipeline117/README.md)。下方标准快照保留初测版本和计时范围，同一函数的多组实验不累加人数。

[本版实测结果](RESULTS.md) · [39 项覆盖清单](coverage.csv) · [汇总表](results.csv) · [逐例用时](timings.csv) · [原始数据清单](ds000114.sha256) · [其他接口的输入要求](extensions.md)

```mermaid
flowchart LR
    A[公开 BIDS 数据] --> B[校验文件哈希和梯度表]
    B --> C[准备共享输入]
    C --> D[独立运行原软件并计时]
    C --> E[调用 FNIT 并计时]
    D --> F[核对网格与有限值]
    E --> F
    F --> G[按任务评分和汇总]
```

## 1. 准备数据

从仓库根目录运行。使用[主页的 Conda 环境](../../README.md#安装)，将本次检出的 `src` 放在 Python 路径首位。数据和评估输出放在仓库外。下载与计算分开，离线复跑不访问数据网站。

```bash
export PYTHONPATH="$PWD/src:$PWD"
export DATA=/data/fnit/ds000114
export OUT=/data/fnit/results
mkdir -p "$OUT"
# 首次获取。已有文件只核验，内容不符则停止。
python -m validation.standard.prepare_data --data "$DATA" --workers 3
# 只核验本地数据
python -m validation.standard.prepare_data --data "$DATA" --verify-only
# 仅准备一人，附带跨人配准所需的目标 T1w
python -m validation.standard.prepare_data --data "$DATA" --subject sub-06 --with-fixed
```

采用 [OpenNeuro ds000114 v1.0.2](https://doi.org/10.18112/openneuro.ds000114.v1.0.2) 的全部 10 名受试者，固定 [Git 快照](https://github.com/OpenNeuroDatasets/ds000114/tree/6299834614e9ae7df1e2fc5922545331b5c7f022) 的 `ses-test`。只取 `task-fingerfootlips`，不混用重测。原数据许可为 CC0。[Gorgolewski 等的数据论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC3641991/)介绍采集和任务。清单锁定 30 份影像及 5 份共享文件。按 BIDS 继承规则将梯度、任务描述、事件表展开到每人目录后共核验 75 份文件。未包含原始影像或第三方程序。

| 文件 | 格式与含义 |
| --- | --- |
| `sub-XX/ses-test/anat/*_T1w.nii.gz` | 三维结构像，保留各自原始体素大小与仿射矩阵 |
| `dwi/*_dwi.nii.gz` | 四维共 71 帧，7 帧 b0、64 个 b=1000 s/mm² 方向。9 人为 128×128×72、2 mm 各向同性，第 10 人为 256×256×72、1×1×2 mm |
| `dwi/*.bval`、`*.bvec` | 71 个 b 值及对应的 3×71 梯度矩阵 |
| `func/*_task-fingerfootlips_bold.nii.gz` | 64×64×30×184，TR 为 2.5 s。配套 JSON 描述采集，TSV 记录事件 |
| `dataset_description.json` | 数据集名称、来源及许可 |

统一准备阶段用 nibabel 展开原始图像。BOLD 生成时间均值、前 10 帧和前景掩膜。DWI 对 b<50 的帧求均值。掩膜由裁剪高亮值后的 Otsu 阈值、最大三维连通域及填孔得到，b0 先将强度上限设为第 90 百分位，BOLD 排除时序恒定的体素。掩膜用于限定数值比较范围，不作为人工脑分割标签。两端读取相同的准备结果。另备的[反向相位编码与多壳数据](advanced_dwi.md)独立评估。

## 2. 执行

### 一键评估与覆盖率

沿用上文的 `DATA` 和 `OUT`，准备好[原软件和权重](#单批次入口与参数)后，即可用 [Bash 启动脚本](benchmark.sh) 运行。脚本自动加载当前检出的源码，每次在 `$OUT` 下新建 `recheck_日期_时间_进程号` 目录。

```bash
# 查看全部接口及输入要求，无需先下载数据
bash validation/standard/benchmark.sh --list

# 运行已配置的全部任务
bash validation/standard/benchmark.sh

# 只运行一个函数，默认遍历 10 人
bash validation/standard/benchmark.sh --function FNIT_dtifit

# 只运行第 6 人，明确指定新的输出目录
bash validation/standard/benchmark.sh --function FNIT_dtifit --subject sub-06 \
  --out "$OUT/dti-sub06"
```

除 `--list` 外，参数均传给下方的 `suite`，命令行选项优先。未设置 `DATA` 或 `OUT` 时，分别传 `--data` 和 `--out`。显式指定的 `--out` 是本次新目录的完整路径。脚本沿用当前 Python 环境和可见设备，默认设 `TORCH_COMPILE_DISABLE=1` 以兼容本次 BEDPOSTX 的运行环境。可在调用前设为 `0` 启用编译。

| 可选环境变量 | 对应选项 | 用途 |
| --- | --- | --- |
| `FNIT_BENCH_INPUTS` | `--inputs` | 主队列的派生输入缓存目录 |
| `FS_REFERENCE` | `--fs-reference` | 已验证的 [FreeSurfer 参考目录](#分机运行-freesurfer) |
| `FNIT_BENCH_EXTRAS` | `--extras` | [双壳扫描](advanced_dwi.md)准备步骤返回的完整单人目录 |
| `FNIT_BENCH_EDDY_SUBSET` | `--eddy-subset` | 只用于缩减版 EDDY 的单人目录 |
| `FNIT_BENCH_GPU_LOCK` | `--gpu-lock` | 共享 GPU 时各进程约定的锁文件路径 |

`suite` 统一调度主队列、另备的扩散扫描、站点配方及群体任务。每项在 `coverage.csv` 和 `coverage.json` 中单独列出。主队列的汇总、逐例原软件与 FNIT 耗时和逐输出分数在 `tables/`，各批次的原始记录在对应子目录。无额外配置时遍历 39 个入口，其中 23 项使用标准数据，其他项显示缺失原因。数据准备完成后可直接运行以下任一条命令。

```bash
# 本机可执行参考程序时运行标准队列
python -m validation.standard.suite --data "$DATA" --out "$OUT/cohort"

# 只评估一个函数，可省略 --subject 运行全部 10 人
python -m validation.standard.suite --data "$DATA" --out "$OUT/single" \
  --function FNIT_dtifit --subject sub-06

# 本轮配置。case_dir 和 eddy_dir 由补充扩散准备命令生成。
# FS_REFERENCE 来自下方的独立参考步骤。当前编译器不能编译 BEDPOSTX 时关闭编译。
TORCH_COMPILE_DISABLE=1 python -m validation.standard.suite \
  --data "$DATA" --out "$OUT/suite" --fs-reference "$FS_REFERENCE" \
  --extras "$case_dir" --eddy-subset "$eddy_dir"
```

`suite` 的 `--extras` 指向[双壳扫描](advanced_dwi.md)，可和 `--data` 同用。`--eddy-subset` 只替换 EDDY 的输入。不给该选项时 EDDY 使用完整双壳扫描。扩散批次单独启动，OMP 与 MKL 为 2 线程，OpenBLAS 为 1 线程。可追加 `--recipes` 或多次传入 `--group-config file.json`。群体任务以整个独立队列为单位，参数由配置文件控制，需要配套原软件计时回执。仅主队列允许 `--subject`。点名未配置的函数时，保留缺失原因并返回非零。使用 `--require-all` 可要求所有选定接口均产生完整配对。

### 单批次入口与参数

以下 `run` 命令只选择一套数据。它也可用于直接检查每项的输入条件和生成独立的原始记录。

原软件只由验证目录使用。FSL 参考命令需在 `PATH`，并设置有效的 `FSLDIR`。FreeSurfer 参考端使用已授权安装。按[权重说明](../../docs/WEIGHTS.md)准备 Synth 模型，设置 `FNIT_WEIGHTS`，并核对 [assets-v1](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/releases/tag/assets-v1) 的文件大小和 SHA-256。具体文件与软件版本见[记录](RESULTS.md)。

```bash
export FNIT_WEIGHTS=/data/fnit/weights
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=4
python -m validation.standard.run --list

# 同机已安装原软件时，单条命令评估整个队列
python -m validation.standard.run --data "$DATA" --out "$OUT/all" --device cuda:0

# 单函数，10 人
python -m validation.standard.run --data "$DATA" --out "$OUT/dti" --function FNIT_dtifit

# 单人、多个函数，各重复三轮
python -m validation.standard.run --data "$DATA" --out "$OUT/check" \
  --function FNIT_mcflirt FNIT_fslmaths --subject sub-06 --repeat 3
```

Python 调用与命令行共用一个入口，返回进程退出码。

```python
from validation.standard.run import main

dataset_directory = "/data/fnit/ds000114"  # 已核验的 BIDS 根目录
result_directory = "/data/fnit/results/subject06"  # 每次使用新的输出目录
exit_code = main(["--data", dataset_directory, "--out", result_directory,
                  "--function", "FNIT_dtifit", "--subject", "sub-06",
                  "--device", "cuda:0"])
if exit_code:
    raise RuntimeError("请检查输出目录中的 record.json 和 error.txt")
```

| 参数 | 说明 |
| --- | --- |
| `--data`、`--out` | 十人队列根目录和本次新建的输出目录。拒绝覆盖既有运行 |
| `--subject`、`--function` | 可列多个值。省略时依次遍历 10 人及当前 [PUBLIC_APIS](../../src/fnit/_public_api.py)。`--list` 仅打印各接口条件 |
| `--device` | 默认 `cuda:0`，可选 `cpu`。普通字典学习、粗层刚体配准和全视野 WMH 遵循该选项，后者在 CUDA 使用末级分块。详见[十人复测](../gpu3_1213/README.md)。流式字典学习要求 CUDA。PyTorch CUDA 分配器上限 20 GB，保留各算法精度，未启用半精度 |
| `--wmh-fp32` | 仅供单独运行 `FNIT_WMHSynthSeg` 的 CUDA 试验，关闭 cuDNN 卷积 TF32，保持全视野 |
| `--ordered-cpu-irls` | 仅供单独运行 `FNIT_mri_robust_register` 的 CUDA 试验，图像在 GPU 上处理，紧凑回归系统使用 CPU 保序求解，作为混合路径单独报告 |
| `--repeat` | 每人每函数的轮数，默认 1。每轮独立输出。按队列序号和轮次交替执行顺序 |
| `--inputs` | 可共享的派生输入目录。默认在输出目录的 `inputs` 中。复用时核验源文件、配方及派生文件。首次建库用单一进程 |
| `--gpu-lock` | 多个验证进程共享一张卡时指定同一 Linux 文件锁。计时排除排队 |
| `--timeout` | 单个外部参考命令超时秒数，默认 3600，不限制 Python 函数 |
| `--fs-reference` | 复用独立生成且经过哈希校验的 FreeSurfer 参考。不重复计时，回执主机名与当前主机相同才计算加速比 |
| `--extras` | 独立多壳受试者目录，代替 `--data`，不与主队列合并 |
| `--recipes` | 显式指定本地可信的 JSON，补充特定站点的原软件命令、FNIT 参数和输出映射，见[扩展规则](extensions.md) |
| `--require-all` | 全量模式下存在任何不可用项即返回非零。单独点名不可用项、运行失败或评分失败均返回非零 |

### 分机运行 FreeSurfer

当前六项结构像统一使用[原版 GPU 参考](../fsgpu_1213/README.md)。`--fs-reference` 指向含逐人原版影像与设备回执的根目录。省略该参数时会在同一张 H200 上独立生成原版输出。此时用 `FREESURFER_HOME` 指定原版安装位置，`FNIT_FS_GPU_PYTHON` 与 `FNIT_FS_GPU_PATH` 选择 CUDA PyTorch 解释器和包目录，`FNIT_FS_TF_PYTHON` 与 `FNIT_FS_TF_LIBS` 选择 TensorFlow 解释器和库目录。主机不同则只比精度。仅在复核既有 CPU 档案时使用下列示例，并额外指定 `--historical-fs-cpu`。


```bash
# 在已授权的原软件主机，用同一快照生成参考。--jobs 控制独立受试者并发数。
export FS_REFERENCE=/data/fnit/independent
python -m validation.standard.anatomy --data "$DATA" --out "$FS_REFERENCE" --jobs 1
python -m validation.standard.robust --data "$DATA" --out "$FS_REFERENCE"

# 在计算主机挂载或复制完整参考目录后执行
python -m validation.standard.run --data "$DATA" --out "$OUT/paired" \
  --historical-fs-cpu --fs-reference "$FS_REFERENCE" --gpu-lock /tmp/fnit-validation-gpu.lock
```

参考端逐例保存 `native.nii.gz` 或 `native.lta`、`reference.log` 和 `timing.json`。回执写明程序、版本、输入与输出哈希、退出码和实测秒数。跨机运行只传输对照资料，原软件安装、许可证和权重保留在其许可环境中。已导入的输出使用符号链接，后续复核需保留参考目录。

## 3. 任务与计时范围

| 模态 | FNIT 入口和共享输入 | 原软件与精度终点 |
| --- | --- | --- |
| 结构像 | `FNIT_SynthStrip` 输入原始 T1w | `mri_synthstrip -i T1 -m mask`，二值 Dice |
| 结构像 | `FNIT_SynthSeg`、`FNIT_SynthSegPlus` 均显式传 `keep_geometry=False` | `mri_synthseg --i T1 --o seg --cpu --threads 4`，Plus 加 `--parc`。约 1 mm 处理网格，按标签 Dice |
| 结构像 | `FNIT_SynthMorph` 选择 affine，目标为首人，首人使用第 2 人 | `mri_synthmorph register -m affine -o moved moving fixed`，重采样图误差及相关 |
| 结构像 | `FNIT_SynthSR` 和 `FNIT_WMHSynthSeg` 用原始 T1w，WMH 不裁剪 | `mri_synthsr` 与 `mri_WMHsynthseg`，分别评价强度和分割。仅测实现一致性 |
| 结构像 | `FNIT_fslfast`，先以 FNIT SynthStrip 制备同一脱颅图，预处理不计入两端用时 | `fast -t 1 -n 3 -B -b`，硬分割、部分体积标签、三组织比例、混合类型、偏置和恢复图 |
| BOLD | `FNIT_fslmaths` 全序列时间均值，2 mm 标准差的高斯平滑 | `fslmaths bold -Tmean -s 2 mean -odt float`，强度误差 |
| BOLD | `FNIT_melodic`、`FNIT_melodic_bids`，184 帧、10 成分、相同前景 | `melodic --nobet --tr=2.5 -d 10 --nl=pow3 --eps=0.001 --maxit=500 --seed=0 --Ostats --mmthresh=0.5`，比较掩膜内成分图。BIDS 入口含格式化写出 |
| DWI | `FNIT_dtifit`，原始 DWI、全部梯度、共享 b0 前景 | `dtifit -k dwi -m mask -r bvec -b bval -o prefix`，掩膜内 FA、MD、L1–L3 和 S0。仅检查张量拟合，不代表已做运动与畸变校正 |

其余标准任务见[配准和反场](registration.md)、[粗层刚体](robust.md)、[MMORF](mmorf_pair.md)、[局部扩散推断与追踪](tracking.md)和[字典学习](group.md)。原实现、原命令和参考文献按功能列在[项目主页](../../README.md#功能)。其他评估见[群体分析](extra_group.md)及[补充扩散](advanced_dwi.md)。

## 4. 输出与复核

每个 `sub-XX/FNIT_函数/轮次/` 包含两端输出、`record.json` 和原命令日志。失败保留 `error.txt`，根目录 `environment.json` 记录环境、设备及源码指纹，`summary.json` 记录成功对数、总数及中位数。状态 `paired` 表示两端均成功且可评分，`failed` 表示执行或评分失败，`unavailable` 表示缺少该任务所需的数据或配方。没有为指标事后设定合格线。

FNIT 计时自 Python 调用前至结果文件写完，含模型构造，排除解释器启动和模块导入，CUDA 在边界同步。原软件计时覆盖外部进程启动、计算与写盘。两侧都排除共同数据准备和评分。字典学习的两端均在当前 Python 进程计时。内存峰值是 PyTorch 分配器记录的字节，不含其他进程和非 PyTorch 分配。不同函数的用时不能相加推导流程总耗时。

连续量报告 MAE、RMSE、绝对误差 P99、最大误差和 Pearson r。常数数组不报 r。标签 Dice 排除背景，按两端非零标签的并集求不加权平均。成分和字典原子按绝对相关做匈牙利一一匹配，原符号与排列单独保留。形状不一致、仿射差超过 0.001 mm、非有限值和同文件自比均拒绝。影像相关不等于配准质量，另见[变形场检查](warp_checks.md)。

```bash
# 重新核验已保存的输出。--inputs 同时触发标准任务的重新评分。
python -m validation.standard.audit "$OUT/all" --inputs "$OUT/all/inputs" --out "$OUT/audit"
python -m validation.standard.brain_panel --root "$OUT/all" --subject sub-01 --out "$OUT/brain.png"
python -m validation.standard.warp_checks "$OUT/all" --out "$OUT/warp_checks.json"
python -m validation.standard.bedpostx_repeat "$OUT/all" "$OUT/second_seed"
```

`audit` 接受一个或多个运行目录，拒绝同一人同一轮重复成功的记录。`--require-complete` 要求标准任务每人至少完成一轮。输出 `results.csv` 汇总主要终点，`timings.csv` 逐人列出双方耗时，`scores.csv` 保存逐输出的数值指标。使用其他数据或自定义配方时，保留各自的独立记录。
