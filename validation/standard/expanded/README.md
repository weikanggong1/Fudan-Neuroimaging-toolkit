# 完整帧和原网格评估

[2026-12-15 · 本轮 H200 同输入验证](standalone/README.md)

**2026-12-15**　[十人独立连接组对照](connectome117/independent/README.md)　FNIT 用 PyTorch 完成 iFOD2/ACT，不调用 MRtrix3。校正 DWI 到四张矩阵的中位耗时为 109.69 秒，原版为 497.12 秒，逐人中位加速 4.82 倍。非自连接计数 r 为 0.7811，FBC r 为 0.6748，有效边 Dice 为 0.5983。原版换种子的对应值为 0.7799、0.6596 和 0.6001。

**2026-12-15**　[十人功能像连续对照](fmriprep/README.md)　从同一 T1w、184 帧 BOLD 和已有解剖重建出发，十人均完成独立 fMRIPrep 25.2.4 与 FNIT 对照。固定 MNI 掩膜平均时间 r 的中位数为 0.799740，全部 CIFTI 为 0.912664，其中皮层为 0.950732、非皮层为 0.846051。原版联合进程 5261.30 秒，FNIT 联合进程 344.57 秒，FNIT 体积接口 107.46 秒。两端在不同节点上运行，未计算同机加速比。

**2026-12-15**　[117 帧连接组十人对照及阈值复核](connectome117/README.md)使用独立 MRtrix3 3.0.4 参考。追踪前建模和固定流线后的 SIFT2 与矩阵分别计时。新修复覆盖第 6、9 例组织阈值差异。

本目录扩展[标准评估](../README.md)。ds000114 的 10 人使用同一次访视的 T1w、71 帧扩散和 184 帧任务 BOLD。BWAS 单独使用 ABIDE II KKI 的 32 人示例。标准流程仍可用 `validation.standard.run`，这里的另外九项可用一条命令选择单项或多项。

[中层面复用和坐标检查](mid_surface.md)单独检查双侧中层面已经提供时的读入耗时、输入身份和外部程序调用，同时量化逐点平均与既有中层面的差异。

## 2026-12-14 补充对照

| 单项与独立复测入口 | 样本与计算范围 | 原版耗时 | FNIT 耗时 | 主要结果 |
|---|---|---:|---:|---|
| [CBIG MATLAB 原函数](cbig/README.md) | 10 人，MNI152 灰质至双侧 fsaverage7 | 0.981 秒含 MAT 写出 | 同机 RTX 3060 为 0.576 秒，另机 H200 为 0.184 秒 | 3,276,840 个值转为 float32 后全部相同。同机 RTX 3060 配对中位比为 1.676× |
| [BWAS 原版命令](bwas_cli/README.md) | 32 人一组，512 体素 | 统计阶段 2.203 秒，整个命令 10.192 秒 | H200 统计 API 为 2.489 秒 | 全部 130,816 条边 Z 值 MAE 为 2.484 × 10⁻⁶，阈值判定无分歧。统计耗时比 0.885× |
| [共享轨迹采样与连接矩阵](connectome/README.md) | 10 人，共 8,438 条 FACT 流线 | 0.450 秒 | H200 为 0.314 秒 | 35,700 个上三角元素的计数完全相同。该步配对中位比为 1.395× |

十人用时列分别取中位数，配对比先逐人计算再取中位数。不同主机间只比较数值。BWAS 上游命令的绘图、PDF 和进程启动等时间未用于统计阶段耗时比。连接矩阵使用相同流线，不能用来评估独立追踪或整条流程。

## 2026-12-13 的分项结果

统一驱动运行 `FNIT_newmsm` 和 `FNIT_fMRISurface_pipeline` 时会单独设置 `OMP_NUM_THREADS=2`、`MKL_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`。两个半球同时运行，配准时每侧分配一个线程。原版注册子进程还将 OpenMP 限为一个线程，防止嵌套并行。其余基准沿用原环境。

### fMRI 独立原版测量

[从原始 BIDS 到体积和 CIFTI 的连续对照](fmriprep/PROTOCOL.md)使用同人已有的解剖重建。提供单人运行、逐例绑定、自动评分和结构分区统计。正式参考由 fMRIPrep 25.2.4 生成，下面的分步骤参考用于分别定位误差。

[184 帧体积参考](volume_reference.md)分别核验原生与标准空间信号。[固定体积后的表面参考](surface_reference.md)从同一套重建和 BOLD 开始，包含原版 FreeSurfer 转换、双侧 newMSM、Workbench 投影和 91k CIFTI 组装。两个阶段分别计时。

### 十人全脑 ProbtrackX2

[逐人计时与路径密度](probtrackx2-gpu.json)使用同一后验、掩膜和八个种子体素，两边每人均保存 40,000 条路径。官方 GPU 中位数 2.842 秒，FNIT 为 1.064 秒。十人均加速，逐人耗时比中位数 2.55 倍。脑内路径密度的相关系数中位数为 0.999881，MAE 为 0.059857，RMSE 为 1.422926。

前七人的原版计时通过 nvidia-smi 核实。第 8 人的首次运行未采到短时显存分配，未采用该次计时。第 8–10 人改用 NVML 每 5 ms 按设备 UUID 和原版进程号检查显存。第 8 人复验的密度图摘要和路径总数与首次相同。复测保留首次初始化耗时。新评估入口优先使用可选的 nvidia-ml-py，缺少该包时沿用原来的严格进程检查。没有实际用卡证据的参考不计入结果。

### 十人 VBM 混合流程

[分步计时和 13 对图像评分](vbm_mixed_progress.json)从 T1w 开始。原版 GPU SynthStrip 之后，FAST、FLIRT、FNIRT 和调制由 CPU 执行。参考全程实耗中位数 399.411 秒，FNIT 18.892 秒，逐人耗时比中位数 22.08 倍。五段实耗中位数依次为 9.63、116.07、21.12、256.85 和 0.11 秒，排队时间单列。脑内调制灰质 r 为 0.997368，MAE 为 0.010374，硬分割 Dice 为 0.999956。9 人共 12 条原版 FNIRT Jacobian 范围警告，退出码均为零，全部保留在统计内。

两项都重新运行了官方参考。FNIT 复用同机核验过的候选输出和时钟。VBM 候选依据[已冻结的复测记录](vbm_replay.json)逐人绑定。

### 既有 CPU 参考

下表的原版 CPU 计时属于此前协议。当前 ProbtrackX2 使用 `probtrackx2_gpu`，VBM 采用原版 GPU SynthStrip 和 CPU 后续处理。新设备计时单独汇总，见[设备选择和调用](../GPU_REFERENCE.md)。

受试者内先算 CPU 耗时除以 FNIT 耗时，再报告中位数。各列秒数也分别取中位数。计时包含调用和文件读写，CUDA 在计时两端同步，输入准备和评分在外。每人一次，共享主机上保留首次加载与冷启动。图像差异反映软件一致性。

| 实验 | 人数 | H200 秒 | 参考 CPU 秒 | 配对中位比 | 精度 |
|---|---:|---:|---:|---:|---|
| FSL convertwarp 组合相对位移 | 10 | 0.01290 | 0.11394 | 8.83× | 平均距离 0.0000101 mm |
| FSL MCFLIRT，184 帧、3 阶段 | 10 | 1.161 | 20.695 | 18.14× | 图像 r 0.9999995，运动参数 r 0.999403 |
| FSL probtrackx2，共用全脑后验和 8 个中心种子 | 10 | 1.064 | 2.368 | 2.19× | 掩膜内路径密度 r 0.999868，8 人 GPU 更快 |
| 原始 T1 至调制灰质，13 张图 | 10 | 18.892 | 470.729 | 26.49× | 脑内调制灰质 r 0.997482，硬分割 Dice 0.999949 |
| MNI 灰质到 fsaverage7 两侧 | 10 | 0.184 | 0.679 | 3.54× | 相对 Workbench 的 MAE 4.82×10⁻⁷，相对 SciPy 为 1.09×10⁻⁸ |
| 双侧四级 MSMSulc | 10 | 65.129 | 515.030 | 8.93× | 20/20 个半球坐标与三角面顺序一致，最大偏差 0 mm |

从 2026-12-13 的重复性复验起，双侧配准左右并行，原版和 FNIT 每侧各用一个计算线程。评测核验实际配置、动态库、两侧日志、输入和输出。请在新结果目录运行，不要续用双线程回执。第 8 人右侧和第 10 人左侧各重复两次原版，与本次 FNIT 均逐顶点一致。见[重复性对照及执行命令](surface_reference.md)。上表的 8.93 倍来自先前的双线程协议。

[双侧逐人数据](newmsm10.json)对应 `c05eef54` 的 MSMSulc。两端共用准备好的输入，左右各两线程。对照沿用同机独立测得的 newMSM 1.0，逐例重新核对输入、原版输出和本次 FNIT 输出的 SHA-256。10 人共 2,498,029 个顶点，全部按原顺序比较。旧结果中第 8 人右侧平均偏差 0.7090 mm，最大 3.4889 mm。[修正四点球心计算后](../../../docs/msm/README.md#5-最新精度和运行时间)，该侧与原版一致，另外 19 侧坐标保持原值。输入有 115 个翻折面，两端输出各有 137 个。此处只计双侧脑沟配准，完整 fMRI 表面流程另测。

[MMORF 原网格 GPU 复测](../independent/README.md) · [亚区分割同机与跨机对照](../../gems_h200/RESULTS.md)

[每人耗时、误差与核验摘要](paired.json) · [BWAS 全边复核](../bwas32.json) · [三项新增 GPU 测量](../../gpu3_1213/README.md) · [五项结构像测量](../../fsref_1213/README.md)

![第一例运动校正、路径密度和调制灰质三层对照](brain.png)

三行取第一例的中央轴位切片，依次显示第 92 帧 BOLD、对路径数加一取自然对数后的图和调制灰质。每行前两列灰阶相同，右侧显示各自单位的绝对差。配对统计用原始数值和完整协议范围。

[本次 VBM 冻结快照和最终单例核验](vbm_replay.json)使用相同的原序组织分割。10 人 130 张图和此前通过验证的原序计算结果逐文件一致。调整底层 FAST 张量默认值后，另用第 9 人检查 13 张图，摘要仍然全部一致。VBM 的原版组合链从原始 T1 独立调用 FreeSurfer SynthStrip，再运行 FSL FAST、FLIRT、FNIRT、fslmaths。CPU 原版的 FNIRT 在 9 例中写出 12 条 Jacobian 范围警告，均正常退出，保留全部 10 例。最终配准结果的脑内 Jacobian r 中位数为 0.998642。FAST 单项固定脱颅图的逐值一致性与这条独立脱颅的端到端比较分开报告。

空间转换只测 MNI152 连续图到 fsaverage7。两端共同使用通过哈希校验的 CBIG RF-ANTs 坐标，CPU 用 Workbench 直接做三线性采样。两侧各 163,842 个顶点，按原生顺序比较。准备 GIFTI 采样坐标在 CPU 计时外，FNIT 的计时包含读取映射表。该倍数仅适用于上述 Workbench 命令，完整 CBIG MATLAB 入口另见[补充对照](cbig/README.md)。BWAS 的 CPU 计时覆盖上游数值函数与独立读写流程，输出格式和 GPU 不同，详见 [BWAS](../../../docs/bwas/README.md)。

## 运行方法

从仓库根目录执行，使用项目 Conda 环境，设置 `PYTHONPATH="$PWD/src:$PWD"`，在 `CUDA_VISIBLE_DEVICES` 选择一张空闲 GPU。按[标准队列说明](../README.md)准备已核验的 BIDS 数据、权重、FSL 和原软件对照。外部软件在相应验证步骤使用。每次选择新的输出目录，在共享主机上自行安排计算资源。

```bash
export PYTHONPATH="$PWD/src:$PWD"
export CUDA_VISIBLE_DEVICES=0
export FNIT_MMORF_CUDA="$FSLDIR/bin/mmorf_cuda"  # 仅 MMORF 原版对照使用
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
benchmark_root=$(mktemp -d)
# 最小配置只用原始 BIDS 根目录和可写的标准输入缓存
printf '{"data":"/data/ds000114","inputs":"%s/inputs"}\n' "$benchmark_root" > "$benchmark_root/paths.json"
python -m validation.standard.expanded --config "$benchmark_root/paths.json" \
  --function FNIT_mcflirt FNIT_mmorf --out "$benchmark_root/all"
# 单独复测第 10 人
python -m validation.standard.expanded --config "$benchmark_root/paths.json" \
  --function FNIT_mcflirt --subject sub-10 --out "$benchmark_root/one"
```

Python 也能通过同一调度入口运行。下例只测一个函数，省略 `--subject` 时覆盖 10 人。

```python
from pathlib import Path
import subprocess
import sys

# JSON 文件记录本机数据和依赖路径。输出目录由程序新建。
configuration_path = Path("paths.json").resolve()
output_directory = Path("mcflirt-benchmark").resolve()
subprocess.run([sys.executable, "-m", "validation.standard.expanded",
                "--config", str(configuration_path), "--function", "FNIT_mcflirt",
                "--out", str(output_directory)], check=True)
```

## 配置文件与输出

`--function` 可以传多个函数名，按上游输入先后运行。`--out` 下每个函数有独立目录，保留过程日志、文件摘要和计时。`--subject` 可传多个标准编号，不能与 BWAS 联用。JSON 只填写所选项目需要的键，全部路径建议使用绝对路径。运行中遇到失败时保留日志并返回非零退出码，失败不计入倍数。

| 函数 | JSON 中需要的路径 | 输入、输出与独立参考 |
|---|---|---|
| FNIT_mcflirt | data、inputs | 完整 BOLD 生成校正像与 184×6 运动矩阵。原版用 `mcflirt -in bold.nii -out native -plots -stages 3`。 |
| FNIT_mmorf | data、inputs | 两组方向交替分配，共用 GPU DTIFIT 的两份张量和 b0。仅接受[已核验的原版 GPU 程序](../independent/README.md#mmorf-原版对照)。原网格比较位移场和 Jacobian，五级各五步。原版 mmorf_cpu 使用 SCG。参数见 [mmorf_native.py](mmorf_native.py)。 |
| FNIT_probtrackx2 | data、inputs、posterior | posterior 指向每例具有 inputs.json 及 fnit/receipt.json 的[全脑后验目录](../../bedpostx/optimizations/20261213_h200/README.md)。原版 probtrackx2 使用两个纤维组分，每个种子 5,000 条、每条最多 2,000 步。输出密度和 waytotal。 |
| FNIT_fslvbm | data、weights、gm、refmask、fsl、fast、fsenv | weights 是 synthstrip.1.pt，gm 是固定灰质模板，refmask 是 2 mm 扩展掩膜，fsl 是含 bin 和 etc/flirtsch 的 FSL 前缀，fast 是可执行文件，fsenv 是本机可信的 FreeSurfer 环境脚本。独立参考命令在 [vbm_native.py](vbm_native.py)，配对结果在 scores/report.json。 |
| FNIT_convert_space | vbm、spaces、wb | vbm 指向已有 VBM 的 gpu 目录，若同批生成可省略。spaces 为 fnit-setup-space-assets 的输出，wb 指向 wb_command。原版用 `wb_command -volume-to-surface-mapping volume.nii.gz sampling.surf.gii values.func.gii -trilinear`。 |
| FNIT_bwas | abide、bwas_cpu | 32 人与 512 体素的 [ABIDE 预处理裁切示例](../../../docs/bwas/README.md)及固定 BWAS_cpu.py。运行群体 API，再复核所有 130,816 条边。 |
| FNIT_fMRIVolume_pipeline | data、weights、template、mask | template 和 mask 指向 TemplateFlow MNI152NLin6Asym res-02 T1 和脑掩膜。FNIRT 后端，10 个独立成分，TR 2.5 秒。记录 11 个输出与分步墙钟，仅计候选。 |
| FNIT_newmsm | surfaces、hcp、wb、newmsm、msm_libs | surfaces 为各例 recon-all 目录的上级，hcp 为 fnit-setup-fmri-surface-assets --fmriprep 的输出。newmsm 指向 fsl-newmsm 1.0 h442c261_5 原程序，msm_libs 为其动态库搜索路径。双侧各两线程，保留球面折叠并报告。 |
| FNIT_fMRISurface_pipeline | data、volume、surfaces、hcp、wb | 使用同例 volume 和已有重建，volume 可由同批上游生成。需双侧 graymid 或 midthickness。输出每侧 32,492 顶点及 91,282 灰坐标的 184 帧时序。仅计表面阶段，含 Workbench。 |

原软件命令与参考文献另见 [FSL](https://fsl.fmrib.ox.ac.uk/fsl/docs/)、[FreeSurfer](https://github.com/freesurfer/freesurfer)、[空间转换](../../../docs/space_conversion/README.md)、[MSMSulc](../../../docs/msm/README.md)、[fMRI 体积](../../../docs/fmri/README.md)及[表面](../../../docs/fmri/surface.md)。
