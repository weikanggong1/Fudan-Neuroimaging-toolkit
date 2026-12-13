# 完整帧和原网格评估

本目录扩展[标准评估](../README.md)。ds000114 的 10 人使用同一次访视的 T1w、71 帧扩散和 184 帧任务 BOLD。BWAS 单独使用 ABIDE II KKI 的 32 人示例。标准流程仍可用 `validation.standard.run`，这里的另外九项可用一条命令选择单项或多项。

## 2026-12-13 的分项结果

### VBM 混合流程首批核验

[两人分步计时与 13 对图像评分](vbm_mixed_progress.json)使用原版 FreeSurfer GPU SynthStrip 和原版 FSL CPU 后续步骤。两端从原始 T1w 开始。FNIT 复用已核验的[同机输出和计时](vbm_replay.json)，本轮重新运行原版参考，排队与数据核对不计入实耗。

| 标准组序号 | 原版混合流程（秒） | FNIT（秒） | 耗时比 | 脑内调制灰质 r |
|---|---:|---:|---:|---:|
| 03 | 392.048 | 19.451 | 20.16× | 0.997806 |
| 09 | 368.428 | 47.612 | 7.74× | 0.995315 |

两人逐人耗时比中位数为 13.95 倍。原版 SynthStrip、FAST、FLIRT、FNIRT、调制的分步中位数分别为 8.93、118.95、21.34、230.91 和 0.11 秒。第 03 例原版 FNIRT 报告一次 Jacobian 下界警告，退出码为零，输出通过核验，纳入上述结果。全组仍按 10 人计。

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

[双侧逐人数据](newmsm10.json)对应 `c05eef54` 的 MSMSulc。两端共用准备好的输入，左右各两线程。对照沿用同机独立测得的 newMSM 1.0，逐例重新核对输入、原版输出和本次 FNIT 输出的 SHA-256。10 人共 2,498,029 个顶点，全部按原顺序比较。旧结果中第 8 人右侧平均偏差 0.7090 mm，最大 3.4889 mm。[修正四点球心计算后](../../../docs/msm/README.md#5-最新精度和运行时间)，该侧与原版一致，另外 19 侧坐标保持原值。输入有 115 个翻折面，两端输出各有 137 个。此处只计双侧脑沟配准，完整 fMRI 表面流程另测。

[MMORF 原网格 GPU 复测](../independent/README.md) · [亚区分割同机与跨机对照](../../gems_h200/RESULTS.md)

[每人耗时、误差与核验摘要](paired.json) · [BWAS 全边复核](../bwas32.json) · [三项新增 GPU 测量](../../gpu3_1213/README.md) · [五项结构像测量](../../fsref_1213/README.md)

![第一例运动校正、路径密度和调制灰质三层对照](brain.png)

三行取第一例的中央轴位切片，依次显示第 92 帧 BOLD、对路径数加一取自然对数后的图和调制灰质。每行前两列灰阶相同，右侧显示各自单位的绝对差。配对统计用原始数值和完整协议范围。

[本次 VBM 冻结快照和最终单例核验](vbm_replay.json)使用相同的原序组织分割。10 人 130 张图和此前通过验证的原序计算结果逐文件一致。调整底层 FAST 张量默认值后，另用第 9 人检查 13 张图，摘要仍然全部一致。VBM 的原版组合链从原始 T1 独立调用 FreeSurfer SynthStrip，再运行 FSL FAST、FLIRT、FNIRT、fslmaths。CPU 原版的 FNIRT 在 9 例中写出 12 条 Jacobian 范围警告，均正常退出，保留全部 10 例。最终配准结果的脑内 Jacobian r 中位数为 0.998642。FAST 单项固定脱颅图的逐值一致性与这条独立脱颅的端到端比较分开报告。

空间转换只测 MNI152 连续图到 fsaverage7。两端共同使用通过哈希校验的 CBIG RF-ANTs 坐标，CPU 用 Workbench 直接做三线性采样。两侧各 163,842 个顶点，按原生顺序比较。准备 GIFTI 采样坐标在 CPU 计时外，FNIT 的计时包含读取映射表。该倍数仅适用于上述 Workbench 命令，尚未比较完整 CBIG MATLAB 入口。BWAS 的 CPU 计时覆盖上游数值函数与独立读写流程，输出格式和 GPU 不同，详见 [BWAS](../../../docs/bwas/README.md)。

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
