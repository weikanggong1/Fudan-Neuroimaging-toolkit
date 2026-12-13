# 184 帧 fMRI 体积流程的独立参考

本项沿用 [ds000114 的十人清单](../README.md)。每人取 ses-test 的原始 T1w、fingerfootlips 任务的完整 184 帧 BOLD 和对应 JSON。TR 为 2.5 秒。两端分别生成 BOLD 参考图，均保留全部时间点。对照代码放在 validation 内，FNIT 的 Python 入口不加载原版程序。

```mermaid
flowchart LR
    B[184 帧 BOLD] --> R[20 帧稳健参考与 MCFLIRT]
    R --> E[原版 GPU SynthStrip 与运动校正]
    T[T1w] --> A[原版 GPU SynthStrip 与 FAST]
    A --> F[FLIRT 与 FNIRT]
    A --> G[BBR]
    E --> G
    E --> D[强度归一化与 100 秒高通]
    D --> I[MELODIC 与 ICA-AROMA]
    F --> I
    G --> I
    I --> C[原生和 MNI clean]
    F --> M[MNI preproc 单次插值]
    G --> M
    B --> M
```

## 协议

- 先计算前 40 帧的全局信号，检查启动期异常。该组均使用从零起算的第 20–39 帧，裁去极端强度，归一化漂移，以原版 MCFLIRT 对齐至首个选中时间点后取逐体素中位数。参考图替代部分历史协议提供的独立 SBRef。
- 原版 FreeSurfer 8.2.0 对 T1 和参考 EPI 各运行一次 `mri_synthstrip -g`。独立进程为每次调用分别选择一张卡，两次确认负载及空闲显存并持有排他锁。程序逐次记录 GPU UUID、进程号、采样次数和实耗。其他原版 FSL 命令使用 CPU，每个进程设置 4 个线程并绑定到 4 个 CPU 核。
- 以 FSL FAST 分割 T1，FLIRT 和 FNIRT 估计标准空间配准，BBR 对齐 EPI 与结构像。原始 184 帧经 MCFLIRT 校正、掩膜、中位数归一化和 100 秒高通。MELODIC 固定 10 个成分，使用原作者 ICA-AROMA 分类和非侵入式去噪。此数据的候选未开启额外的白质、脑脊液或运动回归，`--aroma-only` 与其一致。无切片时间校正。
- 原版 `applywarp` 从原始 BOLD 一次性应用逐帧 MCFLIRT、BBR 矩阵和 FNIRT 系数产生 MNI preproc。另把去噪后的 BOLD 映射到 MNI 网格。AROMA 分类掩膜只按物理坐标变换数组方向，不作插值。

## 数据、软件和参数

在项目主页的 Conda 环境中执行。原版环境单独安装 FSL、FreeSurfer 和其许可、CUDA PyTorch 和 Surfa。原作者的 ICA-AROMA Python 脚本还依赖 `future`，可在独立评测环境用 `python -m pip install future==1.0.0` 安装。FSL 独立组件安装可无全局版本文件，此时记录逐个二进制的 SHA-256。

| 参数 | 含义 |
|---|---|
| `--data` | BIDS 根目录，含 sub-01 至 sub-10 的 ses-test/anat 和 ses-test/func |
| `--subject` | 一次指定一个标准参与者编号。评分时填写相同编号 |
| `--out` | 原版输出根目录，参与者子目录须为新目录。每步失败时保留现场 |
| `--template`、`--brain-mask` | 与候选一致的 TemplateFlow MNI152NLin6Asym res-02 T1w 和脑掩膜，均为 91 × 109 × 91 |
| `--masks` | 原作者 mask_csf、mask_edge 和 mask_out 三个 NIfTI 分类掩膜的目录，逐文件校验 |
| `--aroma` | [原作者的 ICA_AROMA_functions.py](https://github.com/maartenmennes/ICA-AROMA/blob/master/ICA_AROMA_functions.py) 本地文件，SHA-256 必须为 `fc48971c2edcf2dd6c7030f29cebb525ad7d84b1c9fcb342dd9d84c86b86f036` |
| `--revision` | 记录正在评估的代码版本 |
| `--candidate`、`--reference` | 分别为 [volume.py](volume.py) 生成的候选根目录和上面的原版输出根目录 |

## 调用

```bash
# 仓库根目录。先激活独立评测环境，并用本机安装路径替换下列变量。
export PYTHONPATH="$PWD"
export FSLDIR=/opt/fsl FREESURFER_HOME=/opt/freesurfer/8.2.0
export FS_LICENSE=/path/to/authorized/license.txt
export PATH="$FSLDIR/bin:$FREESURFER_HOME/bin:$PATH"
export FSLOUTPUTTYPE=NIFTI_GZ
export FNIT_GPU_INDEX=0
export FNIT_FS_GPU_PYTHON=/opt/torch/bin/python
export FNIT_FS_GPU_PATH="$FREESURFER_HOME/python/packages"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
subject=sub-01
reference_root="$(mktemp -d)"
python -m validation.standard.expanded.volume_native184 \
  --data /data/standard --subject "$subject" --out "$reference_root" \
  --template /data/tpl/tpl-MNI152NLin6Asym_res-02_T1w.nii.gz \
  --brain-mask /data/tpl/tpl-MNI152NLin6Asym_res-02_desc-brain_mask.nii.gz \
  --masks src/fnit/fmri/assets --aroma /opt/ica-aroma/ICA_AROMA_functions.py \
  --revision "$(git rev-parse HEAD)"
python -m validation.standard.expanded.volume_pair184 \
  --reference "$reference_root" --candidate /data/fnit-volume --subject "$subject"
```

```python
from pathlib import Path
from validation.standard.expanded.volume_pair184 import score

# 一次核对同一人的原始输入、设备回执、文件摘要和可比网格
score(reference=Path("/data/native-volume"), candidate=Path("/data/fnit-volume"),
      subject="sub-01")
```

## 结果和计时

每人的 `reference.json` 记录命令、脱颅设备证据、输入输出摘要、排队和实耗。原版测量从生成参考图开始，包含独立进程启动和读写，扣除两次等待 GPU 的时间。时间范围不含最终评分。候选另外生成 T1w 空间的 preproc，故两端用时分列，不计算整条体积流程加速比。此比较不包含 fMRIPrep 容器整流程。

`paired.json` 给出 `clean_native`、`clean_mni`、`preproc_mni` 和 MNI 掩膜 Dice。逐体素时间相关在原版掩膜中计算。只在时间相关时排除任一端恒定的序列并记录数量，MAE 使用整个原版掩膜。非有限值、输入摘要不一致、帧数或空间几何不匹配都将中止评分。原始回执、影像和命令仅留本地。

## 2026-12-14 十人复核

[十人的逐例计时、掩膜和时序评分](volume184_progress.json)均通过复核。每人保留 184 帧。独立参考使用 FreeSurfer 的 GPU SynthStrip、CPU FSL 和 ICA-AROMA。20 次 SynthStrip 都有 H200 进程采样记录。FNIT 复用同机先前的十份候选及其计时，源码摘要以 `046dad55` 开头。用 [ac33a37d 的评分器](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/blob/ac33a37dc1730cb1567aa0e5a3ed74914b926992/validation/standard/expanded/volume_pair184.py)在独立目录复算，核查原始输入、模板、掩膜、权重和输出文件摘要。十人的分数均与首次记录相同。

原版墙钟中位数为 **823.266 秒**，另计等待 GPU 的中位时间 249.101 秒。FNIT 墙钟中位数为 **96.793 秒**，峰值分配最多 8.735 GB。仅候选生成了 T1w preproc，故分列两端用时，不报告整条加速比。这里未测完整 fMRIPrep。

每人先对掩膜内有效体素的时间相关系数取均值，再对十人取中位数。MAE 也按人计算后取中位数。MNI 脑掩膜 Dice 中位数为 **0.992961**。

| 输出 | 时间 r 中位数 | 最低时间 r | 对应编号 | MAE 中位数 |
|---|---:|---:|---|---:|
| 原生 clean | 0.993400 | 0.957209 | sub-04 | 8.1067 |
| MNI clean | 0.984073 | 0.940934 | sub-03 | 105.4172 |
| MNI preproc | 0.990836 | 0.981389 | sub-03 | 12.4125 |

下表列出各步骤的十人用时中位数。配准一行在 FNIT 侧按人合计仿射、非线性、变换场转换和 BBR 三步。候选的参考图与模板准备等其他明细见逐例数据。阶段边界不同，各列不能直接相加还原总时间。

| 步骤 | 原版秒 | FNIT 秒 |
|---|---:|---:|
| EPI 脱颅 | 7.085 | 0.347 |
| T1 脱颅 | 6.919 | 1.451 |
| FAST | 134.391 | 7.504 |
| 运动校正、掩膜和高通 | 47.531 | 3.635 |
| 配准和变换 | 308.243 | 7.220 |
| MELODIC 与 ICA-AROMA | 23.888 | 3.725 |
| MNI clean | 140.884 | 12.525 |
| MNI preproc | 146.375 | 57.678 |

## 2026-12-13 首例实测

ds000114 第 1 人完整保留 184 帧。原版 GPU 脱颅和 CPU FSL、ICA-AROMA 合计 902.778 秒，另等卡 236.002 秒。复用同机既有 FNIT 候选计时 101.302 秒。候选同时输出 T1w preproc，两端的输出范围不同。逐文件核验后再由独立评分目录复算，数值相同。

| 原版步骤 | 秒 |
|---|---:|
| 参考图 MCFLIRT | 3.580 |
| EPI 与 T1 的 GPU SynthStrip | 9.286 和 8.279 |
| FAST | 135.648 |
| 运动校正、掩膜与高通 | 48.858 |
| T1 配准、BBR 与掩膜转换 | 372.194 |
| MELODIC 与 ICA-AROMA | 21.814 |
| MNI clean 和 preproc 重采样 | 147.480 和 154.774 |

各步记录命令墙钟，整段还包括参考图准备和矩阵合成。MNI 脑掩膜 Dice 为 0.994427。

| 信号 | 原版掩膜体素 | 有效时间序列 | 时间 r 均值 | 时间 r 中位数 | MAE |
|---|---:|---:|---:|---:|---:|
| 原生 clean | 16,992 | 16,986 | 0.999207 | 0.999370 | 6.1685 |
| MNI clean | 197,782 | 196,597 | 0.988034 | 0.998645 | 139.6826 |
| MNI preproc | 197,782 | 197,782 | 0.984982 | 0.999440 | 16.6329 |

clean 做过强度归一化，preproc 仍用原始强度。不同输出的 MAE 不能直接比较。该例包含在上面的十人汇总内。

## 方法和原软件

[FSL MCFLIRT](https://fsl.fmrib.ox.ac.uk/fsl/docs/registration/mcflirt.html)、[FNIRT](https://fsl.fmrib.ox.ac.uk/fsl/docs/registration/fnirt/index.html)、[FreeSurfer SynthStrip](https://surfer.nmr.mgh.harvard.edu/docs/synthstrip/)、[ICA-AROMA](https://github.com/maartenmennes/ICA-AROMA)。参考 Jenkinson 等（2002，NeuroImage），Pruim 等（2015，NeuroImage）和 Hoopes 等（2022，NeuroImage）。
