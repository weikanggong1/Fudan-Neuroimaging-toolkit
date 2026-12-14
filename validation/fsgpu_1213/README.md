# FreeSurfer 8.2.0 官方 GPU 对照

用 [ds000114 的十人标准组](../standard/README.md)单独测量六项原版 GPU 参考。比较对象是同一人的同一份 `ses-test` T1w。FNIT 与官方参考分别运行，推理过程互相独立。该目录仅用于评测。

| FNIT 接口 | 官方方法及 GPU 设置 | 输出与评分 |
|---|---|---|
| `FNIT_SynthStrip` | [mri_synthstrip -g](https://github.com/freesurfer/freesurfer/blob/dev/mri_synthstrip/mri_synthstrip) | 原输入空间的二值脑掩膜，计算 Dice |
| `FNIT_WMHSynthSeg` | [mri_WMHsynthseg --device cuda](https://surfer.nmr.mgh.harvard.edu/fswiki/WMH-SynthSeg) | 全视野分割，逐标签 Dice，病变为 77 |
| `FNIT_SynthSeg` | [mri_synthseg](https://surfer.nmr.mgh.harvard.edu/fswiki/SynthSeg) | 模型工作网格上的分割，逐标签 Dice |
| `FNIT_SynthSegPlus` | [mri_synthseg --parc](https://surfer.nmr.mgh.harvard.edu/fswiki/SynthSeg) | 同网格的分割与皮层分区联合标签，逐标签 Dice |
| `FNIT_SynthSR` | [mri_synthsr](https://surfer.nmr.mgh.harvard.edu/fswiki/SynthSR) | 重建图像，计算强度 MAE |
| `FNIT_SynthMorph` | [mri_synthmorph register -g -m affine](https://github.com/freesurfer/freesurfer/blob/dev/mri_synthmorph/mri_synthmorph) | 移动 T1 重采样到固定 T1 的网格，计算 Pearson r |

分割对双方出现过的非零标签等权平均，缺失一侧计零。固定图像为第 1 人，第 1 人自身以第 2 人为固定图像。两端 WMH 均采用 FP32 卷积并禁用 TF32。其他五项允许 TF32。对照保留全视野和原模型网格，显存不足时保留失败记录。WMH 不增加 `--crop`。官方的 SynthSeg 和 SynthSR 省略 `--cpu`，另核查 TensorFlow 实际设备放置及显存记录。

## 一次测量

使用 FNIT 的 Conda 环境启动调度器。独立准备有许可的 FreeSurfer 8.2.0、其模型和 CUDA 解释器。若发行包仅提供 CPU 版 PyTorch，可另指定已安装 CUDA 版 PyTorch、Surfa、NumPy、SciPy 和 nibabel 的解释器。TensorFlow 可使用 FreeSurfer 自带的 CUDA 构建，另配匹配的 CUDA 与 cuDNN 动态库。验证进程直接执行发行包的原 Python 脚本，不改变官方脚本或已安装环境。

```bash
# 从仓库根目录执行，替换本地路径。
export PYTHONPATH="$PWD/src:$PWD"
data_root=/data/standard_v1
freesurfer_root=/opt/freesurfer/8.2.0
cuda_python=/opt/torch/bin/python
gpu_index=0
reference_root=$(mktemp -d)

# 一人一项，传入多个编号或方法可批量执行。省略两项则按六项和十人执行。
python -m validation.fsgpu_1213.run \
  --data "$data_root" --out "$reference_root" --fs "$freesurfer_root" \
  --gpu "$gpu_index" --torch-python "$cuda_python" \
  --subject sub-01 --function FNIT_SynthStrip
```

| 参数 | 用法 |
|---|---|
| `--data` | 标准 BIDS 根目录。图像为 `sub-XX/ses-test/anat/sub-XX_ses-test_T1w.nii.gz`。 |
| `--out` | 原版结果目录。每人每项须为新目录，既有测量不会覆盖。 |
| `--fs` | FreeSurfer 8.2.0 根目录，含 bin、python、models 和 build-stamp.txt。 |
| `--gpu` | 单张 NVIDIA H200 的物理编号。锁定该设备并两次核实空闲后，子进程仅可见该 GPU 的 UUID。 |
| `--function` | 上表一个或多个接口名，默认全部。 |
| `--subject` | 一个或多个标准编号，默认为 sub-01 至 sub-10。 |
| `--torch-python`、`--tf-python` | 两种运行时的 Python 绝对路径。缺省使用 `--fs` 目录内的 `python/bin/python`。 |
| `--torch-path` | 仅传给 PyTorch 子进程的附加包目录，可用冒号分隔。 |
| `--tf-libs` | 仅传给 TensorFlow 子进程的动态库搜索路径。 |
| `--wmh-reference-48gib` | 仅用于独立原版全视野 WMH。显式启用后允许 PyTorch 使用 48 GiB，关闭 TF32。要求同一张卡两次检查均有至少 80 GiB 空闲。默认关闭，FNIT 和其他项目仍限 20 GB。 |
| `--wait` | 每次等待空卡的秒数，默认 3600，排队不计入用时。 |
| `--timeout` | 单个原版进程最长执行秒数，默认 1050。 |

等价的独立原软件命令如下。每条命令单独使用新的输出路径。PyTorch 版 WMH 权重含训练时的 NumPy 标量，适配器先核验权重 SHA-256，再允许相关标量类型加载。官方命令仅说明算法和配置，生成合格设备凭据请用上述评估入口。

```bash
export CUDA_VISIBLE_DEVICES="$gpu_index"
moving_t1="$data_root/sub-01/ses-test/anat/sub-01_ses-test_T1w.nii.gz"
fixed_t1="$data_root/sub-02/ses-test/anat/sub-02_ses-test_T1w.nii.gz"
mri_synthstrip -g -i "$moving_t1" -m mask.nii.gz
mri_WMHsynthseg --i "$moving_t1" --o wmh.nii.gz --threads 4 --device cuda
mri_synthseg --i "$moving_t1" --o seg.nii.gz --threads 4
mri_synthseg --i "$moving_t1" --o plus.nii.gz --threads 4 --parc
mri_synthsr --i "$moving_t1" --o sr.nii.gz --threads 4
mri_synthmorph register -g -m affine -o moved.nii.gz "$moving_t1" "$fixed_t1"
```

## 如何验收

每人每项写入 `<out>/sub-XX/FNIT_方法名/`。原版程序读取、推理、保存和进程启动计入 `seconds`。设备排队、预先的校验和事后分析不计入。FNIT 按[标准单项协议](../standard/README.md)记录 API 和写出时间。两端的启动范围不同。逐人用原版时间除以 FNIT 时间，再按组取中位数。报告中须注明人数，部分完成的数据单列。

- `native.nii.gz` 为官方结果，`reference.log` 保留该进程的原始日志。
- `execution.json` 记录框架、显卡、卷积证据和分配峰值。PyTorch 逐个检查 Conv3d 输入、输出的设备和输出精度。TensorFlow 核查 GPU 上的 Conv3D 放置日志及实际分配峰值。两者的计数定义不同。
- `timing.json` 仅在命令成功、输入和输出摘要有效、实测分配和预留显存不超过对应上限且有 GPU 卷积证据时生成。记录官方命令、实际启动参数、脚本、权重和设备标识。原始回执可能包含本机路径，请留在评估环境。
- `validation.standard.run` 的 `--fs-reference` 接收这里的 `--out` 根目录。导入前同时核对原始图像 SHA-256、受试者和方法。仅有 CUDA 环境变量或可见 GPU 不能证明使用 GPU。

Python 可单独核查已有测量，再调用标准接口独立评分。

```python
from pathlib import Path
import json
from validation.fsgpu_1213 import validate_receipt
from validation.standard.metrics import compare

subject = "sub-01"
function_name = "FNIT_SynthStrip"
case = Path("/data/official") / subject / function_name
receipt = json.loads((case / "timing.json").read_text())
validate_receipt(receipt, function_name, subject, case)
fnit_mask = Path("/data/fnit") / subject / function_name / "1" / "fnit.nii.gz"
print(compare(fnit_mask, case / "native.nii.gz", "mask"))
```

## 同机 H200 十人结果（2026-12-13，WMH 于 12 月 14 日复测）

[脱敏统计](h200_summary.json)只列十人均完成的项目。原版 FreeSurfer 8.2.0 为每人启动独立进程，包含模型加载和保存。FNIT 复用同机已核验的 GPU API 调用及写出计时。两端运行时间不同，启动范围也不同。原版用时、FNIT 用时、逐人耗时比及逐人精度均取中位数。显存列为原版框架报告的十人分配峰值最大值，未计 CUDA 上下文。

| 方法 | 原版秒 | FNIT 秒 | 逐人耗时比 | 精度 | FNIT 更快人数 | 原版峰值 GB |
|---|---:|---:|---:|---|---:|---:|
| SynthSeg | 36.219 | 3.923 | 10.15× | 标签 Dice 0.99993767 | 10/10 | 15.988 |
| SynthSegPlus | 43.826 | 3.515 | 12.45× | 联合标签 Dice 0.99965909 | 10/10 | 18.046 |
| SynthStrip | 9.252 | 1.567 | 5.95× | 脑掩膜 Dice 0.99999168 | 10/10 | 16.216 |
| SynthMorph | 12.882 | 1.863 | 6.73× | 仿射后影像 r 0.99878641 | 10/10 | 6.711 |
| SynthSR | 18.142 | 6.398 | 2.80× | 强度 MAE 0.00306317 | 10/10 | 16.286 |
| [WMH-SynthSeg](../wmh_synthseg/README.md) | 9.077 | 8.358 | 1.09× | 标签 Dice 1.00000000 | 9/10 | 35.849 |

## 全视野 SynthSeg 的显存与复验

2026-12-13 在 H200 上使用 TensorFlow 2.13.1 运行第 2 人时，填充后的网格为 224 × 288 × 288。原版 SynthSeg 合并特征需要一块连续的 4.98 GiB 显存。SynthSegPlus 在特征合并或分区概率计算时也会申请大块显存。

首例保留原版 17,200 MiB 分配池的测量。其后在导入 TensorFlow 前将 `mri_synthseg` 的 `TF_CUDNN_WORKSPACE_LIMIT_IN_MB` 设为 256。普通分割的分配池为 18,432 MiB，带 `--parc` 的分区为 18,880 MiB。其他 TensorFlow 方法维持 17,200 MiB。回执的 `pool_limit_mib` 记录分配池上限，`cudnn_workspace_limit_mib` 记录卷积工作区上限。官方模型、输入、视野、精度和线程数保持一致。

第 9 人首次运行 SynthSegPlus 时，TensorFlow 的空闲显存分散在多个小块中，无法为 Softmax 连续分配 5.13 GB。相同设置的新进程复验通过。失败尝试单独保留。

## 全视野 WMH 的原版 GPU 对照

本组 T1w 经过 1 mm 重采样和填充后均为 256 × 224 × 256 体素或其轴置换。每个 FP32 通道占 56 MiB。原版保留首遍预测再做镜像推理，两个方向的预测共同决定最终分割。FNIT 使用全视野分块计算，输出网格与原版匹配。

第 1 人在原版 20 GB 预算下运行到第 16 次三维卷积后，另申请 10.50 GiB 失败。32 GiB 复验时张量已占 27.70 GiB，另预留 1.53 GiB，申请额外 3.50 GiB 也失败。独立的 48 GiB 协议仅调整原版评测进程的显存上限和 TF32 设置。使用同一模型、权重和四线程参数，保留整个视野。两次显存不足的运行均不计入速度或精度。

本次十人中有 10 人的全部标签一致，合计 133,038,080 个体素中有 0 个体素标签不同。双方至少一方含白质高信号标签 77 的 10 人中，该标签的逐人 Dice 中位数为 1.00000000，最低为 1.00000000。原版分配峰值最大为 33.387 GiB，预留峰值最大为 43.381 GiB。12 月 14 日复测 FNIT 分配和预留峰值最大为 18.248 GB 和 19.392 GB。前版 API 在 12 月 13 日为 7.651 秒，12 月 14 日重跑为 16.413 秒。同一轮前版对本版逐人 API 加速比中位数为 1.952×。原版归档进程对本版完整进程的时间比中位数为 0.833×。

在每个独立进程启动前，调度器锁定一张 H200，间隔 1.4 秒检查两次。两次 GPU UUID 必须相同，每次均需至少 81,920 MiB 空闲，利用率低于 24%，且无其他计算进程。原版进程和 FNIT 都采用 FP32 卷积。评估器检查卷积输入、权重及输出的数据类型与实际 GPU 放置，原版模型不使用 `--crop`。权重文件 `WMH-SynthSeg_v10_231110.pth` 为 790,531,383 字节，SHA-256 为 `0ece39dd651357aa95222fc4d45fa32d00f11e763d2583cae3f869989ce35988`。

```bash
# 复用上文的数据、软件、CUDA 解释器和设备变量。选择全新目录并首先运行第 1 人。
wmh_reference_root=$(mktemp -d)
python -m validation.fsgpu_1213.run \
  --data "$data_root" --out "$wmh_reference_root" --fs "$freesurfer_root" \
  --gpu "$gpu_index" --torch-python "$cuda_python" --wmh-reference-48gib \
  --subject sub-01 --function FNIT_WMHSynthSeg

# 确认首例成功后再继续，其余九人串行运行。
if test -s "$wmh_reference_root/sub-01/FNIT_WMHSynthSeg/timing.json"; then
  python -m validation.fsgpu_1213.run \
    --data "$data_root" --out "$wmh_reference_root" --fs "$freesurfer_root" \
    --gpu "$gpu_index" --torch-python "$cuda_python" --wmh-reference-48gib \
    --subject sub-{02..10} --function FNIT_WMHSynthSeg
fi
```

`timing.json` 中的 `gpu_uuid_samples`、`free_mib_samples` 和 `utilization_samples` 对应两次检查。`reference_limit_bytes` 记录原版分配上限。`proof.allocated` 与 `proof.reserved` 为分配及预留的字节峰值。若官方程序捕获错误后未写出结果，评估器拒绝生成成功回执。子进程返回非零时，保留 `failed.json` 和 `reference.log`，不再运行后续受试者。

读取同组已验收的原版结果时，指定 `--fs-reference` 和 `--wmh-fp32`。以下命令让 FNIT 使用同一原始 T1w、全视野分块和 FP32 卷积。分割在原网格逐标签评分，另查白质高信号标签 77。请按[标准组说明](../standard/README.md)准备数据和 FNIT 权重。

```bash
fnit_root=$(mktemp -d)/fnit
CUDA_VISIBLE_DEVICES="$gpu_index" python -m validation.standard.run \
  --data "$data_root" --out "$fnit_root" --function FNIT_WMHSynthSeg \
  --device cuda:0 --wmh-fp32 --fs-reference "$wmh_reference_root" \
  --gpu-lock "/tmp/fnit-gpu-$gpu_index.lock" --require-all
```

## 适用范围

这些命令不覆盖完整 recon-all、脑亚区 GEMS 或粗层刚体估计。独立验证机器应核对发行版的实际脚本与依赖。上表链接用于追溯模型、算法论文和原始软件。FreeSurfer 的 [8.2.0 软件包](https://surfer.nmr.mgh.harvard.edu/fswiki/rel7downloads) 及其权重由使用方按许可取得。
