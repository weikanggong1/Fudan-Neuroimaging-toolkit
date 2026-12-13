# EDDY · H200 配对复测

[函数、输入与参数](../../../../docs/eddy/README.md) · [样条逐轴复核](spline/README.md) · [边界诊断](fov/README.md) · [原始双壳基准](../../../standard/advanced_dwi.md)

本次使用 [OpenNeuro ds003138 v1.0.1](https://openneuro.org/datasets/ds003138/versions/1.0.1) 第一人的同一次检查。全视野输入为 120×120×68、52 帧，前景 149,071 个体素。裁切输入为 48×120×24、22 帧，前景 76,932 个体素。两组共享一部分信号，只计一人。前景沿用准备脚本的固定掩膜，不按两端输出中较高或非零的信号再筛选。

## 新旧 FNIT 与独立 FSL

[6c4ea9e9](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/commit/6c4ea9e9e559aa821bdb839ed21fbb20899d05e8) 在默认视野规则下，6 对两轮结果共 54 份科研输出与旧版逐文件相同。每张表格按行对比同一输入，时间以秒为单位。每次测量均启动新 Python 进程，计时从调用 API 前开始。

| 输入 | 旧版三次 | 新版三次 | 旧版 → 新版中位数 | 逐对提速中位数 | FSL CPU | FSL / 新版中位数 |
| --- | --- | --- | --- | ---: | ---: | ---: |
| [52 帧](full52.json) | 116.316、91.133、108.060 | 50.966、40.636、53.667 | 108.060 → 50.966 | 2.24× | 1636.089 | 32.10× |
| [22 帧](crop22.json) | 32.387、61.739、49.687 | 27.099、28.141、8.496 | 49.687 → 27.099 | 2.19× | 303.728 | 11.21× |

每对的旧版用时除以新版用时，再对三个比值取中位数。共享卡负载会随时间改变，22 帧第三次新版用时明显较短。这个单次值不能代表稳定吞吐量。

| 指标 | 52 帧全视野 | 22 帧裁切 |
| --- | ---: | ---: |
| 固定前景信号数 | 7,751,692 | 1,692,504 |
| 默认前景 Pearson r | 0.998278 | 0.988467 |
| 默认 MAE / RMSE | 0.9214 / 1.9850 | 0.7631 / 6.0102 |
| 默认第 99 百分位 / 最大绝对误差 | 8.205 / 167.504 | 7.401 / 524.057 |
| `fsl_cpu` 视野 r / MAE / RMSE | 0.998278 / 0.9214 / 1.9850 | 0.998662 / 0.3888 / 2.0415 |
| `fsl_cpu` 视野一次完整调用秒数 | 53.706 | 25.341 |
| 平移 MAE（mm） | 0.04638 | 0.03989 |
| 旋转 MAE（rad） | 0.001515 | 0.000555 |
| 旋转梯度分量 MAE | 0.001410 | 0.000420 |
| 离群条目 FNIT / FSL | 9 / 8 | 4 / 1 |
| 两端判断不同 / 全部条目 | 9 / 3,536 | 5 / 528 |

两种边界规则在这两组输入上的 8 份非影像科研文件均逐字节一致。保留端点能减少裁切边界的误差，离群判断的差异仍然存在。

### 核对 BEDPOSTX 的上游输入

取第三对新版 52 帧的默认结果。将影像按单文件 NIfTI 序列化后，连同旋转梯度、b 值、掩膜共 4 份 SHA-256，与 [BEDPOSTX 双壳报告](../../../bedpostx/optimizations/20261213_h200/multishell.json)中的输入全部匹配。校正数据的数组和空间矩阵逐值相同。该核验将两次实测关联到同一份校正信号。

## 分步骤耗时

| FNIT 步骤 | 52 帧旧 → 新，秒 | 22 帧旧 → 新，秒 |
| --- | ---: | ---: |
| 扫描空间到模型空间 | 15.596 → 3.466 | 4.817 → 1.733 |
| 参数更新 | 33.535 → 9.605 | 13.738 → 2.168 |
| 高斯过程拟合 | 4.347 → 4.646 | 4.972 → 5.623 |
| 高斯过程预测 | 0.669 → 0.791 | 0.279 → 0.250 |
| 模型空间到扫描空间 | 5.821 → 0.791 | 1.944 → 0.276 |
| 切片离群检测 | 0.047 → 0.060 | 0.062 → 0.030 |
| 壳间配准 | 38.600 → 23.065 | 22.739 → 14.926 |
| 运动位移 RMS | 0.568 → 0.507 | 0.237 → 0.047 |

每个步骤独立取三次中位数，表内不含读写和未标记的处理，不能直接加和为端到端时间。新版两轮全视野的 PyTorch 分配 / 保留峰值为 3.160 / 5.589 GB，裁切为 0.271 / 0.692 GB。全视野旧版为 3.136 / 3.886 GB，缓存图会增加显存保留量。

## 带 TOPUP 的默认八轮

复用[同一例的 FNIT TOPUP 结果](../../../standard/advanced_dwi.md)，只计 EDDY 的读取、拟合和写盘。全视野 52 帧采用默认的 10、8、4、2、0、0、0、0 mm 平滑序列。旧版 305.685 秒，新版 73.690 秒，单对耗时比为 4.15×。9 份科研输出的 SHA-256 均匹配，连同两轮协议共核验 63 份。新版峰值分配 / 保留为 3.167 / 5.916 GB。[八轮记录](topup8.json)中有两份 TOPUP 输入的哈希和全部分步骤耗时。

参数更新从 159.473 秒降至 29.751 秒，扫描空间到模型空间从 49.240 秒降至 5.402 秒，壳间配准从 31.065 秒降至 18.052 秒。未改算法的 GP 拟合也从 23.715 秒变为 4.807 秒，说明共享负载可能放大了此次整体加速。此处只比较两版 FNIT，未测 FSL 八轮参考。

## 加速方法和复核范围

* 将三次样条的同轴递推分配到不同线并行执行。保持双精度递推顺序，沿每一轴输出 float32。CPU、需梯度或缺少 Triton 的情形保留原 PyTorch 实现。两组数据逐轴共核验 161,879,040 个系数。
* 固定网格、体素大小和旋转中心。相位编码方向的反查用前缀最大值定位首次穿越，在原位移场上插值。没有 TOPUP 输入时跳过零场重采样，仍保留坐标有效性判定。
* 在单次运行内用 CUDA 图重放参数扰动和壳间配准的重复采样。每帧刷新预测图、读出时间、相位编码和逆场。直方图、优化器决策和停止条件留在图外。体积超过 2²¹ 个体素时不缓存这些图。
* 同一帧多张离群切片共用一次预测与掩膜计算。替换后只重新校正发生变化的帧，用完整序列重新拟合高斯过程。未减少迭代、拟合点或壳层数。

旧版为 [760d6eea](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/tree/760d6eea8b92750520e550832e6e720bbfbde445/src/fnit/eddy)。两版均开启 TF32，坐标变换保留原有的精度控制。H200 测试用 Python 3.12.3、PyTorch 2.10.0a0，FNIT 用 2 个 CPU 线程，将单进程 PyTorch 分配上限设为 20 GB。测试模块共 88 项通过，包括折返位移、带场与无场重放、各相位编码方向的边界和两种命令行入口。

## 计时与精度口径

两轮协议均不提供 TOPUP，平滑宽度为 4、0 mm，固定 GP 种子 12345、参考帧 0、1000 个拟合体素。FSL 使用独立的 `eddy_cpu` 2602.0。22 帧复用标准基准的 2 线程参考，按原命令逐文件核对输入，校正影像、运动参数和旋转梯度按原回执核对哈希。52 帧使用 8 线程重新完成同一套参数，原来 720 秒超时的运行不计入速度。两种帧数和线程配置不互相计算速度比。

每对旧版和新版在同一张共享 H200 上串行运行。第二对调换运行顺序。用时含读取、校正、输出和 CUDA 同步，包含每次图捕获，排除解释器启动、输入校验和输出散列。FNIT 写压缩 NIfTI，原版写未压缩 NIfTI，其计时包含子进程启动。共享设备和编译缓存会影响绝对时间。原软件每种输入只测一次。分步骤使用 CUDA 事件测量，包含流等待和主机调度间隔，不代表独占内核耗时。FSL 只提供可配对的整次耗时。

`compare.py` 检查输入和运行配置，对所有重复逐文件核对校正 DWI、参数、旋转梯度、两份运动 RMS 和四份离群结果。QC 含计时和视野选项，单独保存。误差基于 FSL 与 FNIT 在原网格相同前景内的所有体素和帧。平移和旋转分别使用前 3 列与第 4–6 列，后 10 列是涡流系数。离群差异按帧和切片计数。

## 裁切边界

![同人 22 帧校正、边界误差和前景统计](eddy22.png)

图 A 显示冠状层 22 帧平均信号。图 B 放大外侧矢状层，先计算各帧绝对差再平均。图 C 汇总全部 1,692,504 个前景信号。保留端点后，裁切边界 MAE 从 4.212 降至 0.488，内部 MAE 均为 0.378。此处包含离群替换，和[固定参数回放](fov/README.md)的统计范围有区别。

## 一键复测

在已激活 [FNIT 环境](../../../../README.md)的仓库根目录运行。独立对照要求 `eddy_cpu` 在 PATH 中，旧提交须在本地 Git 历史内。基准脚本在新建目录展开旧版源码，保留当前工作区。选择一张可用 GPU，两个输入分开运行。

```bash
set -eo pipefail
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD/src:$PWD" FSLOUTPUTTYPE=NIFTI_GZ
validation_dir=validation/eddy/optimizations/20261213_h200
work_dir=$(mktemp -d)

# 从同一个下载缓存生成两种输入，取准备脚本最后一行的单人目录。
full_dir=$(python -m validation.standard.prepare_advanced_dwi --case 1 \
  --cache "$work_dir/bids" --out "$work_dir/full" | tail -n 1)
crop_dir=$(python -m validation.standard.prepare_advanced_dwi --case 1 \
  --cache "$work_dir/bids" --out "$work_dir/crop" --reduced-eddy | tail -n 1)

NATIVE_THREADS=2 bash "$validation_dir/benchmark.sh" "$crop_dir" "$work_dir/pair22"
NATIVE_THREADS=8 bash "$validation_dir/benchmark.sh" "$full_dir" "$work_dir/pair52"

# 默认八轮仅比较新旧 FNIT，先用同一组反向相位编码 b0 准备场系数。
python -m validation.standard.run --extras "$full_dir" --out "$work_dir/field" \
  --function FNIT_topup --device cuda:0 --timeout 7200
topup_prefix="$work_dir/field/$(basename "$full_dir")/FNIT_topup/fnit"
bash "$validation_dir/benchmark.sh" "$full_dir" "$work_dir/topup8" "$topup_prefix"

# 绘制同一轮的裁切边界误差。
python "$validation_dir/plot.py" --reference "$work_dir/pair22/fsl/native.nii" \
  --default "$work_dir/pair22/after-1/1/fnit.nii.gz" \
  --inclusive "$work_dir/pair22/cpu-fov/1/fnit.nii.gz" \
  --mask "$crop_dir/mask.nii" --out "$work_dir/eddy22.png"
```

第一个参数是含 `dwi.nii`、`mask.nii`、`bval`、`bvec`、`index.txt` 和 `acqparams.txt` 的目录。第二个参数是新建的工作目录。每组生成 `fsl`、`before-序号`、`after-序号`、`cpu-fov` 及 `report.json`。该 JSON 记录每轮秒数、分步骤中位数、显存峰值、输入输出与源码 SHA-256、误差和速度比。可选第三个参数是匹配本次输入的 TOPUP 前缀，提供时只对比新旧 FNIT 的默认八轮，读取 `_fieldcoef.nii.gz` 与 `_movpar.txt`，不混入两轮 FSL 参考。

可用下列命令核对双壳 BEDPOSTX 的固定输入。若重新生成的序列化头或信号有变化，此检查会报出不匹配的文件。

```bash
python - "$work_dir/pair52/after-3/1" "$full_dir" <<'PY'
from pathlib import Path
from hashlib import sha256
import json, sys
import nibabel as nib
from validation.standard.anatomy import digest

result, inputs = map(Path, sys.argv[1:])
report = Path("validation/bedpostx/optimizations/20261213_h200/multishell.json")
expected = json.loads(report.read_text())["source_sha256"]
corrected = nib.load(result / "fnit.nii.gz")
measured = {
    "corrected.nii": sha256(corrected.to_bytes()).hexdigest(),
    "corrected.bvec": digest(result / "fnit.eddy_rotated_bvecs"),
    "bval": digest(inputs / "bval"),
    "mask.nii": digest(inputs / "mask.nii"),
}
for name, value in measured.items():
    if value != expected[name]:
        raise ValueError(name)
print("4/4")
PY
```

## 单独复查

```bash
# 仅运行当前 FNIT。默认采用基准的两轮协议。
python "$validation_dir/measure.py" --data "$full_dir" --out "$work_dir/current" --profile

# 原版单次调用，对应独立参考脚本。输出目录需提前存在。
mkdir "$work_dir/native"
FSLOUTPUTTYPE=NIFTI eddy_cpu diffusion \
  --imain="$full_dir/dwi.nii" --mask="$full_dir/mask.nii" \
  --acqp="$full_dir/acqparams.txt" --index="$full_dir/index.txt" \
  --bvecs="$full_dir/bvec" --bvals="$full_dir/bval" --out="$work_dir/native/native" \
  --flm=quadratic --slm=linear --resamp=jac --niter=2 --fwhm=4,0 \
  --ff=10 --initrand=12345 --nvoxhp=1000 --repol --nthr=8
```

| 脚本 | 参数和输出 |
| --- | --- |
| [measure.py](measure.py) | `--data` 指向单人输入，`--out` 为新目录，`--profile` 记录各阶段。可用 `--repeat` 在一个进程中重复，默认 1 次，依次写入数字子目录。`--output-fov` 取 `fsl_cuda` 或 `fsl_cpu`。`--default-iterations` 启用默认八轮。`--topup` 指定场前缀。 |
| [reference.py](reference.py) | 读同一 `--data`，写入新的 `--out`，`--threads` 默认为 8，`--timeout` 默认为 10800 秒。独立调用 FSL 并写出 `reference.json`。 |
| [compare.py](compare.py) | `--data` 指向输入，`--pair 旧目录 新目录` 可传多次，每个目录取第 1 次独立调用。`--native` 可提供参考结果目录，`--cpu-fov` 可提供端点保留结果目录。`--out` 是新 JSON 文件。 |
| [plot.py](plot.py) | `--reference`、`--default`、`--inclusive` 依次是 FSL、默认和保留端点的 4D 结果。`--mask` 是前景，`--out` 是 PNG 文件。 |

算法和文献见[函数说明](../../../../docs/eddy/README.md#7-参考文献原软件和资源)及 [FSL EDDY 源码](https://git.fmrib.ox.ac.uk/fsl/eddy)。
