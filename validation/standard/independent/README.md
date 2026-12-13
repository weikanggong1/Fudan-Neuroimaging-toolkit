# MMORF 与 EDDY 的独立扩散数据复测

本次开发基线为 [68ad3c15](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/commit/68ad3c15420e0455e6183819836540fd1d44fabd)。从公开的 [OpenNeuro ds003138 v1.0.1](https://doi.org/10.18112/openneuro.ds003138.v1.0.1) 中选取之前没有参加基准测试的四人。1、2 号用于诊断，3、4 号预先留出。MMORF 相对原 ds000114 更换了数据集。EDDY 与原十人属于同一研究，检验的是新参与者。[选取方法、来源和校验清单](../../eddy/independent_1213/README.md)记录分组及排重。所有原始和中间影像留在本地工作目录。

[MMORF 最新逐人结果](../../mmorf/scg_replay.csv) · [EDDY 最新四人汇总](summary/summary.csv) · [EDDY 全部 14 人核验](../../../docs/eddy/one_20261213/paired.json)

当前版本复测使用同一份原软件 CPU 结果，重新执行 H200。下表列出每人的 CPU 与 GPU 耗时中位数、逐人加速比中位数和平均误差。MMORF 计前景平均位移误差。EDDY 计脑内校正图平均绝对误差，切片 Dice 按全组 TP、FP 和 FN 合并后计算。

| 算法与输入 | 人数 | CPU 秒 | H200 秒 | 加速 | 精度 |
|---|---:|---:|---:|---:|---|
| MMORF 新数据 | 4 | 903.25 | 5.81 | 178.70× | 0.01720 mm，Jacobian MAE 0.003141 |
| MMORF 原队列 | 10 | 658.01 | 4.74 | 136.54× | 0.01256 mm，Jacobian MAE 0.002374 |
| EDDY 新数据 | 4 | 1689.19 | 21.45 | 75.96× | MAE 1.2887，r 0.997447，切片 Dice 0.6916 |
| EDDY 原队列 | 10 | 1551.90 | 20.78 | 73.95× | MAE 0.8524，r 0.998966，切片 Dice 0.7917 |

分步计时和旧结果只说明开发过程，详见 [MMORF 历史对照](mmorf.csv)、[EDDY 历史对照](summary-paired/summary.csv)和[分步记录](summary-three/stages.csv)。

## 一键执行

在项目 Conda 环境和仓库根目录运行。原版进程需要另行安装 MMORF CPU 1.0.1 和 EDDY CPU 2602.0，确保 `mmorf_cpu` 和 `eddy_cpu` 在 PATH 中。FNIT 本身只使用项目的 PyTorch 实现。首次准备原始输入需要联网。对照协议使用 Linux 和一张 H200，GPU 进程的分配上限为 20 GB。每个阶段使用新进程，CPU 对照隐藏所有 CUDA 设备。

```bash
export PYTHONPATH="$PWD/src:$PWD"
export CUDA_VISIBLE_DEVICES=0
python -m validation.standard.independent.run --runs "$PWD/benchmark"
```

只测一个函数或一个人时可另用新目录。以下示例互相独立。

```bash
python -m validation.standard.independent.run --runs "$PWD/mmorf_single" --function mmorf --cases 3
python -m validation.standard.independent.run --runs "$PWD/eddy_single" --function eddy --cases 3
```

| 参数 | 含义 |
|---|---|
| `--runs` | 必填。专用工作目录。不得混用不同基线的输入和结果。 |
| `--function` | `both` 默认同时评估两项。也可选 `mmorf` 或 `eddy`。 |
| `--cases` | 不重复的 1、2、3、4 号列表，默认全部。 |
| `--phase` | 默认 `all`。也可按 `prepare` → `reference` → `gpu` → `score` 分开执行。已准备的 DWI 先按摘要核对。重复计时使用新目录。 |

输出目录按编号组织。每个 `input/编号` 包括 120×120×68×52 的 DWI、同网格 3D 脑掩膜、52 个 b 值、3×52 的单位方向表、52 个采集行索引、两行相位编码与读出时间，以及输入摘要。两端 EDDY 均使用这六个相同文件。每人两个 b0、20 个 b1000 和 30 个 b2000，2 mm 各向同性，不加 TOPUP。

| 路径 | 内容 |
|---|---|
| `mm/编号/{mov,ref}` | 每半组一张 b0、10 个 b1000 和 15 个 b2000。每组在独立方向上用 FNIT DTIFIT 拟合六通道张量，分组索引在 `ready.json` 内。 |
| `mm/编号` | 原版相对位移场、Jacobian、命令日志与计时摘要 `native.json`。 |
| `mc-mm/编号` | FNIT 位移、Jacobian、重采样标量和张量、逐级记录、计时与配对结果。 |
| `eddy_cpu/编号` | 原版校正影像、运动参数、旋转梯度、异常标记、实际命令和参考回执。 |
| `eddy/编号` | FNIT 校正序列、运动和 RMS 表、旋转方向、异常切片表、元数据及计时。`paired.json` 另含全图和掩膜误差、按壳 TP/FP/FN 和角度误差。 |

## MMORF 原版对照

[执行代码](../expanded/mmorf_native.py)统一产生以下命令。下例在 `benchmark/mm/1` 下执行，替换输出前缀以保护已计时文件。禁用自动配准、隐式掩膜和偏场估计。两个输入共享扫描网格，显式线性矩阵均为单位阵。

```bash
export CUDA_VISIBLE_DEVICES="" FSLOUTPUTTYPE=NIFTI
arguments=(
  --num_threads 4 --img_warp_space ref/b0.nii
  --warp_res_init 32 --warp_scaling 1 1 2 2 2
  --lambda_reg 400000 0.37 0.31 0.26 0.22
  --optimiser_lowres SCG --optimiser_hires SCG
  --optimiser_max_it_lowres 5 --optimiser_max_it_hires 5 --hires 6
  --use_implicit_mask 0 --estimate_bias 0 --bias_res_init 32
  --lambda_bias_reg 1e9 1e9 1e9 1e9 1e9
  --warp_out repeat_warp --jac_det_out repeat_jacobian
)
for modality in scalar tensor; do
  image_name=b0.nii
  if [[ "$modality" == tensor ]]; then image_name=tensor.nii; fi
  arguments+=("--lambda_${modality}" 1 1 1 1 1)
  for side in mov ref; do
    suffix="${side}_${modality}"
    arguments+=("--img_${suffix}" "$side/$image_name" "--aff_${suffix}" identity.mat
      "--mask_${suffix}" "$side/mask.nii" "--use_mask_${suffix}" 0 0 0 0 0
      "--fwhm_${suffix}" 8 8 4 2 1)
  done
done
mmorf_cpu "${arguments[@]}"
```

[MMORF 用法、误差来源、脑图及逐项结果](../../../docs/mmorf/README.md)与[逐人 CSV](../../mmorf/scg_replay.csv)包含原 10 人回归。位移误差取同一体素三维位移差的欧氏长度，再按前景平均，单位 mm。Jacobian 比较行列式，非正数按全图计。图像准备不计入求解器时间，两端都计入文件读写。FNIT 的 `elapsed_seconds` 包含非线性求解与重采样。

## EDDY 原版对照与复测

[原版计时入口](../../eddy/optimizations/20261213_h200/reference.py)调用 `eddy_cpu diffusion`，参数与[数据核验脚本](../../eddy/independent_1213/audit.py)一致。以下命令在 `benchmark/input/1` 下执行。

```bash
CUDA_VISIBLE_DEVICES="" FSLOUTPUTTYPE=NIFTI eddy_cpu diffusion \
  --imain=dwi.nii --mask=mask.nii --acqp=acqparams.txt --index=index.txt \
  --bvecs=bvec --bvals=bval --out=repeat_native --flm=quadratic --slm=linear \
  --resamp=jac --niter=2 --fwhm=4,0 --ff=10 --initrand=12345 --nvoxhp=1000 \
  --repol --nthr=8
```

主入口只保留一种实现。MMORF 使用 SCG，EDDY 在配准结束后按扩散壳检查异常切片。上方历史对照用于解释修复依据。运行完 EDDY 配对评分后，可在仓库根目录汇总四例。单例加上与运行时相同的 `--cases 3`，汇总目录需为新路径。

```bash
python -m validation.standard.independent.report --runs "$PWD/benchmark" --out "$PWD/metrics"
```

`cases.csv` 记录逐人精度、时间和摘要，`shells.csv` 按扩散壳记录切片计数，`summary.csv` 分别汇总诊断组、留出组和全部样本。启用分步计时的回执另生成 `stages.csv`。脚本核对输出和计时文件的 SHA-256 并拒绝混合不同源码或参数的结果。

[EDDY 用法与结果](../../../docs/eddy/README.md)包含历史和新增对照。指标先逐人计算再等权平均，耗时与逐人时间比分开取中位数。计数合并后算阳性 Dice，公式为 2TP / (2TP + FP + FN)，两边都没有异常时留空。异常标签以 FSL 为参考。负例很多，需同时看误报和漏报。每位受试者的时间均为一次实测，运行于共享的 H200 主机。软件一致性不能替代临床验证。
