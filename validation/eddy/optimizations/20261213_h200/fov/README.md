# EDDY 最终视野的边界复核

在一例真实双壳采集上固定 FNIT 的运动和涡流参数，只改变输出掩膜的边界规则，前景平均绝对误差从 **0.737556 降至 0.363272**。改善集中在裁切边界，内部误差不变。完整流程的用法和速度见 [EDDY 功能页](../../../../../docs/eddy/README.md)。

## 规则和适用范围

| Python 选项 | 命令行选项 | 最终视野的判定 |
| --- | --- | --- |
| `EDDYConfig(output_fov="fsl_cuda")` | `--output-fov fsl_cuda` | 默认值。每轴严格位于首末体素中心之间 |
| `EDDYConfig(output_fov="fsl_cpu")` | `--output-fov fsl_cpu` | 包含首末体素中心，坐标容差为 10⁻⁸ 体素 |

两种约定均可在 CPU 或 GPU 上使用。它们仅改变最终写出的视野掩膜，迭代配准、离群切片检测、插值和旋转梯度使用相同计算。

FSL 写出时允许图像沿相位编码方向外推，涡流场的刚体采样仍须有效。位移只改变相位编码方向，另外两轴的采样坐标保持不变。因此可直接从各帧刚体坐标计算有效域，再逐帧取交集。对应的 FNIT 实现见[坐标判定](../../../../../src/fnit/eddy/fsl2111_strict/warp.py)和[最终重采样](../../../../../src/fnit/eddy/fsl2111_strict/pipeline.py)。

## 真实数据回放

使用 [OpenNeuro ds003138 v1.0.1](https://openneuro.org/datasets/ds003138/versions/1.0.1) 的第 1 例，取原始双壳序列的第 0–10 帧和第 21–31 帧，帧号从 0 开始。裁切位置为 `[36:84, :, 22:46]`，得到 48 × 120 × 24 × 22 个信号值。前景内共有 76,932 个体素、1,692,504 个信号值。边界取 x 和 z 方向首尾各一层的并集，共 170,126 个前景信号值。

在 CPU 上分别固定 FNIT 和 FSL 的 22 × 16 参数表，使用同一批原始帧回放 Jacobian 重采样。该步骤不重新拟合，也不重做离群切片替换。参考图像为 [FSL eddy_cpu 2602.0 的实际配对输出](../../../../standard/advanced_dwi.public.json)。每组两种掩膜生效前的图像逐元素相同。FSL 参数组仅用于检查坐标与掩膜，不能作为 FNIT 自行估计参数的精度。

| 参数来源 | 掩膜规则 | 前景 MAE | 边界 MAE | 内部 MAE | 前景 r |
| --- | --- | ---: | ---: | ---: | ---: |
| FNIT | fsl_cuda | 0.737556 | 4.211758 | 0.349313 | 0.988562 |
| FNIT | fsl_cpu | 0.363272 | 0.488180 | 0.349313 | 0.998753 |
| FSL，仅作几何诊断 | fsl_cuda | 0.433701 | 4.211758 | 0.011502 | 0.988638 |
| FSL，仅作几何诊断 | fsl_cpu | 0.010373 | 0.000263 | 0.011502 | 0.999969 |

原版输出在前景内有 69,896 个体素至少一帧非零。固定 FNIT 参数后，与这个范围相比，漏掉的体素从 697 个降至 51 个，另外多保留 32 个。固定 FSL 参数时，`fsl_cpu` 掩膜与原版非零范围完全重合。这里比较的是输出范围，不代表组织分割准确度。

## 复核命令

从仓库根目录执行。先按[补充扩散协议](../../../../standard/advanced_dwi.md#准备与复测)用 `--case 1 --reduced-eddy` 准备数据并完成一轮 EDDY 配对。以下沿用该文档的两个目录变量。

```bash
export PYTHONPATH="$PWD/src:$PWD"
# --data 指向裁切单例目录。--pair 指向含已配对回执的单轮目录。
# --out 需使用新的文件名，避免覆盖历史记录。
python validation/eddy/optimizations/20261213_h200/fov/replay_output_fov.py \
  --data "$eddy_dir" \
  --pair "$benchmark_root/eddy/$(basename "$eddy_dir")/FNIT_eddy/1" \
  --out "$benchmark_root/edge_replay.json"
```

[回放脚本](replay_output_fov.py)读取输入目录的 `provenance.json` 和配对目录的 `record.json`。已有重新评分回执时，优先读取 `rescored.json`。脚本校验输入、两份参数表及参考图像的 SHA-256，检查图像网格与有限值。[脱敏结果](replay_output_fov.json)保留输入和参数摘要，`results.candidate` 与 `results.reference` 分别对应 FNIT 和 FSL 参数。每项包含掩膜保留体素数、原版非零体素数、漏掉及额外保留的体素数，以及表中四项指标。新配对的参数可能有差异，复用同一份参数须核对摘要。

## 原软件依据

FNIT 的实现对照 EDDY 2111.0 和 NEWIMAGE 2203.11。上述实测参考程序的版本另列于真实数据回放一节。

- [EDDY 写出时的样条插值与外推设置](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/blob/75e0d53b9ad0e4a1e15932caef2f5850d7c61a48/src/fnit/_vendor_fsl/sources/eddy-2111.0/ECScanClasses.h#L577-L588)、[涡流场刚体变换](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/blob/75e0d53b9ad0e4a1e15932caef2f5850d7c61a48/src/fnit/_vendor_fsl/sources/eddy-2111.0/ECScanClasses.cpp#L795-L808)、[两种掩膜求交](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/blob/75e0d53b9ad0e4a1e15932caef2f5850d7c61a48/src/fnit/_vendor_fsl/sources/eddy-2111.0/ECScanClasses.cpp#L611-L621)和[跨帧交集](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/blob/75e0d53b9ad0e4a1e15932caef2f5850d7c61a48/src/fnit/_vendor_fsl/sources/eddy-2111.0/ECScanClasses.cpp#L1925-L1962)。
- [CUDA 有效坐标判定](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/blob/75e0d53b9ad0e4a1e15932caef2f5850d7c61a48/src/fnit/_vendor_fsl/sources/eddy-2111.0/cuda/EddyKernels.cu#L1002-L1021)、[CPU 有效坐标判定](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/blob/75e0d53b9ad0e4a1e15932caef2f5850d7c61a48/src/fnit/_vendor_fsl/sources/newimage-2203.11/newimage.h#L414-L422)以及[源码版本清单](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/blob/75e0d53b9ad0e4a1e15932caef2f5850d7c61a48/src/fnit/_vendor_fsl/manifest.json)。
- 上游固定版本见 [FSL EDDY](https://git.fmrib.ox.ac.uk/fsl/eddy/-/tree/ecfef26151c2613d0f4e1b45dcbbe100b58db50c) 和 [FSL NEWIMAGE](https://git.fmrib.ox.ac.uk/fsl/newimage/-/tree/19e3ddd10138d8ea1394fd522fb0770435c61ddd)。方法见 [Andersson 和 Sotiropoulos，2016](https://doi.org/10.1016/j.neuroimage.2015.10.019)。
