# WMH-SynthSeg 全视野 H200 对照

[函数与分步结果](../../docs/wmh_synthseg/README.md) · [逐人 CSV](h200_10.csv) · [完整分区和复用模型的 JSON](h200_10.json)

## 结果

2026 年 12 月 14 日，十人各在同一张共享 H200 上分别运行[前版](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/tree/a896bbeb4c1af5ab80112ed558a058c1f37eaf7c)和本版，各一个独立进程，奇数例先执行本版，偶数例先执行前版。所有调用读取 ds000114 v1.0.2 ses-test 原始 T1w。使用四线程、FP32 卷积、两个方向和完整视野。两端 FNIT 的 33 类软体积完全相同。与 12 月 13 日同机 FreeSurfer 8.2.0 GPU 对照的十份硬分割逐体素和文件摘要均相同。

| 人 | 同轮前版 API 秒 | 本版 API 秒 | API 提速 | 同轮前版进程秒 | 本版进程秒 | 进程提速 | 归档原版进程秒 | 不同体素 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 01 | 15.841 | 8.150 | 1.944× | 18.432 | 10.660 | 1.729× | 15.542 | 0 |
| 02 | 16.764 | 8.358 | 2.006× | 19.352 | 10.896 | 1.776× | 8.675 | 0 |
| 03 | 16.731 | 8.536 | 1.960× | 19.098 | 11.068 | 1.725× | 8.577 | 0 |
| 04 | 16.145 | 8.447 | 1.911× | 18.530 | 10.998 | 1.685× | 9.127 | 0 |
| 05 | 15.337 | 8.427 | 1.820× | 17.634 | 11.008 | 1.602× | 8.777 | 0 |
| 06 | 16.436 | 8.358 | 1.966× | 18.832 | 10.730 | 1.755× | 8.276 | 0 |
| 07 | 16.390 | 8.439 | 1.942× | 19.001 | 11.004 | 1.727× | 9.930 | 0 |
| 08 | 15.177 | 8.212 | 1.848× | 17.831 | 10.698 | 1.667× | 14.183 | 0 |
| 09 | 16.573 | 8.325 | 1.991× | 18.954 | 10.911 | 1.737× | 9.128 | 0 |
| 10 | 16.734 | 8.156 | 2.052× | 19.146 | 10.733 | 1.784× | 9.027 | 0 |
| 中位数 | 16.413 | 8.358 | 1.952× | 18.893 | 10.903 | 1.728× | 9.077 | 0 |

`control_s`、`fnit_s` 从模型构造计至保存。两者相除为 `control_ratio`。`control_wall_s`、`wall_s` 另含启动和退出。`previous_s`、`reference_s` 分别为 12 月 13 日归档的 FNIT API 和官方进程时间。`ratio`、`wall_ratio` 是官方进程分别除以当前 API 和当前进程，逐人比值中位数为 1.089×、0.833×。原版和本版测量时的负载不同。本版完整进程慢于历史官方进程的有 8/10 人。所有时间均不含排队和评分。历史官方进程和本轮完整进程都包括独立启动，但使用各自的加载与审计代码。

`value` 为双方非零标签并集的宏 Dice，单侧缺少的区域按 0 分计。`lesion_dice` 是编号 77 的 Dice，双侧均缺失时为空。`unequal` 为包括背景在内的不同体素数，`n` 为全网格体素数。`soft_mm3_max_abs` 是两版 FNIT 的 33 类软体积最大绝对差。`allocated` 和 `reserved` 以字节表示。GPU 分配器记录不含 CUDA 上下文。未把同一人的新旧结果计作不同受试者。

## 单例复测

在仓库根目录按[独立原版说明](../fsgpu_1213/README.md)准备官方目录和模型。计算前先核对被试、GPU 和资源配额。FNIT 子进程只读取 T1w 和权重。正式结果采用同一个 [计时子进程](run_case.py)。[复核程序](review.py)在子进程退出后读取原版结果。

```bash
# 使用已分配的 CUDA 设备，按标准目录组织新结果。
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
subject=sub-01
t1_image="/data/standard_v1/$subject/ses-test/anat/${subject}_ses-test_T1w.nii.gz"
reference_dir="/data/official/$subject/FNIT_WMHSynthSeg"
candidate_dir="/data/new_run/$subject"
model_path="/data/weights/WMH-SynthSeg_v10_231110.pth"
python -m validation.wmh_synthseg.review "$t1_image" "$reference_dir" "$candidate_dir" "$model_path" --measure
```

- 第一个参数为单幅 T1w。第二个参数为同机原版目录，含 `timing.json`、`execution.json`、`reference.log` 和 `native.nii.gz`。
- 第三个参数是新的受试者目录。第四个参数为原版 v10 权重文件，按长度和 SHA-256 校验。
- `--measure` 先执行 FNIT。目录已存在时停止。省略该开关可以只复核已有的 `fnit.nii.gz`、`measurement.json` 和 `receipt.json`。
- JSON 结果写至标准输出。所有时间以秒为单位。核验不执行任何官方程序，不对结果进行重采样。

标准十人可以按 `sub-01` 到 `sub-10` 循环运行相同命令。复用网络时可在 Python 循环外按[说明](../../docs/wmh_synthseg/README.md)构造一次模型。该项在 JSON 的 `model_reuse` 中单列。

## 回归检查

```bash
python -m pytest -q tests/wmh_synthseg
```

本次 H200 上通过 52 项测试。测试涵盖完整归一化组、分批重试、非对称填充的左右翻转、插值顺序、非等距斜切仿射、输出头及训练钩子。真实十人结果单独计量。
