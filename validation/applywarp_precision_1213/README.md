# ApplyWarp 同网格相对场复测 · 2026-12-13

[功能说明](../../docs/applywarp/README.md) · [原始队列与采集](../standard/README.md) · [三模态初测](../standard/RESULTS.md) · [旧版 d1b40d2f](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/commit/d1b40d2f)

原有 [FSL 对照测试](../../tests/applywarp/test_fsl_external.py) 的 1,716 个体素中，三线性插值超差由 **11 个降至 0 个**，最大绝对误差由 0.00024414 降至 0.00018311。保留 `atol=0.0002`、`rtol=0`，最近邻仍要求完全一致。该小图用于回归检查。以下速度和精度均来自真实扫描。

## 同一台服务器的 10 人配对

[OpenNeuro ds000114 v1.0.2](https://doi.org/10.18112/openneuro.ds000114.v1.0.2) 全部 10 人的 `ses-test`，各取一张 T1w，用[标准评测的头信息变换](../standard/registration.py)经 b0 映射到 BOLD 均值网格。输入包括 T1w、64×64×30 的 BOLD 均值图、4×4 的 T1w→b0 预变换和 BOLD 网格上的三分量相对位移场（毫米，intent 2006）。输出为目标网格的 float32 T1w。固定变换下比较的是重采样数值一致性，不能据此判断配准的解剖准确性。

| 版本及逐人记录 | 读取至返回（秒） | 保存（秒） | 合计（秒） | FSL / FNIT | 全图 MAE | BOLD 前景 MAE | 全图 RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| [旧版 CPU](cpu-base.json) | 0.10536 | 0.00893 | 0.11420 | 1.881× | 0.00048863 | 0.00086464 | 0.00161676 |
| [新版 CPU](cpu-final.json) | 0.07663 | 0.00873 | 0.08700 | 2.359× | 0.00017513 | 0.00030849 | 0.00078864 |
| [旧版 H200](cuda-base.json) | 0.15253 | 0.00971 | 0.16192 | 1.211× | 0.00048889 | 0.00086247 | 0.00161628 |
| [新版 H200](cuda-final.json) | 0.05964 | 0.00919 | 0.07049 | 2.909× | 0.00017494 | 0.00030783 | 0.00078861 |

- 10/10 人在 CPU 和 H200 上都更快，且两处 MAE 均下降。相较本次复测的旧版，逐人速度比中位数分别为 **1.350×、2.344×**。H200 全图和 BOLD 前景内的逐人 MAE 降幅中位数分别为 **63.97%、67.71%**。
- 全图共 1,228,800 个体素。H200 全图绝对误差第 99 百分位数的跨人中位数由 0.007263 降至 0.003143，全部体素中的最大绝对误差由 0.069092 降至 0.043335。前景共 196,270 个体素，由[标准流程](../standard/inputs.py)对 BOLD 均值阈值分割、填孔并排除恒定时序得到。
- 同一人的新旧版本和两个设备之间，有效体素掩膜与写出 NIfTI 头的 SHA-256 一致。每个版本、每台设备、每人的 4 次完整输出哈希均一致。H200 逐人最后一次调用的峰值分配最大为 81,354,752 字节。CPU 和 GPU 的三线性插值仍有浮点舍入差异。

![同一张轴位切片的 FSL、新版 FNIT、旧版及新版绝对误差，共用两组色标](panel.png)

图为 sub-01 的第 16 张轴位切片（索引 15）。左侧用相同灰阶显示 FSL 与新版 H200 输出，右侧用相同色标显示旧版和新版各自相对 FSL 的绝对误差。

### 计时与实现

Intel Xeon Platinum 8558，NVIDIA H200，PyTorch 2.10.0a0+b558c986e8.nv25.11，4 个 CPU 线程。两个版本分进程运行，每人先记录 1 次，再重复 3 次。计时含 NIfTI 输入、坐标准备、采样、回传和写出，CUDA 同步，排除 Python 启动、入口导入、哈希及评分。逐人取后 3 次中位数，再对 10 人取中位数。各阶段独立汇总，因此不一定严格相加。速度比和误差降幅也先逐人计算，再取中位数。

FSL 沿用同一服务器[原始批次](../standard/RESULTS.md)每人 1 次 CLI 实测及参考输出，包含子进程启动、读写和运算，中位数 **0.21436 秒**。复测先核验各人参考 SHA-256。FSL 没有单列阶段计时。两次 GPU 测量在同机不同 H200 卡上进行，共享主机负载与文件缓存会影响短操作计时。

对于相对位移场与参考图的形状和 FSL scaled-mm 网格相同、postmat 为单位矩阵的三线性采样，直接读取目标体素处的位移。intent 2006 先用每轴均值拟合仿射分量，得到残差，再按 FSL 的 float32 计算顺序生成查询点。几何边界继续用 float64 判断，最终影像仍用 PyTorch `grid_sample`，不修改共享的位移查询函数。未压缩且不超过 128 MiB 的源 `.nii` 按顺序读取，单卷连续存储可直接传往 CUDA，减少缺页和内存重排。参见 [FSL 位移场读取](https://git.fmrib.ox.ac.uk/fsl/warpfns/-/blob/master/fnirt_file_reader.cpp)、[坐标映射](https://git.fmrib.ox.ac.uk/fsl/warpfns/-/blob/master/warpfns.h)和 [FNIT 实现](../../src/fnit/applywarp/core.py)。

## 复现

从当前仓库根目录运行，使用项目的 Conda 环境。若已有标准队列，令 `RUN` 指向原目录，跳过生成步骤。新建队列时先按[数据说明](../standard/README.md)准备原始数据并设置 FSL 环境。仅独立对照步骤需要 FSL。

```bash
export PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=4
RUN=/data/fnit/applywarp_reference
python -m validation.standard.run --data /data/fnit/ds000114 --out "$RUN" \
  --function FNIT_applywarp
```

单例原版对应命令使用相同的场、矩阵和图像。示例针对上述单批次目录。

```bash
PAIR="$RUN/sub-01/FNIT_applywarp/1"
INPUT="$RUN/inputs/sub-01"
FSLOUTPUTTYPE=NIFTI applywarp --rel --interp=trilinear --datatype=float \
  --in="$INPUT/t1.nii" --ref="$INPUT/mean.nii" --warp="$PAIR/b0_to_bold.nii" \
  --premat="$PAIR/t1_to_b0.mat" --out=/data/fnit/applywarp_check.nii
```

[复测脚本](benchmark.py)同时接受单批次的 `sub-XX/FNIT_applywarp/1` 和原 5 批次的 `batchN/sub-XX/FNIT_applywarp/1`，批号为 `1 + (序号 - 1) % 5`。两种目录均在根目录下保留 `inputs/sub-XX`。参数 `--data` 是这一标准运行目录，`--out` 必须为新目录，`--device` 选 `cuda` 或 `cpu`，`--repeat` 是首次调用后的正整数重复次数，`--subjects` 接受一个或多个整数序号，省略时用 1 至 10。输出包括每人一张 NIfTI 和一份含核心文件哈希、逐次计时、各人评分与输出哈希的 `report.json`。

```bash
BENCH="$PWD/validation/applywarp_precision_1213"
OUTPUT=/data/fnit/applywarp_retest
# 单例
python "$BENCH/benchmark.py" --data "$RUN" --out "$OUTPUT/one" --subjects 1 --device cpu
# 全组。OLD 指向独立检出的旧版 d1b40d2f，两个进程运行同一份评测脚本。
OLD=/data/fnit/old_checkout
PYTHONPATH="$OLD/src:$OLD" python "$BENCH/benchmark.py" --data "$RUN" \
  --out "$OUTPUT/base" --repeat 3 --device cuda
python "$BENCH/benchmark.py" --data "$RUN" --out "$OUTPUT/final" --repeat 3 --device cuda
python "$BENCH/summarize.py" "$OUTPUT/base/report.json" "$OUTPUT/final/report.json"
python "$BENCH/panel.py" --data "$RUN" --baseline "$OUTPUT/base" \
  --current "$OUTPUT/final" --out "$OUTPUT/panel.png"
```

[统计脚本](summarize.py)依次接受同机旧版与新版的 JSON 文件。[作图脚本](panel.py)读取两份结果目录及标准运行目录，检查 sub-01 的文件哈希后保存 PNG。仅核算本页表格时无需重新运行影像处理。

```bash
for device in cpu cuda; do
  python "$BENCH/summarize.py" "$BENCH/$device-base.json" "$BENCH/$device-final.json"
done
python -m pytest -q tests/applywarp
```

含 FSL 和 CUDA 的完整套件 **220 项通过**。限定 CPU 时 177 项通过，43 项 CUDA 测试跳过。[新增回归](../../tests/applywarp/test_dense_precision.py)用独立最小二乘解检查两种存储手性、普通场与 intent 2006 的采样网格，并核验非单位 postmat 和顺序读取结果。
