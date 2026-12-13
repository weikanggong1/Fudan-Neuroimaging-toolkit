# BEDPOSTX 逐跳加速复测 · 2026-12-13

[函数和结果总览](../../../../docs/bedpostx/README.md) · [短链 10 人](short.json) · [长链 10 人](long.json) · [双壳单例](multishell.json)

## 运行环境

在项目根目录使用 [FNIT Conda 环境](../../../../README.md#安装)。独立参考需要 [FSL xfibres](https://fsl.fmrib.ox.ac.uk/fsl/docs/diffusion/bedpostx.html)。参考程序只用于评价。真实运行采用共享 NVIDIA H200、Python 3.12.3、PyTorch 2.10.0a0、float32、允许 TF32，PyTorch 分配器上限为 19 GB。使用同机 CPU xfibres 两个并发进程，每个设 1 个 OMP 线程。候选程序逐例串行，CPU 辅助线程设为 4。共享负载和文件缓存会影响绝对时间。

在 [OpenNeuro ds000114 v1.0.2](https://doi.org/10.18112/openneuro.ds000114.v1.0.2) 的每位受试者 DWI 中央取 8×8×8 个体素，使用全 71 帧，固定同一梯度表和掩膜。没有按纤维强度筛选。原始单壳 DWI 未作运动和畸变校正，目的为检验同输入拟合。短链保留 20 个样本，长链保留 50 个样本。每例使用两个随机种子运行原版。只将第一个种子的时间用作比较，第二个种子用于估计原版自身的随机波动。

## 复现十人配对

```bash
export PYTHONPATH="$PWD/src:$PWD"
export DATA=/data/fnit/ds000114
export WORK=/data/fnit/bedpostx-check
export V=validation/bedpostx/optimizations/20261213_h200
mkdir -p "$WORK"

# 准备相同的 DWI、梯度表和中央 8³ 输入。若已有标准运行目录，直接指定 STANDARD_RUN。
python -m validation.standard.prepare_data --data "$DATA" --workers 3
export STANDARD_RUN="$WORK/standard"
python -m validation.standard.run --function FNIT_bedpostx --data "$DATA" --out "$STANDARD_RUN"

# 固定旧模块，只用于比较。浅克隆需先取得该提交的历史。
git show 760d6eea8b92750520e550832e6e720bbfbde445:src/fnit/bedpostx/core.py > "$WORK/core_before.py"

export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 NUMBA_NUM_THREADS=4
for protocol in short long; do
  OMP_NUM_THREADS=1 python "$V/reference.py" --standard-run "$STANDARD_RUN" \
    --out "$WORK/fsl" --protocol "$protocol" --jobs 2
  OMP_NUM_THREADS=4 python "$V/benchmark.py" --standard-run "$STANDARD_RUN" \
    --out "$WORK/fnit" --protocol "$protocol" --baseline-core "$WORK/core_before.py"
  python "$V/benchmark.py" --standard-run "$STANDARD_RUN" --out "$WORK/fnit" \
    --protocol "$protocol" --reference "$WORK/fsl" --report "$WORK/$protocol.json"
done
python "$V/plot.py" --out "$WORK/fnit" --reference "$WORK/fsl" \
  --reports "$WORK" --image "$WORK/f2.png"
```

| 参数 | 含义 |
| --- | --- |
| `--standard-run` | 单批次 `run` 结果根目录，按 `sub-XX/FNIT_bedpostx/1/roi` 读取输入。使用 `suite` 时应指定其中的 `standard` 子目录。 |
| `--protocol` | `short` 为 200 步预热加 200 步采样，每 10 步保存一次。`long` 为 1000 加 1250，每 25 步保存一次。均为模型 1，两纤维。 |
| `--cases` | 可选，空格分隔的 1 至 10 中的不同数字，默认全部。参考、拟合和审计使用相同名单。作图需包含第 1 人。 |
| `--out` | 当前程序的工作目录。不同软件分目录，拒绝重复写入同一病例。 |
| `--jobs` | 原版的并发进程数，默认 1。 |
| `--baseline-core` | 旧实现的独立源码路径，先核对固定 SHA-256。传入时执行配对拟合。 |
| `--reference`、`--report` | 独立参考根目录和新建的结果 JSON 路径。核验输入、两端输出及回执，只做数值分析。 |
| `--reports`、`--image` | 读取短链和长链结果 JSON 的目录以及输出 PNG 路径。 |

## 复现默认三纤维模型

已用 [EDDY 6c4ea9e9 的新版输出](../../../eddy/optimizations/20261213_h200/README.md#核对-bedpostx-的上游输入)核对这次双壳输入，校正信号、旋转梯度、b 值和掩膜共 4 份 SHA-256 均匹配。

另测 [OpenNeuro ds003138 v1.0.1](https://openneuro.org/datasets/ds003138/versions/1.0.1) 第 1 人。按[双壳输入说明](../../../standard/advanced_dwi.md)取得原始 52 帧并进行 FNIT EDDY 校正。`--prepare` 要求与该次记录的信号、旋转梯度、b 值及掩膜哈希相同。更新 EDDY 后应保留或在原版本重建这套固定输入，不能将新数据当成本次对照。双方使用全部 52 帧和中央 512 个有效体素。模型 2、三纤维、1000 + 1250 步，每 25 步保存。

```bash
# case_dir 为上述双壳准备命令末行的受试者目录
python "$V/multishell.py" --out "$WORK/model2" --prepare "$case_dir"
for seed in 8665904 8665905; do
  OMP_NUM_THREADS=1 python "$V/multishell.py" --out "$WORK/model2" --reference-seed "$seed" &
done
wait
OMP_NUM_THREADS=4 python "$V/multishell.py" --out "$WORK/model2" --baseline-core "$WORK/core_before.py"
python "$V/multishell.py" --out "$WORK/model2" --report "$WORK/multishell.json"
```

`--reference-seed` 只运行该种子的 xfibres。`--prepare`、`--reference-seed`、`--baseline-core` 和 `--report` 四种模式互斥。所有输出写入独立的 `--out` 目录或指定报告，输入保持不变。

### 复核方向角

三套结果都生成后，可按同一纤维编号核对后验主轴。这里 `--out` 和 `--reference` 分别指向单壳 FNIT 和原版目录，`--multishell` 指向双壳结果，`--reports` 是包含上述三份 JSON 的目录。

```bash
python "$V/directions.py" --out "$WORK/fnit" --reference "$WORK/fsl" \
  --multishell "$WORK/model2" --reports "$WORK"
```

[directions.json](directions.json) 在所有人的裁剪体素中合并统计。夹角定义为两条单位方向向量点积绝对值的反余弦，单位为度。分别报告全部体素以及两端该纤维分数同时 ≥ 0.1 时的中位角度，后者同时给出实际体素数。这个阈值不参与拟合，也不用于筛选分数图相关或绝对误差。

## 计时与核验

- 单壳两端 FNIT 在同一 Python 进程中分别预热，并按受试者序号交替先后顺序。双壳单例先测旧版。两端使用同一块 GPU、相同随机种子及提案顺序。每次测量都重新初始化、重新捕获适用的计算图、计算后验并写盘。旧版用原项目的逐算子 CUDA 路径，避开本机不兼容的 Inductor。测量范围不含首次导入 Python 包和 CUDA 上下文启动。
- `seconds` 为端到端调用秒数，`init_s` 为张量初始化，`sampling_s` 包含状态与样本缓存准备、适用的图捕获和全部 MCMC 步骤。`io_and_post_s` 为剩余耗时，包含文件读写、排序、方向轴后处理和调度。各阶段单独取中位数，数值不必加和到总时间。原版时间包括 xfibres 启动、拟合和原生写出，未获得可配对的原版内部分步时钟。FNIT 另写合并格式样本和方向图。此处不计 bedpostx 的作业调度。
- `baseline_ratio` 和 `fsl_ratio` 分别为旧版和原版用时除以新版用时，跨人按配对比中位数报告。`peak_bytes` 和 `reserved_bytes` 是 PyTorch 分配器的分配与保留峰值。`identical_files` 只计入前后两个 CUDA 实现逐文件 SHA-256 相同的 NIfTI，不含时间记录。
- `scores` 在所有 512 个体素比较后验均值。每张图报告相关系数、平均绝对误差、均方根误差、绝对误差第 99 百分位及最大值。`fnit` 对比新版和原版首个种子，`fsl_repeat` 对比原版两个种子。数据只覆盖中心小区域，无全脑性能或收敛结论。
