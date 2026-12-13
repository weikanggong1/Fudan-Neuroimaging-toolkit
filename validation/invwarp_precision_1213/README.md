# InvWarp 非线性反场复测

[功能说明与结果](../../docs/invwarp/README.md)记录分片求解、原三线性回代、时间和图像。基线为 `d1b40d2f`。候选按仓库中的 `src/fnit/invwarp` 加载。两版共用同一进程中的读取、几何和采样辅助函数。脚本检查基线核心文件 SHA-256，只从可信的基线检出加载 Python 代码。

## 准备数据及原版

在候选仓库根目录激活项目环境，按[标准队列](../standard/README.md)获取并核验 OpenNeuro ds000114 v1.0.2。原软件命令只在准备输入和独立参考阶段执行。已有合格的标准运行和参考回执可跳过此步。

```bash
export PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=4
export BIDS=/data/ds000114                # 已核验的公开 BIDS 根目录
export RUN=/data/invwarp-precision        # 复测工作目录
export DATA="$RUN/standard"               # 标准运行或已有的 batch1 至 batch5 父目录
export REF="$RUN/invwarp-reference"        # 仅保存原版系数反场和计时
export BASE=/data/fnit-d1b40d2f            # 可信的基线检出根目录
export CHECK="$PWD/validation/invwarp_precision_1213"
python -m validation.standard.run --data "$BIDS" --out "$DATA" \
    --function FNIT_fnirt FNIT_invwarp --device cuda:0
python "$CHECK/compare.py" --prepare --data "$DATA" --reference "$REF"
```

每个受试者的 `FNIT_fnirt/1/` 包含 BOLD 首帧 `first.nii` 和以第 2–10 帧均值为目标的 FSL `native_coeff.nii`。原版使用这两个输入生成 `$REF/sub-NN/native.nii` 和 `timing.json`。参考时间包含原版命令启动、读取、计算和保存。仿射场直接复用 `FNIT_invwarp/1/` 及标准缓存 `inputs/sub-NN/b0.nii`。

## 一次运行两版

```bash
# 默认运行 10 人的系数场与仿射场。每个 --out 都要指向新目录。
python "$CHECK/compare.py" --data "$DATA" --reference "$REF" \
    --baseline "$BASE" --out "$RUN/gpu"
# 只测第 8 人的系数反场
python "$CHECK/compare.py" --data "$DATA" --reference "$REF" \
    --baseline "$BASE" --out "$RUN/one" --subjects 8 --tasks spline
# 独立 CPU 复测
python "$CHECK/compare.py" --data "$DATA" --reference "$REF" \
    --baseline "$BASE" --out "$RUN/cpu" --device cpu --tasks spline
# 从真实第 8 人与第 1 人的本地图像复现图例
python "$CHECK/plot.py" --data "$DATA" --results "$RUN/gpu" --out "$RUN/figure.png"
```

| 参数 | 含义 |
|---|---|
| `--data`、`--reference` | 标准运行和 FSL 反场参考的根目录 |
| `--prepare` | 只运行原版系数反场参考，写入新建的受试者目录 |
| `--baseline`、`--out` | 旧版检出根目录和复测新目录，仅比较阶段使用 |
| `--tasks`、`--subjects` | 可选 `spline`、`affine` 中一项或两项，编号 1–10，可指定多名 |
| `--device` | `cuda:0` 或 `cpu`，GPU 使用 20 GB 分配器上限 |
| 图例脚本的 `--results`、`--out` | 带本地质控图的结果目录和 PNG 路径 |

## 读数

- [主机 H200](h200.json)、[另一台 H200](h200_replay.json) 和 [CPU](cpu.json) 保留逐次时钟、输入和输出 SHA-256、各病例最大差索引、误差计数、质控和汇总。两台 GPU 各自以本机旧版为对照。仅第一台可与同机既有原版时钟计算速度比。第二台复用同一参考，不计算跨机加速比。
- 每版执行一次首轮和三次重复，每轮交替先后顺序。检查首次与最后一次文件 SHA-256 一致，最后一轮在计时外评分。逐人取三轮中位数，再跨人取中位数。`old_over_new` 先逐人相除，再汇总。
- `spline-N-old-qc.nii` 与 `spline-N-new-qc.nii` 的第一个通道为相对原版反场的向量距离，第二个通道为独立 CPU 对保存结果的三线性回代残差，单位均为 mm。逐体素图与完整反场留在本机。公开报告中的 `above_001mm` 与 `above_1mm` 包含恰好等于给定界值的体素。
- 默认 30 次、0.01 mm。分片求解完成与最终反场通过原三线性门槛是两个判据。全图指标不剔除未解点、外推点和局部大误差。
