# 十人双壳扩散评估

[OpenNeuro ds003138 v1.0.1](https://openneuro.org/datasets/ds003138/versions/1.0.1) 的十名参与者各取一次 `ses-1` 采集。名单、许可和来源见[固定清单](../../dmri_pipeline/public10_20261002/DATASET.md)。这是独立的扩散队列，分母与 ds000114 分开。

## 一键评估和单项评估

在仓库根目录激活 FNIT 环境，按[原版环境说明](../advanced_dwi.md)单独准备 FSL 和 AMICO 2.0.3。将 FSL 的 `topup` 2203.5 和 [`eddy_cuda` 2602.0](../../eddy/gpu_reference.md) 加入 PATH。AMICO 解释器必须使用绝对路径。共享节点上以 `nvidia-smi` 列出的 H200 物理编号为准。

```bash
export PYTHONPATH="$PWD/src:$PWD"
export FNIT_AMICO_PYTHON="/absolute/path/to/amico/bin/python"
benchmark_root=$(mktemp -d)

# 十人三项。逐例准备、计时、复核，EDDY 两端串行使用所选 H200。
python -m validation.standard.dwi10.run --gpu 0 \
  --runs "$benchmark_root/raw_and_runs" --out "$benchmark_root/all"

# 只测清单第 2 人的 NODDI。首次独立复测应指定新的 --runs。
python -m validation.standard.dwi10.run --gpu 0 \
  --runs "$benchmark_root/one_run" --out "$benchmark_root/one_score" \
  --cases 2 --tasks noddi

# 仅读取已有数据，重新核验和计分。可与分开运行的 CPU/GPU 队列并用。
python -m validation.standard.dwi10.verify --runs "$benchmark_root/raw_and_runs" \
  --out "$benchmark_root/rescore" --cases 1 2 3 4 --tasks topup eddy noddi
```

Python 也可调用同一入口。下例沿用当前环境的验证软件配置。

```python
from pathlib import Path
import subprocess
import sys

# H200 物理编号为 0，独立测第一人与第二人的 TOPUP。
benchmark_folder = Path("two_scans").resolve()
subprocess.run([sys.executable, "-m", "validation.standard.dwi10.run",
                "--gpu", "0", "--cases", "1", "2", "--tasks", "topup",
                "--runs", str(benchmark_folder / "runs"),
                "--out", str(benchmark_folder / "scores")], check=True)
```

| 参数 | 含义 |
| --- | --- |
| `--runs` | 原始 BIDS 缓存、准备后的输入、候选与原软件各自的输出和计时回执。沿用同一路径会跳过已写完回执的步骤并重新计分。崩溃留下的不完整文件不会被覆盖，重跑该例请换新目录。 |
| `--out` | 新建的验收目录，含逐例 JSON 及汇总 `verified.json`。保存输入输出 SHA-256、校验后的计时和指标。 |
| `--gpu` | 运行时指定一个 H200 物理编号。使用同机协作锁、TF32 和 20 GB PyTorch 分配上限。排队不计入函数时间。 |
| `--cases` | 从 1 开始的清单序号，可用空格列出多个，默认 1 至 10。 |
| `--tasks` | 可选 `topup`、`eddy`、`noddi` 中的任意组合，默认三项。只选 NODDI 时会生成一次上游 FNIT EDDY 结果，不启动原版 EDDY。 |
| `verify --watch` | 每隔指定秒数核对未完成的配对，直至指定范围全部完成。默认 0，只检查一次，未完成以非零状态退出。 |
| `verify --previous` 和 `--eddy-previous` | 可同时提供早期首例双壳评估根目录和 [EDDY 优化评估](../../eddy/optimizations/20261213_h200/README.md)根目录，按已发布回执交叉核对首例，并要求本次 EDDY 数据全部匹配同一历史实现。复测当前实现请省略这两个参数，避免混合版本。 |

## 计时和精度

- TOPUP 从第一壳 AP b0 和反向 PA b0 估计场图，九层各至多两步。比较全图场强、校正 b0 和六个运动参数。
- EDDY 使用 120 × 120 × 68 × 52 的完整双壳数据，关闭 TOPUP，采用两轮更新、4 和 0 mm 平滑、种子 12345 和默认 `fsl_cuda` 视野。比较同一前景掩膜内的校正 DWI、旋转梯度、运动和离群切片。独立原版用 `eddy_cuda diffusion --nthr=1`，回执放入 `eddy_cuda/编号`。脚本核对二进制、命令及 GPU 显存采样。新测量逐文件核对当前源码、计时脚本和配准后分壳复核的 QC。显式导入历史首例时，整组 EDDY 按[历史首例回执](../../eddy/optimizations/20261213_h200/full52.json)检查旧实现。
- NODDI 两端使用同一次 FNIT EDDY 输出、旋转梯度、原始 b 值和相同掩膜。原版 AMICO 每次重建响应核，以四线程计算。比较掩膜内 NDI、ODI、FWF 及 RMSE。
- FNIT 记录 CUDA 同步后的 API 时间，含读写。独立原版记录子进程墙钟，含启动、读写。三个任务均使用第一轮计时，逐人计算原版秒数除以 FNIT 秒数，再取中位数。首例沿用历史计时时会单独标注 `reused`。完整的三壳 117 帧 dMRIPipeline 另行计时。
- `verified` 是已核验的受试者与任务配对数，`expected` 是本次所选配对总数。`complete` 只表示选择范围内完成，`full_cohort` 需要十人三项全部通过。原始输出中发现非有限值、网格不符或校验值改变会中止计分。

三项的原软件参数与参考文献见[双壳验证说明](../advanced_dwi.md)和[完整视野 EDDY 说明](../../eddy/optimizations/20261213_h200/README.md)。原软件只在独立验证子进程中执行。可运行 `python -m pytest -q validation/standard/dwi10` 检查协议和失败处理。
