# EDDY 三次样条逐轴复核

比较 [760d6eea 的 PyTorch 实现](https://github.com/weikanggong1/Fudan-Neuroimaging-toolkit/blob/760d6eea8b92750520e550832e6e720bbfbde445/src/fnit/eddy/fsl2111_strict/spline.py)与[当前预滤波和采样](../../../../../src/fnit/eddy/fsl2111_strict/spline.py)。[CUDA 内核](../../../../../src/fnit/eddy/fsl2111_strict/_spline_cuda.py)并行处理不同的线，每条线仍按原顺序以 float64 递推，关闭乘加融合，轴末写回 float32。

[实测记录](report.public.json)来自同一名 OpenNeuro ds003138 受试者的两种输入。每批至多 4 帧，沿 X、Y、Z 依次比较每个中间张量，再把通过检查的结果传给下一轴。22 帧与 52 帧分别检查 9,123,840 和 152,755,200 个系数，所有批次均满足 `torch.equal`。裁切帧取自完整扫描。

| 输入网格及帧数 | 三轴预滤波（毫秒） | 周期采样（毫秒） | 镜像采样（毫秒） |
| --- | ---: | ---: | ---: |
| 48×120×24，22 帧 | 10.574 → 0.2015 | 3.297 → 2.608 | 3.497 → 2.601 |
| 120×120×68，52 帧 | 16.763 → 0.2162 | 3.462 → 2.712 | 3.496 → 2.650 |

表中为 H200 上首帧旧版 → 新版的 7 轮中位数。先比较一次输出，再交替执行两版，计时前后同步 CUDA，排除加载和预热。采样只用首帧真实系数，三轴坐标均减 0.45 体素以检查边界，计时不含预滤波。以上数据只描述单个步骤，完整 EDDY 与原软件的对比另计。

## 复核命令

在仓库根目录执行。仅核查记录、计时中位数和源码哈希时，运行第一条命令即可，无需 GPU。

```bash
python validation/eddy/optimizations/20261213_h200/spline/verify_spline.py --check-record

# 使用项目 Conda 环境。保留包含基线提交的 Git 历史。
export PYTHONPATH="$PWD/src:$PWD"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
bench=$(mktemp -d)
git show 760d6eea8b92750520e550832e6e720bbfbde445:src/fnit/eddy/fsl2111_strict/spline.py > "$bench/base.py"

# 只准备和核验两份真实 DWI，不做全流程校正
full=$(python -m validation.standard.prepare_advanced_dwi \
  --cache "$bench/cache" --out "$bench/full" --case 1 | tail -n 1)
reduced=$(python -m validation.standard.prepare_advanced_dwi \
  --cache "$bench/cache" --out "$bench/reduced" --case 1 --reduced-eddy | tail -n 1)
python validation/eddy/optimizations/20261213_h200/spline/verify_spline.py \
  --baseline "$bench/base.py" --reduced "$reduced" --full "$full" --out "$bench/check.json"
python -m pytest -q tests/eddy/test_spline_cuda.py
```

`--baseline` 是原提交中的单文件。`--reduced` 和 `--full` 分别指向[数据准备命令](../../../../standard/advanced_dwi.md)生成的两个目录，均读取 `dwi.nii`，以 SHA-256 校验。`--out` 新建 JSON，记录输入和源码哈希、各轴检查数、各轮计时、毫秒中位数与 PyTorch 峰值分配字节数。原始执行记录经去路径整理，公开脚本复现相同的检查和计时步骤。

[单元测试](../../../../../tests/eddy/test_spline_cuda.py)覆盖短轴、非连续数据、预滤波精度、梯度和 dtype 回退，以及周期与镜像边界。屏蔽 GPU 时 3 项通过、7 项跳过，CUDA 可见时 10 项全部通过。
