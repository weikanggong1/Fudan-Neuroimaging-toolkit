# 四例独立扩散数据与 EDDY-CUDA 对照

[OpenNeuro ds003138 v1.0.1](https://doi.org/10.18112/openneuro.ds003138.v1.0.1) 是同一公开研究中未参与原十例测试的独立样本。[版本元数据](https://github.com/OpenNeuroDatasets/ds003138/blob/0c57cc4966e2e181fb3536405327a64f65f3d022/dataset_description.json) 标注 CC0。[原作者说明](https://github.com/OpenNeuroDatasets/ds003138/blob/0c57cc4966e2e181fb3536405327a64f65f3d022/README) 介绍了采集和研究设计。

## 选取与核验

按[参与表](https://github.com/OpenNeuroDatasets/ds003138/blob/0c57cc4966e2e181fb3536405327a64f65f3d022/participants.tsv)原顺序排除[原双壳十例](../../dmri_pipeline/public10_20261002/dataset_manifest.json)，取接下来的四位参与者，各只取一次 ses-1。划分在计算前固定，不按速度或误差换人。

| 编号 | 公开 ID | 用途 |
| --- | --- | --- |
| 1 | sub-82KK02214 | 开发 |
| 2 | sub-82KK02215 | 开发 |
| 3 | sub-82KK02217 | 留出 |
| 4 | sub-82KK02218 | 留出 |

[原始文件清单](cohort.json)记录 80 件公开文件的官方地址、Git 对象、大小和 SHA-256，合计 323,421,687 字节。每人包括 T1w 和侧车、三套 AP 壳层和各自的 bval、bvec、JSON，以及三个反向 PA b0 和 JSON。以固定 Git 树的原始 blob 校验元数据，以 git-annex 的大小和 MD5 校验影像，另核每个文件的 SHA-256。[冻结记录](frozen.json)包含四人的分组、全部准备后输入的 SHA-256 和前次核对结果。

核对了受试者公开编号和文件内容。四例 28 份影像之间无重复，与原 ds003138 的 70 份影像和 [ds000114 的 30 份影像](../../standard/ds000114.sha256)均未发现相同文件。匿名公开资料无法确认不同研究是否曾招募同一自然人。本轮也不检验跨中心泛化。

## 复测

在仓库根目录激活 FNIT 环境，把独立安装的 [FSL 2602.0 `eddy_cuda`](../gpu_reference.md) 放入 PATH。准备数据和审核无需 GPU。原软件测量使用一张预留的空闲 H200，示例为物理编号 0。共享节点建议使用[带设备锁的一键入口](../../standard/independent/README.md)。每项原始 EDDY 均使用独立输出目录。已经完成的数据请直接用审计入口，重跑时另选新目录。

```bash
set -euo pipefail
export PYTHONPATH="$PWD/src:$PWD"
export CUDA_VISIBLE_DEVICES=0
export FSLOUTPUTTYPE=NIFTI_GZ
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 FSL_NUM_THREADS=1
benchmark_root=$(mktemp -d)

# 固定清单获取、校验和生成四组标准输入。只生成开发集可加 --cases 1 2。
python -m validation.eddy.independent_1213.prepare --runs "$benchmark_root"

# 顺序执行四人，每次只占用选中的显卡。
for case_index in 1 2 3 4; do
  python -m validation.eddy.optimizations.20261213_h200.reference \
    --data "$benchmark_root/input/$case_index" \
    --out "$benchmark_root/eddy_cuda/$case_index" --threads 1 --timeout 10800
done

# 重验命令、计时、六件共同输入、四项原软件输出和 SHA-256。
python -m validation.eddy.independent_1213.audit \
  --runs "$benchmark_root" --out "$benchmark_root/cuda_verified.json"
```

Python 入口为 `from validation.eddy.independent_1213.prepare import prepare`，例如 `prepare(Path("/absolute/benchmark"), 1)`。运行目录参数 `--runs` 含原始公开 BIDS 缓存 `raw`、每例 FNIT 和原版共用的 `input/编号`、原版输出 `eddy_cuda/编号`。`--cases` 可选 1 至 4 的一个或多个不重复序号，默认全体。`audit --out` 要求新的 JSON 路径，只包含核验后的时间、输入输出摘要和编号。验证脚本核对固定的 EDDY-CUDA 二进制 SHA-256、进程显存采样及设备型号。审计历史 CPU 结果时，向 `audit` 额外传入 `--backend cpu`，读取 `eddy_cpu/编号`。

| 共同输入 | 形状和含义 |
| --- | --- |
| `dwi.nii` | 120 × 120 × 68 × 52，2 mm 各向同性，AP 前两壳按原始顺序拼接，无空间裁剪。含两张 b0、20 个 b1000 和 30 个 b2000 方向。 |
| `mask.nii` | 两张 AP b0 均值经截尾、Otsu、最大连通域和填孔得到的公共前景。 |
| `bvec`、`bval` | 梯度矩阵 3 × 52 和 b 值 1 × 52，b0 方向为零，非 b0 梯度单位长度误差小于 2×10⁻⁶。 |
| `acqparams.txt`、`index.txt` | 两行相位方向 j− 与 j，读出时间 0.126134 秒。52 帧索引均对应第 1 行。 |
| `b0_pair.nii`、`T1w.nii.gz` | 第一壳 AP/PA 两张 b0 与同次 T1w，仅供其他独立测试，双壳 EDDY 不读取 TOPUP 场或 T1。 |

原软件调用使用 `eddy_cuda diffusion`，根据前三行输入生成实际文件路径。固定 `--flm=quadratic --slm=linear --resamp=jac --niter=2 --fwhm=4,0 --ff=10 --initrand=12345 --nvoxhp=1000 --repol --nthr=1`，单例超时为 10800 秒。原版进程墙钟包含启动、读写、计算，不计下载、准备、排队和校验。输出为 `native.nii`、旋转梯度、52 × 16 参数表和 52 × 68 离群切片标记，另有 `reference.json` 保存命令、时间和摘要。候选与原版应逐人配对，开发和留出结果分开汇总。原版方法、输出视野及比较规则见[原 52 帧优化报告](../optimizations/20261213_h200/README.md)和 [FSL EDDY 文档](https://fsl.fmrib.ox.ac.uk/fsl/docs/diffusion/eddy/index.html)。

## 核验实现

当前 EDDY 在运动估计结束后按扩散壳复核离群切片。测量和评分自动核对计时脚本、CUDA/TF32、迭代参数以及 `metadata.json` 与 `fnit.eddy_qc.json` 的 `outlier_check` 字段。现行工具只为这一实现计分。既往消融数据请查阅[历史分组汇总](../../standard/independent/summary-three/summary.csv)。

## 单项评分

`--data` 是某人的 `input/编号`。`--reference` 是同人的独立 EDDY-CUDA 结果目录。`--candidate` 是 [measure.py](../optimizations/20261213_h200/measure.py) 的输出根目录，必须包含 `metadata.json` 和首次实测的 `1/timing.json`。`--out` 为新建的配对 JSON。`--source` 可指向候选版本实际使用的 `src/fnit/eddy` 目录，逐文件复核 Python 源码及文件列表。省略时保留测量回执中的实现摘要，`source_checked=false`。调用者须自行确保 FNIT 候选与原版参考来自同一台评估机器。

```bash
# 示例使用开发样本 1。GPU 进程以当前仓库代码运行，CPU 评分进程仅读取结果。
case_index=1
candidate="$benchmark_root/eddy_gpu/$case_index"
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python -m validation.eddy.optimizations.20261213_h200.measure \
  --data "$benchmark_root/input/$case_index" --out "$candidate"
python -m validation.eddy.independent_1213.score \
  --data "$benchmark_root/input/$case_index" \
  --reference "$benchmark_root/eddy_cuda/$case_index" \
  --candidate "$candidate" --source "$PWD/src/fnit/eddy" --out "$candidate/paired.json"
```

先验证采集、分组、六件共同输入、原版命令文本、EDDY-CUDA 二进制摘要与 H200 进程回执和完整输出摘要，再核验候选的测量脚本、CUDA/TF32、两轮参数、10 份结果及 QC。复用同一目录、硬链接或符号链接作为两端结果会被拒绝。外部软件只在原版独立测量中运行。

| JSON 字段 | 含义 |
| --- | --- |
| `fnit_s`、`reference_s`、`ratio` | 同一人第一轮 FNIT 同步 API 墙钟、FSL 进程墙钟及 EDDY-CUDA 秒数 / FNIT 秒数 |
| `default.image`、`image_full` | 公共前景内及全图的 MAE、RMSE、P99、最大绝对误差和 Pearson r。与[原始评分](../optimizations/20261213_h200/compare.py)的前景规则一致。 |
| `default.motion`、`default.bvecs` | 参数表前 6 列给出平移 MAE（mm）和旋转 MAE（rad）。另比较全部旋转后 bvec 分量。 |
| `bvec_angle_deg` | 排除 b0 后的有向梯度角差。按全部 DWI、b1000、b2000 统计均值、中位数、P95 和最大角度。 |
| `default.outliers`、`outlier_slices` | 每个“帧、切片”组合为一次判定，原版 FSL 为参照。`all` 含 52 × 68 项，`b0` 为 2 × 68 项，`dwi` 为 50 × 68 项，`b1000`、`b2000` 各为 20 × 68、30 × 68 项。报告两端正例数、TP、FP、FN、TN 和正例 Dice。Dice 为 2TP / (2TP + FP + FN)，两端均无正例时为 null。 |
| `hashes`、`meta`、`outputs`、`fsl` | 配对凭据、候选源码及输入、FNIT 输出、原版二进制和输出摘要。 |
