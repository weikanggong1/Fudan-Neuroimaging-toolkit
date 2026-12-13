# 额外双壳采集的 TOPUP、EDDY 和 NODDI

十人评估请用[完整视野的复现脚本](dwi10/README.md)。脚本可单测一个人或一个函数，分别保存原软件和 FNIT 的耗时与逐人精度。EDDY 使用独立的 H200 原版。

**后续复测**　[EDDY 优化报告](../eddy/optimizations/20261213_h200/README.md)补齐下文首轮超时的 52 帧原版对照，附三次新旧配对和端点规则对比。[BEDPOSTX 双壳对照](../bedpostx/optimizations/20261213_h200/README.md)使用同一例的固定校正信号及旋转梯度。下表保留初次运行的时间和输出。

标准十人来自 ds000114，缺少反向相位编码、完整读出参数和第二个扩散加权壳层。本页独立使用 [OpenNeuro ds003138 v1.0.1](https://openneuro.org/datasets/ds003138/versions/1.0.1) 的首例 `ses-1`。该公开数据采用 CC0 许可。参与本页三项测试的只有一人，不能合并到标准十人的分母。[冻结清单及数据说明](../dmri_pipeline/public10_20261002/DATASET.md)记录了选择规则、原作者和下载地址。

## 准备与复测

以下命令在仓库根目录、已激活 FNIT 的环境中执行。先将独立安装的 FSL `topup` 和 [`eddy_cuda`](../eddy/gpu_reference.md) 加入 PATH。为 AMICO 2.0.3 单独准备 Python 3.12 环境，依赖只供参考端使用。

```bash
set -eo pipefail
export PYTHONPATH="$PWD/src:$PWD"
export CUDA_VISIBLE_DEVICES=0 FSLOUTPUTTYPE=NIFTI_GZ
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 FSL_NUM_THREADS=4
benchmark_root=$(mktemp -d)
python -m venv "$benchmark_root/amico"
export FNIT_AMICO_PYTHON="$benchmark_root/amico/bin/python"
"$FNIT_AMICO_PYTHON" -m pip install dmri-amico==2.0.3 dipy==1.11.0 numpy==1.26.4 nibabel==5.4.2 setuptools==80.9.0

# 从 OpenNeuro 下载并核验 18 件 DWI 和反向编码 EPI 文件。
# 直接用 FNIT 校正完整 52 帧，两个 NODDI 实现都读取这一次的信号和梯度。
case_dir=$(python -m validation.standard.prepare_advanced_dwi \
  --cache "$benchmark_root/bids" --out "$benchmark_root/inputs" --case 1 \
  --make-correction --device cuda:0 | tail -n 1)
python -m validation.standard.run --extras "$case_dir" --out "$benchmark_root/full" \
  --function FNIT_topup FNIT_noddi --device cuda:0 --timeout 720

# 对同一例另取 22 帧、裁切相同空间范围，分别交给 EDDY 的两个实现。
eddy_dir=$(python -m validation.standard.prepare_advanced_dwi \
  --cache "$benchmark_root/bids" --out "$benchmark_root/reduced" --case 1 --reduced-eddy)
python -m validation.standard.run --extras "$eddy_dir" --out "$benchmark_root/eddy" \
  --function FNIT_eddy --device cuda:0 --timeout 720
```

`--cache` 是原始 BIDS 文件的缓存目录。`--out` 指向准备时的父目录或评估时的新运行目录。`--case` 为清单中从 1 开始的序号，范围 1 至 10。准备命令末行打印单人目录。`--make-correction` 独立运行 FNIT EDDY，原版 EDDY 超时不影响这一步。如有同一受试者完整 52 帧的已配对结果，可改传 `--eddy-run` 和该运行根目录。脚本会核对首轮回执、六件输入及两件输出的摘要。`--reduced-eddy` 生成缩减数据。这三个准备选项互斥。

`--extras` 直接指定单人目录，不能同时传入 `--data` 或 `--subject`。`--function` 可只保留一个函数。`--device` 选择 FNIT 计算设备。`--timeout` 限制单个原软件进程的秒数。独占时无需锁，共享 GPU 时可给准备及评估命令都加上 `--gpu-lock` 和同机协作进程约定的文件路径。实际参数、耗时、逐项误差见每轮的 `record.json`，原软件日志在 `reference.log`。

如需在完整 52 帧上一次测试三项，可在完成 `--make-correction` 后另运行以下命令。建议给 EDDY 预留充足时间。

```bash
python -m validation.standard.run --extras "$case_dir" --out "$benchmark_root/all" \
  --device cuda:0 --timeout 7200
```

## Python 调用

```python
from pathlib import Path
from validation.standard.run import main

# 指定准备命令末行返回的完整单人目录，结果写入新目录。
acquisition = Path("/path/to/inputs") / "sub-82KK02101"
exit_status = main(["--extras", str(acquisition), "--function", "FNIT_topup",
                    "--out", "topup_result", "--device", "cuda:0"])
if exit_status:
    raise RuntimeError("TOPUP 配对失败，请查看结果目录的 error.txt")
```

## 输入与计时边界

| 文件 | 定义 |
| --- | --- |
| `b0_pair.nii` | 第一壳的首张 AP b0 和同壳 PA EPI，依序合成 120 × 120 × 68 × 2 的 float32 影像 |
| `acqparams.txt` | 两行分别对应 AP 和 PA。前三列来自 `PhaseEncodingDirection` 的 j− 和 j，末列为侧车 `TotalReadoutTime` 的 0.126134 秒 |
| `dwi.nii`、`bval`、`bvec` | 顺序拼接 AP 第一、二壳，共 52 帧。含两张 b0、20 个约 b1000 和 30 个约 b2000 的方向。b 值为一行，单位 s/mm²，方向为 3 × 52 |
| `index.txt` | 各帧对应采集表的行号，从 1 起。52 帧均为 AP，全部使用第一行 |
| `mask.nii` | 两张 AP b0 的均值经截尾、Otsu、最大连通域和填孔生成二值前景，同一掩膜供两端使用 |
| `corrected.nii`、`corrected.bvec` | 同一次 FNIT EDDY 的输出影像和旋转后的方向。两端固定读取这组数据，NODDI 只测拟合 |
| `provenance.json` | 原始输入和准备后输入的 SHA-256 及数据来源 |

**TOPUP** 使用九层 b02b0 参数，各层最多两次更新。FSL 和 FNIT 都输出场图、运动参数、校正 b0 以及样条系数。比较全图场强、两帧校正影像和运动参数。运动文件前三列为平移，后三列为旋转，分开报告毫米和弧度。两帧均计入，第一帧是固定参考。

**EDDY** 取 AP 拼接序列中从 0 开始的第 0–10 和 21–31 帧，每壳各一张 b0 和十个方向。按 Python 切片 `[36:84, :, 22:46]` 裁切信号和掩膜，保留完整的相位编码轴。两端使用相同的 48 × 120 × 24 × 22 数据和相同的采集表，同步选取梯度、b 值及采集表行号。帧号及裁切范围写入 `provenance.json`。这项测试不读取 TOPUP 形变，单独检验体积运动和涡流校正。两端都用二次涡流模型、线性壳层模型、Jacobian 重采样、离群替换、首帧参考和 12345 随机种子。两轮平滑半峰全宽为 4、0 mm。比较前景中的校正信号、全部旋转梯度和 22 × 16 参数表的前六列，分别统计前三列平移和第 4 至 6 列旋转。当前原版和 FNIT 所依据的 EDDY 版本不同，固定种子也不能保证内部采样完全一致。

**NODDI** 比较 AMICO 路径，b 值取整步长和 b0 阈值均为 100 s/mm²。原版单独进程按 500 方向、12 阶球谐预计算旋转矩阵并重新生成响应核，采用 OLS 主方向，正则化系数为 0.5 和 0.001。FNIT 每批处理 100 个查找表方向。双方计时含输入、拟合及写盘，原版含解释器启动和专用旋转矩阵准备。比较掩膜内的 NDI、ODI、FWF 和拟合 RMSE，不比较正负可互换的主方向向量。

## 原软件调用

命令使用前面生成的两个目录。完整参数由 [advanced_dwi.py](advanced_dwi.py) 生成。

```bash
checkout="$PWD"
adapter="$checkout/validation/standard/advanced_dwi.py"
export FSLOUTPUTTYPE=NIFTI
out=$(mktemp -d)
cd "$case_dir"
topup --imain=b0_pair.nii --datain=acqparams.txt --out="$out/native" \
  --fout="$out/native_field" --iout="$out/native_pair" --logout="$out/topup.log" \
  --warpres=20,16,14,12,10,6,4,4,4 --subsamp=2,2,2,2,2,1,1,1,1 \
  --fwhm=8,6,4,3,3,2,1,0,0 --miter=2,2,2,2,2,2,2,2,2 \
  --lambda=0.005,0.001,0.0001,0.000015,0.000005,0.0000005,0.00000005,0.0000000005,0.00000000001 \
  --ssqlambda=1 --regmod=bending_energy --estmov=1,1,1,1,1,0,0,0,0 \
  --minmet=0,0,0,0,0,1,1,1,1 --splineorder=3 --numprec=double --interp=spline --scale=1
cd "$eddy_dir"
eddy_cuda diffusion --imain=dwi.nii --mask=mask.nii --acqp=acqparams.txt \
  --index=index.txt --bvecs=bvec --bvals=bval --out="$out/eddy" \
  --flm=quadratic --slm=linear --resamp=jac --niter=2 --fwhm=4,0 \
  --ff=10 --initrand=12345 --nvoxhp=1000 --repol --nthr=1
cd "$case_dir"
"$FNIT_AMICO_PYTHON" -I -B "$adapter" --amico "$case_dir/corrected.nii" \
  "$case_dir/mask.nii" "$case_dir/corrected.bvec" "$case_dir/bval" "$out/amico"
cd "$checkout"
```


## 2026-12-13 历史单例结果（原软件 CPU）

FNIT 0.17.0 在共享 NVIDIA H200 上启用 TF32，PyTorch 设为 2 个 CPU 线程。FSL 和 AMICO 在同一台机器的 CPU 上运行。每项只测一轮。耗时从进入 FNIT 的调用或启动原软件进程开始，到输出写盘且 GPU 同步结束。两端都排除共同的数据准备和离线评分。速度比按原软件耗时除以 FNIT 耗时计算。

| 单项和输入 | FNIT 秒 | 原软件秒 | 速度比 | FNIT 峰值分配 MiB | 一致性 |
| --- | ---: | ---: | ---: | ---: | --- |
| TOPUP，2 张全幅 b0 | 18.113 | 63.554 | 3.51× | 465.4 | 场图 r = 0.991224，MAE 1.397455 Hz。校正 b0 的 r = 0.998369，MAE 1.291650 |
| EDDY，22 帧裁切区域 | 61.207 | 303.728 | 4.96× | 228.0 | 校正 DWI 的 r = 0.988467，MAE 0.763064。旋转梯度分量 MAE 0.00042046 |
| NODDI，52 帧全幅 DWI | 3.815 | 21.406 | 5.61× | 812.7 | NDI、ODI 的 MAE 分别为 5.35 × 10⁻¹⁰ 和 1.84 × 10⁻⁹。FWF、RMSE 逐体素相同 |

- TOPUP 对比 979,200 个场图体素和 1,958,400 个 b0 信号值。平移和旋转 MAE 分别为 0.010637 mm 和 0.000194 rad。
- EDDY 对比 76,932 个前景体素，共 1,692,504 个信号值。平移和旋转 MAE 分别为 0.039885 mm 和 0.000555 rad。信号绝对差第 99 百分位为 7.401，最大值达 524.057，局部差异仍大。裁切改变空间边界，不能据此推断完整扫描的精度或速度。
- 完整 52 帧的 FNIT EDDY 用时 90.524 秒。原版在 720 秒超时，未得到配对结果，未折算速度比。其 FNIT 输出仅用作 NODDI 的共同输入。独立执行 `--make-correction` 复测，准备出的九件输入 SHA-256 均一致。缩减脚本准备的六件输入也逐一匹配。
- NODDI 比较 149,071 个前景体素。NDI、ODI 最大绝对差分别为 5.96 × 10⁻⁸ 和 0.000274。三项测试均以原软件输出为比较基准，只衡量这例采集上的实现差异。

[逐项结果、样本数和摘要](advanced_dwi.public.json)记录了 FNIT 源码、评分程序、两端输出和原软件可执行文件的 SHA-256。计时后补充 EDDY 运动指标，并按平移在前的列序重新评分 TOPUP 运动。评分时逐项核对原命令和可执行文件，保留原始耗时。JSON 的 `measured_adapter_sha256` 标识计时脚本，`adapter_sha256` 和 `metrics_sha256` 标识复核脚本。

## 中央切片与 EDDY 边界

![TOPUP 场图、EDDY 校正信号和 NODDI 的 ODI 中央轴位比较](advanced_dwi.png)

图中每行前两列共用色标，右列显示前景内绝对差。TOPUP 图只显示掩膜内场强，表中仍按全图评分。EDDY 展示 22 帧校正信号的均值及逐帧绝对差的均值。NODDI 这张切片的 ODI 在前景内逐点相同，其他层仍有差异。

EDDY 右图中，较亮的条带沿裁切边界分布。对 x 和 z 方向首尾各一层取并集，得到 170,126 个前景信号值。这些位置 FNIT 全部为零，原版有 15,334 个非零值。边界 MAE 为 4.211758，贡献了全部绝对差的 55.48%。其余 1,522,378 个信号值的 MAE 为 0.377672，r = 0.999770。[FNIT EDDY 最终重采样](../../src/fnit/eddy/fsl2111_strict/pipeline.py)使用各帧有效视野的交集，边界差异值得单独复核。主表保留全部边界体素。

在仓库根目录执行下列命令。[画图脚本](advanced_dwi_panel.py)核对第一轮配对回执、结果文件和输入掩膜摘要，写出图像，并在终端报告上述边界分层结果。

```bash
python -m validation.standard.advanced_dwi_panel \
  --full "$benchmark_root/full" --eddy "$benchmark_root/eddy" \
  --case-dir "$case_dir" --eddy-dir "$eddy_dir" --out "$benchmark_root/advanced_dwi.png"
```

## 实现和文献

| 函数用法和历次记录 | 本次原软件 | 方法 |
| --- | --- | --- |
| [FNIT_topup](../../docs/topup/README.md) | [FSL topup 2203.5](https://git.fmrib.ox.ac.uk/fsl/topup) | [Andersson 等，2003](https://doi.org/10.1016/S1053-8119(03)00336-7) |
| [FNIT_eddy](../../docs/eddy/README.md) | [FSL eddy_cuda 2602.0](https://git.fmrib.ox.ac.uk/fsl/eddy) | [Andersson 和 Sotiropoulos，2016](https://doi.org/10.1016/j.neuroimage.2015.10.019) |
| [FNIT_noddi](../../docs/amico_noddi/README.md) | [AMICO 2.0.3](https://github.com/daducci/AMICO/tree/v2.0.3) | [Zhang 等，2012](https://doi.org/10.1016/j.neuroimage.2012.03.072) 和 [Daducci 等，2015](https://doi.org/10.1016/j.neuroimage.2014.10.026) |
