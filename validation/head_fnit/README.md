# 当前 TOF 验证

参见[独立 orig 对照](COMPARE_ORIG.md)和[分析及更新记录](../../docs/head_fnit/MRA.md)。`verify_mni.py` 可独立复核相同位移场下的四幅 MNI 图，命令见文末。

## v12 历史配准和亮血管滤波基准

下列 Frangi 和相关比基准仅用于复核 v12。v13 使用新的模型和配准代价。

这里的脚本单独运行。生产流程不读取 FSL 配准结果或 CPU 增强结果。配准用 FSL FLIRT 作对照。增强和连通分割按相同的数值定义用 NumPy、SciPy 另行实现。两端共享输入脑掩膜时，结果衡量分割算法的数值一致性。没有人工血管标签时，不能从这些指标推断临床分割精度。

## 输入与文件

- 原始 TOF 是三维 NIfTI，头文件的体素间距单位为毫米。使用原始幅度图。扫描仪重建的最大强度投影缺少完整三维信息。
- `--anat` 中的 `T1.nii.gz` 和 `T1_mask.nii.gz` 分别是配准目标与其二值脑掩膜。两者的体素网格和仿射一致。
- `--brain` 是已反映射到 TOF 原始网格的二值脑掩膜。可直接使用 FNIT 的 `desc-brain_mask.nii.gz` 作为 CPU 和 GPU 共同输入。
- `--mra` 是 FNIT 工作目录中的 `mra` 子目录。脚本读取 `tof_to_T1_ras.txt` 正向 RAS 毫米矩阵、`space-T1w_angio.nii.gz` 配准强度图、`space-T1w_desc-coverage_mask.nii.gz` 几何覆盖掩膜、`desc-brain_mask.nii.gz`、`desc-vesselness_map.nii.gz` 和 `desc-vessels_mask.nii.gz`。
- Python 读写用 nibabel。绘制质控图用 matplotlib。CPU 参考还使用 NumPy 和 SciPy。FSL 只在独立配准对照中调用。

## 命令行

下面的相对路径以示例输入布局为准。所有写入都位于验证目录。先准备生产结果，随后运行单独的对照命令。

```bash
tof_image=input/angio.nii.gz
anatomical_directory=input/anat
fnit_directory=work/mra
validation_directory=validation
brain_mask="$fnit_directory/desc-brain_mask.nii.gz"

# 用本机已安装的 FSL 生成独立配准参考，并检查覆盖范围。
python reference.py --source "$tof_image" --target "$anatomical_directory/T1.nii.gz" \
  --fsldir "$FSLDIR" --out "$validation_directory/flirt"
python qc_registration.py "$validation_directory/flirt"

# 用同一张脑掩膜独立验证血管增强和连通分割。
python frangi_cpu.py --tof "$tof_image" --brain "$brain_mask" \
  --out "$validation_directory/cpu"
python compare_mra.py --tof "$tof_image" --anat "$anatomical_directory" \
  --flirt "$validation_directory/flirt" --cpu "$validation_directory/cpu" \
  --cpu-brain "$brain_mask" --mra "$fnit_directory" --out "$validation_directory/paired"
```

`reference.py` 记录输入文件的哈希、命令行、FSL 版本、输出、总耗时和进程资源。该目录包含输入绝对路径，仅供本地核查。原软件等价调用如下，使用默认角度搜索范围和三线性插值。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 FSLOUTPUTTYPE=NIFTI_GZ
mkdir -p "$validation_directory/flirt-manual"
flirt -in "$tof_image" -ref "$anatomical_directory/T1.nii.gz" \
  -dof 6 -cost corratio -searchcost corratio -interp trilinear -datatype float \
  -omat "$validation_directory/flirt-manual/TOF_to_T1.mat" \
  -out "$validation_directory/flirt-manual/TOF_to_T1.nii.gz"
```

`frangi_cpu.py` 输出 `score.nii.gz`、`mask.nii.gz` 与 `cpu.json`，使用空输出目录，避免覆盖旧参考。若 `--cpu-brain` 与待测脑区的压缩文件哈希不同，比较脚本按体素再次核实。若 `same_brain=false`，结果包含两端输入脑区差异。应先核实或用待测脑掩膜重新建立 CPU 参考。

## Python 调用与算法

```python
import nibabel as nib
import numpy as np
from frangi_cpu import segment

tof_image = nib.load("input/angio.nii.gz")
brain_mask = nib.load("work/mra/desc-brain_mask.nii.gz")
assert tof_image.shape == brain_mask.shape
assert np.allclose(tof_image.affine, brain_mask.affine, atol=1.e-4, rtol=0)

# 输入沿 NIfTI 三个数组轴排列，间距单位为毫米。
vesselness, vessel_mask, statistics = segment(
    raw=tof_image.get_fdata(dtype=np.float32),
    brain=np.asarray(brain_mask.dataobj),
    spacing=tof_image.header.get_zooms()[:3],
)
```

返回的 `vesselness` 是与 TOF 原始图同网格的 float32 最大响应，`vessel_mask` 是 uint8 二值掩膜，`statistics` 包含算法阶段耗时、归一化参数、候选与连通组统计。只对脑内有限正值计算下中位数和绝对中位差。用 1.4826 倍绝对中位差缩放，将整图标准化强度 z 截断到 [−6, 40]。候选须满足脑内 z ≥ 3，并排除采集体积六个外侧面。

采用 0.35、0.60、1.00、1.60 mm 四个高斯尺度，沿各轴按其间距换算，边界采用最近值延拓，truncate 为 3.5。中心差分 Hessian 按体素间距和尺度平方校正。特征值按绝对值递增排序，后两个均为负时计算亮血管响应。逐体素取跨尺度最大值。高种子满足 z ≥ 6 且响应 ≥ 0.10。低区域只在候选内取响应 ≥ 0.025 或 z ≥ 10 的体素。保留含高种子且体积至少 1 mm³ 的 26 邻域连通组。

## 指标和耗时

`comparison.json` 和 `comparison.png` 位于配对目录。配准的共同区须同时属于 T1 脑区和两端的 TOF 有效视野。反变换到源网格后，三个轴的坐标均落在 [0, n−1] 才算有效。背景可能含非零填充值。报告反向映射坐标的毫米误差，以及共同区内配准图的相关、MAE、RMSE 和有符号偏差。正偏差代表 FNIT 较高。

增强响应分别在 CPU 固定候选区和任一端非零的并集统计。全体积二值掩膜按交集、两端各自独有体素数、Dice 和 Jaccard 比较。叠加图先逐体素求差异，再做最大投影。投影方向上落在同一个像素的两处差异用粉色标出。图像仅用于本地质控，分享前应另行确认数据权限。

单例真实 524 × 640 × 254 TOF 的独立 CPU 参考，FSL 6.0.7.4、NumPy 1.23.5、SciPy 1.10.1、nibabel 5.2.1，单线程。耗时为一次实测，不能用来代表多设备平均性能。

| 步骤 | 秒 |
|---|---:|
| FLIRT 配准，包括读写和重采样 | 151.539 |
| CPU TOF 与脑区读入 | 1.798 |
| 归一化与候选 | 4.518 |
| 四个尺度滤波、Hessian 和响应 | 15.404 |
| 连通组筛选与掩膜 | 2.554 |
| CPU 计算，含统计 | 22.957 |
| CPU 写出 | 2.588 |
| CPU 分割合计，含读写 | 27.344 |

读写计时不含导入、校验和及写后回读。参考脚本另报算法计时与分步计时。表中的总计已包括相应分项。不同分辨率、候选数量、硬件及存储负载会影响耗时。

## 参考

- [FSL FLIRT 用户指南](https://fsl.fmrib.ox.ac.uk/fsl/docs/registration/flirt/user_guide.html)
- [Frangi 等，Multiscale vessel enhancement filtering，1998](https://doi.org/10.1007/BFb0056195)
- [SciPy 高斯滤波](https://docs.scipy.org/doc/scipy-1.10.1/reference/generated/scipy.ndimage.gaussian_filter.html)、[连通组标记](https://docs.scipy.org/doc/scipy-1.10.1/reference/generated/scipy.ndimage.label.html)、[NumPy 对称矩阵特征值](https://numpy.org/doc/1.23/reference/generated/numpy.linalg.eigvalsh.html)

## 1 mm MNI 复合变换检查

在已有 FNIT 工作输出上运行。使用相同的世界坐标变换，以 SciPy 独立计算强度图、血管增强、几何覆盖和二值掩膜，输出非零并集内的统计量。

```bash
python verify_mni.py --work "$visit_directory" --tof "$tof_image" --anat "$anatomical_directory" \
    --template "$asset_directory/MNI152_T1_1mm.nii.gz" --report "$validation_directory/mni_numeric.json"
```

`--work` 指向同时含 mra 和 mni/mra 的目录。`--anat` 必须使用保留稠密位移场的中间解剖目录。
